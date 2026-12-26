#if os(macOS)
import CryptoKit
import Foundation
import MLX
import MLXRandom

/// Cantis 4.52M. Each instance belongs to one render and its MLX stream.
/// All learned tensors come from one immutable, digest-checked checkpoint.
struct TrebleNetwork {
    private let weights: [String: MLXArray]
    private let cutoff: Float
    private let cut: Int
    static let digest = "b8dbde43cbc9fedbdab024654455da8fcc137f59cfa48844c30d104e3e53a45e"

    init(url: URL, cutoff: Int) throws {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == Self.digest else {
            throw NativeEngineError.generationFailed("The treble model is damaged. Reinstall Cantis or turn off Restore treble in Settings.")
        }
        weights = try MLX.loadArrays(data: data)
        self.cutoff = Float(cutoff)
        cut = Int((Float(cutoff) / 187.5).rounded(.toNearestOrEven))
    }

    // MLXNN compiles these activations with g++ on CPU, which aborts in
    // the App Sandbox. Use the same formulas with eager MLX primitives.
    private func silu(_ x: MLXArray) -> MLXArray {
        x * sigmoid(x)
    }

    private func gelu(_ x: MLXArray) -> MLXArray {
        x * (1 + erf(x / sqrt(Float(2)))) / 2
    }

    private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        matmul(x, weights[name + ".weight"]!.T) + weights[name + ".bias"]!
    }

    private func norm(_ x: MLXArray, _ name: String) -> MLXArray {
        MLXFast.layerNorm(x, weight: weights[name + ".weight"], bias: weights[name + ".bias"], eps: 1e-5)
    }

    private func embed(_ x: MLXArray) -> MLXArray {
        let angles = x.expandedDimensions(axis: -1) * MLXArray((0..<48).map { 1 + Float($0) * 31 / 47 })
        let pair = concatenated([sin(angles), cos(angles)], axis: -1)
        return concatenated([pair, pair], axis: -1)
    }

    private func denoise(_ x: MLXArray, prior: MLXArray, time: Float) -> MLXArray {
        let batch = x.dim(0)
        let tokens = embed(MLXArray([time, cutoff / 24000, 107 / Float(128)]))
        let condition = linear(silu(linear(tokens.reshaped(1, 576), "net.cond.0")), "net.cond.2")
        let position = embed(MLXArray((0..<32).map { Float($0) / 32 }))
        let input = linear(concatenated([x, prior], axis: -1), "net.inp") + condition + 0.08 * position
        var h = concatenated([tiled(tokens, repetitions: [batch, 1, 1]), input], axis: 1)
        for layer in 0..<7 {
            let name = "net.blocks.\(layer)"
            let qkv = linear(norm(h, name + ".norm"), name + ".qkv")
                .reshaped(batch, 35, 3, 8, 24).transposed(2, 0, 3, 1, 4)
            let attended = MLXFast.scaledDotProductAttention(
                queries: qkv[0], keys: qkv[1], values: qkv[2], scale: 1 / sqrt(Float(24)), mask: .none)
            h = h + linear(attended.transposed(0, 2, 1, 3).reshaped(batch, 35, 192), name + ".out")
            h = h + linear(gelu(linear(norm(h, name + ".ff.0"), name + ".ff.1")), name + ".ff.3")
        }
        return linear(h[0..., 3..., 0...], "net.out")
    }

    /// 32 frames per bridge with 50% overlap. The two Hann halves sum to one.
    private func bridge(_ low: MLXArray, seed: UInt64) throws -> MLXArray {
        let scale = weights["codec.scale"]!
        let codes = linear(silu(linear(low, "codec.enc.0")), "codec.enc.2")[0..., 0..<64] * scale
        let pad = MLXArray.zeros([16, 64])
        let padded = concatenated([pad, codes, pad, pad])
        let count = low.dim(0) / 16 + 2
        let prior = asStrided(padded, [count, 32, 64], strides: [16 * 64, 64, 1])
        var x = prior
        for i in (1...16).reversed() {
            try Task.checkCancellation()
            let s = Float(i) / 16
            let t = Float(i - 1) / 16
            let residual = denoise(x, prior: prior, time: s)
            x = x - (sqrt(s) / Float(i)) * residual
            if i > 1 {
                let noise = MLXRandom.normal(x.shape, key: MLXRandom.key(seed + UInt64(i)))
                x = x + (0.25 * sqrt(t / Float(i))) * noise
            }
            eval(x)
        }
        let decoded = linear(silu(linear(x / scale, "codec.dec.0")), "codec.dec.2")
        let w = MLXArray((0..<32).map { 0.5 - 0.5 * cos(Float.pi * Float($0) / 16) })
        let halves = (decoded * w.reshaped(1, 32, 1)).reshaped(count * 2, 16, 128)
        let overlap = halves[1..<(count * 2 - 1)].reshaped(count - 1, 2, 16, 128)
        return overlap.sum(axis: 1).reshaped(-1, 128)[0..<low.dim(0)]
    }

    private func smooth(_ x: MLXArray, radius: Int) -> MLXArray {
        let frames = x.dim(0)
        let prefix = concatenated([MLXArray.zeros([1, x.dim(1)]), cumsum(x, axis: 0)])
        let start = MLXArray((0..<frames).map { Int32(max(0, $0 - radius)) })
        let end = MLXArray((0..<frames).map { Int32(min(frames, $0 + radius + 1)) })
        let sums = take(prefix, end, axis: 0) - take(prefix, start, axis: 0)
        return sums / (end - start).asType(.float32).reshaped(-1, 1)
    }

    private func envelope(_ low: MLXArray, amplitude: MLXArray) -> MLXArray {
        let n = low.dim(0)
        let known = MLXArray((0..<107).map { Float($0 < cut - 2 ? 1 : 0) })
        let anchor = low[0..., (cut - 18)..<(cut - 2)].mean(axis: 1, keepDims: true)
        let centered = (low[0..., 0..<107] - anchor) * known
        let extras = concatenated([anchor, anchor - smooth(anchor, radius: 2),
                                   anchor - smooth(anchor, radius: 12), MLXArray.ones([n, 1]) * (Float(cut) / 100)], axis: 1)
        let input = concatenated([centered, smooth(centered, radius: 2), smooth(centered, radius: 12),
                                  tiled(known, repetitions: [n, 1]), tiled(extras, repetitions: [1, 4])], axis: 1)
        func predict(_ prefix: String) -> MLXArray {
            var h = linear(input, prefix + ".inp")
            for layer in 0..<3 {
                let name = prefix + ".blocks.\(layer)"
                h = h + linear(silu(linear(norm(h, name + ".0"), name + ".1")), name + ".3")
            }
            return linear(norm(h, prefix + ".out.0"), prefix + ".out.1") + anchor
        }
        let direct = predict("env")
        guard cutoff < 15500 else { return direct }
        let high = square(amplitude[0..., (cut - 20)..<(cut - 2)]).mean(axis: 1, keepDims: true)
        let mid = square(amplitude[0..., 6..<(cut - 20)]).mean(axis: 1, keepDims: true)
        let ratio = (10 / log(Float(10))) * log((high + 1e-10) / (mid + 1e-10))
        let gate = clip((ratio + 27) / 18, min: 0, max: 1) * min(1, (15500 - cutoff) / 3500)
        let falloff = MLXArray((42..<107).map { min(1, max(0, (19500 - (Float($0) + 0.5) * 187.5) / 4300)) })
        return direct + smooth(gate, radius: 3) * clip(predict("shelf") - direct, min: -0.11, max: 0.31) * falloff
    }

    func predict(_ amplitude: MLXArray, seed: UInt64) throws -> MLXArray {
        let mask = MLXArray((0..<128).map { (Float($0) + 0.5) * 187.5 < cutoff ? Float(1) : 0 })
        let low = (log(maximum(amplitude, 1e-4)) + 4) / 2.5 * mask - 2.084 * (1 - mask)
        let latent = try bridge(low, seed: seed)
        let blend = 0.3 * latent[0..., 42..<107] + 0.7 * envelope(low, amplitude: amplitude)
        let predicted = concatenated([latent[0..., 0..<42], blend, latent[0..., 107...]], axis: 1)
        let lo = Int(((cutoff - 3500) / 187.5 - 0.5).rounded(.up))
        let hi = Int(((cutoff - 400) / 187.5 - 0.5).rounded(.up))
        let limit = sqrt(square(amplitude[0..., lo..<hi]).mean(axis: 1, keepDims: true))
        let energy = exp(2.5 * clip(predicted, min: -2.084, max: 1.5) - 4) * pow(Float(10), 0.75 / 20)
        return minimum(energy, limit)
    }
}
#endif
