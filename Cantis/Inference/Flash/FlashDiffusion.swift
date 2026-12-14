import Foundation
import MLX
import MLXNN

/// Flash's full-context recipe. One 25 Hz code per 128-channel latent, no
/// classifier-free second pass. An odd final frame is paired with fixed silence.
struct FlashDiffusion {
    let w: [String: MLXArray]

    private let streamedFile: URL?

    init(root: URL) throws {
        let url = root.appending(path: "dit/weights.safetensors")
        let arrays = try loadArrays(url: url)
        #if os(iOS)
        // MLX reads tensors lazily. Retain only projections and the initial group across solver passes.
        streamedFile = url
        w = arrays.filter { key, _ in
            let prefix = "model.transformer.layers."
            guard key.hasPrefix(prefix) else { return key.hasPrefix("model.") || key == "silence_latents" }
            guard let index = key.dropFirst(prefix.count).split(separator: ".").first.flatMap({ Int($0) }) else { return false }
            return index < FlashTower.residentLayers
        }
        #else
        streamedFile = nil
        w = arrays
        #endif
    }

    private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        let key = "model." + name
        return matmul(x, w[key + ".weight"]!.T) + w[key + ".bias"]!
    }

    private func encode(_ ids: [Int], _ name: String) throws -> MLXArray {
        let w = try streamedFile.map { try loadArrays(url: $0) } ?? self.w
        let tower = FlashTower(weights: w, prefix: name + ".transformer", quantized: false)
        let embedding = w[name + ".embed_tokens.weight"]![MLXArray(ids)]
        let result = try tower.forward(embedding, finalNorm: name + ".norm")
        if streamedFile != nil { eval(result) }
        return result
    }

    func generate(codes: [Int], prompt: [Int], lyrics: [Int], seed: UInt64,
                  steps: Int, shift: Float, report: (Int) -> Void) throws -> MLXArray {
        let caption = try encode(Array(prompt.prefix(512)), "prompt_encoder")
        let words = try encode(Array(lyrics.prefix(2048)), "lyrics_encoder")
        let text = concatenated([linear(caption, "prompt_proj"), linear(words, "lyric_proj"),
                                 w["model.vocal_ref_encoder.null_token"]![0]], axis: 0)
        let frames = codes.count, length = frames + frames % 2
        let silence = w["silence_latents"]![0]
        let source = silence[MLXArray((0..<length).map { $0 % silence.dim(0) })]
        let timeIndices: [Int] = (0..<length).map { frame in
            frame.isMultiple(of: 5) ? frame / 5 + 1 : 0
        }
        let marks = MLXArray(timeIndices)
        let mask = MLXArray((0..<length).map { $0 < frames ? 1 : 0 })
        let context = concatenated([linear(source.asType(.bfloat16), "src_proj"),
                                    w["model.embeddings.mask_embed.weight"]![mask],
                                    w["model.embeddings.time_embed.weight"]![marks]], axis: 1)
        let ids = MLXArray(length == frames ? codes : codes + [codes[frames - 1]])
        let tokens = w["model.embeddings.ace_music_token_embed.weight"]![ids]
        let music = matmul(tokens, w["model.embeddings.ace_music_token_proj.weight"]!.T)
        let frequencies = exp(MLXArray(0..<128).asType(.float32) * (-log(Float(10000)) / 128))
        let tower = FlashTower(weights: w, prefix: "model.transformer", quantized: false)
        let inputWeight = w["model.proj_in.weight"]!.squeezed(axis: -1)
        let outputWeight = w["model.proj_out.weight"]!.squeezed(axis: -1)
        eval(text, context, music, frequencies)

        func velocity(_ x: MLXArray, _ time: Float) throws -> MLXArray {
            let target = linear(x.asType(.bfloat16), "target_proj")
            let audio = matmul(concatenated([target, context], axis: 1), inputWeight.T) + w["model.proj_in.bias"]! + music
            let theta = frequencies * time
            let embedding = concatenated([cos(theta), sin(theta)], axis: 0).reshaped(1, 256).asType(.bfloat16)
            let t = linear(silu(linear(embedding, "t_embed.mlp.0")), "t_embed.mlp.2")
            let sequence = concatenated([text, t, audio], axis: 0)
            let start = text.dim(0) + 1
            let hidden = try tower.forward(sequence, finalNorm: "model.final_norm", audioStart: start, streamedFile: streamedFile)
            let expanded = matmul(hidden[start...], outputWeight) + w["model.proj_out.bias"]!
            let result = linear(expanded, "flow_head").asType(.float32)
            return length == frames ? result : result * mask.reshaped(-1, 1)
        }

        var state = MLXRandom.normal([frames, 128], key: MLXRandom.key(seed))
        if length != frames { state = concatenated([state, source[frames...]], axis: 0) }
        let grid = (0...steps).map { i in
            let t = 1 - Float(i) / Float(steps)
            return shift * t / (1 + (shift - 1) * t)
        }
        var history = [(Float, MLXArray)]()
        for index in 0..<steps {
            try Task.checkCancellation()
            let t = grid[index], h = t - grid[index + 1]
            var v = try velocity(state, t)
            history.insert((t, v), at: 0)
            if history.count > 3 { history.removeLast() }
            if index == 0 {
                v = try velocity(state - v * (h / 2), t - h / 2)
            } else {
                let weights = Self.coefficients(nodes: history.map(\.0), interval: h)
                v = history[0].1 * weights[0]
                for j in 1..<history.count { v = v + history[j].1 * weights[j] }
            }
            state = state - h * v
            eval(state)
            report(index + 1)
        }
        return state[..<frames]
    }

    /// Two-point Gauss quadrature integrates the AB2/AB3 interpolant exactly,
    /// including when schedule shift makes successive intervals unequal.
    static func coefficients(nodes: [Float], interval: Float) -> [Float] {
        let mid = nodes[0] - interval / 2, offset = interval / sqrt(Float(12))
        return nodes.indices.map { i in
            func basis(_ x: Float) -> Float {
                var value: Float = 1
                for j in nodes.indices where j != i { value *= (x - nodes[j]) / (nodes[i] - nodes[j]) }
                return value
            }
            return (basis(mid - offset) + basis(mid + offset)) / 2
        }
    }
}
