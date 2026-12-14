#if canImport(CoreAI)
import CoreAI
import Foundation

/// Flash's full-context recipe. One 25 Hz code per 128-channel latent.
struct FlashDiffusion {
    private let text: FlashProgram
    private let flow: FlashProgram

    init(root: URL) async throws {
        let reader = try SafetensorsReader(url: root.appending(path: "dit/weights.safetensors"))
        text = try await FlashProgram("text", weights: reader)
        flow = try await FlashProgram("flow", weights: reader)
    }

    private func encode(_ ids: [Int], _ name: String) async throws -> [Float] {
        let tower = FlashTower(program: text, mode: "text", prefix: name + ".transformer")
        let input = try text.weights.rows(name + ".embed_tokens.weight", ids, width: 1024)
        let h = try await tower.forward(input)
        var out = try await text.run(name, "", ["h": NDArray(scalars: h, shape: [ids.count, 1024])])
        return try out.tensor("text", [ids.count, 2048]).floats()
    }

    func generate(codes: [Int], prompt: [Int], lyrics: [Int], seed: UInt64,
                  steps: Int, shift: Float, report: @Sendable (Int) -> Void) async throws -> [Float] {
        guard !codes.isEmpty, !prompt.isEmpty, !lyrics.isEmpty, steps > 0 else {
            throw SafetensorsReader.InvalidTensor("Incomplete Flash conditioning.")
        }
        let caption = try await encode(Array(prompt.prefix(512)), "prompt_encoder")
        let words = try await encode(Array(lyrics.prefix(2048)), "lyrics_encoder")
        let w = flow.weights
        let conditioning = caption + words + (try w.floats("model.vocal_ref_encoder.null_token"))
        let frames = codes.count, length = frames + frames % 2
        let silence = try w.floats("silence_latents")
        let source = (0..<(length * 128)).map { silence[$0 % silence.count] }
        let marks = (0..<length).map { $0.isMultiple(of: 5) ? $0 / 5 + 1 : 0 }
        let mask = (0..<length).map { $0 < frames ? 1 : 0 }
        let ids = length == frames ? codes : codes + [codes[frames - 1]]
        func embedding(_ key: String, _ rows: [Int], width: Int = 2048) throws -> NDArray {
            let values = try w.rows("model.embeddings." + key + ".weight", rows, width: width)
            return NDArray(scalars: values, shape: [length, width])
        }
        let inputs = [
            "source": NDArray(scalars: source, shape: [length, 128]),
            "time": try embedding("time_embed", marks),
            "mask": try embedding("mask_embed", mask),
            "codes": try embedding("ace_music_token_embed", ids, width: 512)
        ]
        let frequencies = (0..<128).map { exp(Float($0) * (-log(Float(10000)) / 128)) }
        let tower = FlashTower(program: flow, mode: "flow", prefix: "model.transformer")
        func velocity(_ x: [Float], _ time: Float) async throws -> [Float] {
            var args = inputs
            args["state"] = NDArray(scalars: x, shape: [length, 128])
            let theta = frequencies.map { $0 * time }
            let timeValues = theta.map { cos($0) } + theta.map { sin($0) }
            args["embedding"] = NDArray(scalars: timeValues, shape: [1, 256])
            var output = try await flow.run("prepare", "model.", args)
            let audio = try output.tensor("audio", [length, 2048]).floats()
            let timestep = try output.tensor("timestep", [1, 2048]).floats()
            let start = conditioning.count / 2048 + 1
            let hidden = try await tower.forward(conditioning + timestep + audio, audioStart: start)
            let h = NDArray(scalars: Array(hidden.suffix(length * 2048)), shape: [length, 2048])
            var result = try await flow.run("velocity", "model.", ["h": h])
            var delta = try result.tensor("result", [length, 128]).floats()
            // The odd tail is paired with silence throughout the integration.
            for j in (frames * 128)..<delta.count { delta[j] = 0 }
            return delta
        }

        var state = FlashNoise.normal(frames * 128, seed: seed)
        if length != frames { state += source.suffix(128) }
        let grid = (0...steps).map { i in
            let t = 1 - Float(i) / Float(steps)
            return shift * t / (1 + (shift - 1) * t)
        }
        var history = [(Float, [Float])]()
        for index in 0..<steps {
            try Task.checkCancellation()
            let t = grid[index], h = t - grid[index + 1]
            var v = try await velocity(state, t)
            history.insert((t, v), at: 0)
            if history.count > 3 { history.removeLast() }
            if index == 0 {
                let midpoint = state.indices.map { state[$0] - v[$0] * (h / 2) }
                v = try await velocity(midpoint, t - h / 2)
            } else {
                let weights = Self.coefficients(nodes: history.map(\.0), interval: h)
                for i in v.indices {
                    v[i] *= weights[0]
                    for j in 1..<history.count { v[i] += history[j].1[i] * weights[j] }
                }
            }
            for i in state.indices { state[i] -= h * v[i] }
            report(index + 1)
        }
        return Array(state.prefix(frames * 128))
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
#endif
