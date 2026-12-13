import Foundation
import MLX
import MLXNN

struct FlashTokenizer {
    private let bpe: BPETokenizer
    private let bytes: [Int: [UInt8]]
    private let lm, dit: NSRegularExpression
    private static let special = ["<|endoftext|>": 248044, "<|im_start|>": 248045, "<|im_end|>": 248046,
                                  "<think>": 248068, "</think>": 248069]

    init(root: URL) throws {
        bpe = try BPETokenizer(vocabURL: root.appending(path: "dit/tokenizer/vocab.json"),
                               mergesURL: root.appending(path: "dit/tokenizer/merges.txt"), hashMerges: true)
        bytes = bpe.decoder()
        let pattern = #"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
        lm = try NSRegularExpression(pattern: pattern)
        dit = try NSRegularExpression(pattern: pattern
            .replacingOccurrences(of: #"\p{L}+"#, with: #"[\p{L}\p{M}]+"#)
            .replacingOccurrences(of: #"\s\p{L}"#, with: #"\s\p{L}\p{M}"#))
    }

    func encode(_ text: String, conditioning: Bool = false) -> [Int] {
        let regex = conditioning ? dit : lm
        var result = [Int]()
        var rest = text.precomposedStringWithCanonicalMapping[...]
        while !rest.isEmpty {
            let next = Self.special.compactMap { key, id in rest.range(of: key).map { ($0, id) } }
                .min { $0.0.lowerBound < $1.0.lowerBound }
            let part = String(rest[..<(next?.0.lowerBound ?? rest.endIndex)])
            let string = part as NSString
            for match in regex.matches(in: part, range: NSRange(location: 0, length: string.length)) {
                result += bpe.encodePiece(string.substring(with: match.range))
            }
            guard let (range, id) = next else { break }
            result.append(id)
            rest = rest[range.upperBound...]
        }
        return result
    }

    func decode(_ ids: [Int]) -> String {
        String(decoding: ids.flatMap { bytes[$0] ?? [] }, as: UTF8.self)
    }
}

struct FlashPlan {
    let chat: String
    let caption: String
    let lyrics: String
    let seconds: Int
    let language: String

    init(_ request: GenerationParameters) throws {
        guard request.mode == .text2music else {
            throw NativeEngineError.generationFailed("Flash starts with words. Choose Fast, Detailed or Exploratory for clips.")
        }
        guard request.duration.isFinite, (0.08...600).contains(request.duration) else {
            throw NativeEngineError.generationFailed("Choose a length of up to ten minutes.")
        }
        let description = ([request.prompt] + request.tags).map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }.joined(separator: ", ")
        guard !description.isEmpty else { throw NativeEngineError.generationFailed("Describe the music first.") }
        caption = description
        seconds = Int(ceil(request.duration))
        let words = request.lyrics.replacingOccurrences(of: #"\[[^\]]*\]"#, with: "", options: .regularExpression)
        let instrumental = words.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        lyrics = instrumental ? "[Instrumental]" : request.lyrics.components(separatedBy: .newlines)
            .map { $0.trimmingCharacters(in: .whitespaces) }.joined(separator: "\n")
        language = instrumental ? "zxx" : request.language
        let user = "# Caption\n\(caption)\n\n# Lyric\n\(lyrics)\n"
        guard user.unicodeScalars.count <= 4096 else {
            throw NativeEngineError.generationFailed("Shorten the description and lyrics to fit Flash’s 4,096-character limit.")
        }
        chat = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"
            + "<|im_start|>user\n\(user)\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n"
    }

    // Only plain musical metadata is consumed. Never interpret generated YAML tags or directives.
    func conditions(_ plan: String) -> (prompt: String, lyrics: String, music: String) {
        var lines = plan.components(separatedBy: "\n")
        lines.removeAll { $0.hasPrefix("duration:") }
        let index = lines.firstIndex { $0.hasPrefix("keyscale:") || $0.hasPrefix("language:") || $0.hasPrefix("timesignature:") } ?? lines.count
        lines.insert("duration: \(seconds)", at: index)
        func field(_ key: String, fallback: String = "N/A") -> String {
            let value = lines.first { $0.hasPrefix(key + ":") }?.dropFirst(key.count + 1)
                .trimmingCharacters(in: CharacterSet(charactersIn: " \t\"'")) ?? ""
            return ["", "null", "None", "N/A", "|", ">"].contains(value) ? fallback : value
        }
        let prompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n"
            + field("caption", fallback: caption) + "\n\n# Metas\n- bpm: " + field("bpm")
            + "\n- timesignature: " + field("timesignature") + "\n- keyscale: " + field("keyscale")
            + "\n- duration: \(seconds) seconds\n<|endoftext|>\n"
        let lang = language == "unknown" || language.isEmpty ? field("language", fallback: "en") : language
        return (prompt, "# Languages\n\(lang)\n\n# Lyric\n\(lyrics)<|endoftext|>\n",
                chat + "<think>\n" + lines.joined(separator: "\n") + "\n</think>\n\n")
    }
}

/// Target-only autoregression with tied 4-bit embeddings. The shared core gets
/// two visits with independent caches and the checkpoint's orthogonal injection.
struct FlashLanguageModel {
    let tower: FlashTower
    let projection, scale, decay, initial: MLXArray
    static let musicStart = 248077
    private static let embedding = "language_model.model.embed_tokens."

    init(root: URL) throws {
        let directory = root.appending(path: "lm-mlx-4bit")
        let w = try loadArrays(url: directory.appending(path: "model.safetensors"))
        tower = FlashTower(weights: w, prefix: "language_model.model", quantized: true)
        let loop = try loadArrays(url: directory.appending(path: "loop/weights.safetensors"))
        projection = loop["projection.weight"]!
        let dt = softplus(loop["dt_bias"]!.asType(.float32))
        scale = dt.asType(.bfloat16)
        decay = exp(-dt * exp(loop["log_a"]!.asType(.float32))).asType(.bfloat16)
        initial = MLXRandom.normal([24576, 2048], dtype: .bfloat16, key: MLXRandom.key(42)) / sqrt(Float(2048))
        eval(initial, decay, scale)
    }

    struct State {
        var caches = Array(repeating: FlashTower.Cache(), count: 32)
        var offset = 0
    }

    func logits(_ ids: [Int], state: inout State, music: Bool) throws -> MLXArray {
        guard state.offset + ids.count <= 24576 else {
            throw NativeEngineError.generationFailed("Shorten the lyrics or duration for Flash.")
        }
        let w = tower.weights, p = Self.embedding
        let indices = MLXArray(ids)
        var h = dequantized(w[p + "weight"]![indices], scales: w[p + "scales"]![indices],
                            biases: w[p + "biases"]![indices], groupSize: 64, bits: 4)
        var write = h
        for visit in 0..<32 {
            if visit == 8 || visit == 16 {
                if visit == 8 {
                    write = matmul(h, projection.T) * scale
                    h = initial[state.offset..<(state.offset + ids.count)]
                }
                let retained = (h * decay).asType(.float32), anchor = write.asType(.float32)
                let dot = sum(retained * anchor, axis: -1, keepDims: true)
                let norm = sum(anchor * anchor, axis: -1, keepDims: true) + 1e-6
                h = (retained - dot / norm * anchor).asType(.bfloat16) + write
            }
            h = tower.layer(visit < 16 ? visit : visit - 8, h, cache: &state.caches[visit], offset: state.offset)
        }
        state.offset += ids.count
        let last = tower.norm(h[(-1)...], tower.prefix + ".norm")
        let rows = music ? Self.musicStart..<(Self.musicStart + 32768) : 0..<Self.musicStart
        let scores = quantizedMM(last, w[p + "weight"]![rows], scales: w[p + "scales"]![rows],
                                 biases: w[p + "biases"]![rows], groupSize: 64, bits: 4)
        // Evaluate the next state as well as the logits so each token releases its inputs.
        eval(scores, state.caches.flatMap { [$0.first!, $0.second!] })
        return scores[0].asType(.float32)
    }

    func sample(prefix: [Int], count: Int, music: Bool, seed: UInt64, temperature: Float,
                report: (Int) -> Void) throws -> [Int] {
        #if os(iOS)
        // Bound the prefill activations on phones and tablets. Never silently trim lyrics.
        guard prefix.count <= 1024 else {
            throw NativeEngineError.generationFailed("Shorten the brief or lyrics for Flash on this device.")
        }
        #endif
        var state = State(), input = prefix, history = [Int]()
        let k = music ? 100 : 30
        for index in 0..<count {
            try Task.checkCancellation()
            let scores = try logits(input, state: &state, music: music)
            if music && !history.isEmpty {
                let recent = MLXArray(Array(Set(history.suffix(50))))
                let values = scores[recent]
                scores[recent] = MLX.where(values .< 0, values * 1.2, values / 1.2)
            }
            let candidates = argPartition(-scores, kth: k)[..<k]
            let order = candidates[argSort(-scores[candidates])]
            let probabilities = softmax(scores[order] / temperature)
            let cutoff: Float = music ? 0.95 : 0.9
            let masked = MLX.where(cumsum(probabilities) - probabilities .< cutoff, log(probabilities), -Float.infinity)
            let key = MLXRandom.key(seed &+ UInt64(index))
            let chosen = order[MLXRandom.categorical(masked, key: key)].item(Int.self)
            if !music && [248069, 248046, 248044].contains(chosen) { return history }
            history.append(chosen)
            input = [music ? Self.musicStart + chosen : chosen]
            report(index + 1)
        }
        guard music else { throw NativeEngineError.generationFailed("Flash couldn’t finish the plan. Try a shorter brief.") }
        return history
    }
}
