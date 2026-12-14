#if canImport(CoreAI)
import Foundation
import CoreAI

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
    private let tower: FlashTower
    private let loop: FlashProgram
    static let musicStart = 248077
    private static let prefix = "language_model.model"
    private static let capacity = 24576

    init(root: URL, lowMemory: Bool = false) async throws {
        let directory = root.appending(path: "lm-mlx-4bit")
        let weights = try SafetensorsReader(url: directory.appending(path: "model.safetensors"))
        let program = try await FlashProgram("lm", weights: weights, cacheLayers: !lowMemory)
        tower = FlashTower(program: program, mode: "lm", prefix: Self.prefix)
        loop = try await FlashProgram("loop", weights: SafetensorsReader(url: directory.appending(path: "loop/weights.safetensors")))
    }

    struct State {
        var caches = Array(repeating: FlashTower.Cache(), count: 32)
        var offset = 0
    }

    private func embeddings(_ ids: [Int]) throws -> [Float] {
        let weights = tower.program.weights
        let name = Self.prefix + ".embed_tokens."
        let scales = try weights.rows(name + "scales", ids, width: 32)
        let biases = try weights.rows(name + "biases", ids, width: 32)
        guard try weights.shape(of: name + "weight") == [Self.musicStart + 32768, 256],
              ids.allSatisfy({ (0..<(Self.musicStart + 32768)).contains($0) }) else {
            throw SafetensorsReader.InvalidTensor("Invalid Flash vocabulary.")
        }
        return try weights.withTensorBytes(name + "weight", elementSize: 4) { bytes in
            var result = [Float]()
            result.reserveCapacity(ids.count * 2048)
            for id in ids {
                for i in 0..<256 {
                    var bits = bytes.loadUnaligned(fromByteOffset: (id * 256 + i) * 4, as: UInt32.self)
                    let group = result.count / 64
                    for _ in 0..<8 {
                        result.append(Float(bits & 15) * scales[group] + biases[group])
                        bits >>= 4
                    }
                }
            }
            return result
        }
    }

    func logits(_ ids: [Int], state: inout State, music: Bool) async throws -> [Float] {
        guard !ids.isEmpty, state.offset + ids.count <= Self.capacity else {
            throw NativeEngineError.generationFailed("Shorten the lyrics or duration for Flash.")
        }
        let shape = [ids.count, 2048]
        var h = try embeddings(ids)
        var anchor: NDArray?
        for visit in 0..<32 {
            if visit == 8 {
                var output = try await loop.run("write", "", ["h": NDArray(scalars: h, shape: shape)])
                anchor = try output.tensor("anchor", shape)
                let range = (state.offset * 2048)..<((state.offset + ids.count) * 2048)
                h = FlashNoise.normal(Self.capacity * 2048, seed: 42, range: range).map { $0 / sqrt(Float(2048)) }
            }
            if (visit == 8 || visit == 16), let anchor {
                var output = try await loop.run("inject", "", ["h": NDArray(scalars: h, shape: shape), "write": anchor])
                h = try output.tensor("next", shape).floats()
            }
            h = try await tower.layer(visit < 16 ? visit : visit - 8, h, cache: &state.caches[visit], offset: state.offset)
        }
        state.offset += ids.count
        let last = NDArray(scalars: Array(h.suffix(2048)), shape: [1, 2048])
        var result = try await tower.program.run(music ? "music" : "plan", Self.prefix + ".", ["x": last])
        return try result.tensor("scores", [1, music ? 32768 : Self.musicStart]).floats()
    }

    func sample(prefix: [Int], count: Int, music: Bool, seed: UInt64, temperature: Float,
                report: @Sendable (Int) -> Void) async throws -> [Int] {
        #if os(iOS)
        guard prefix.count <= 1024 else {
            throw NativeEngineError.generationFailed("Shorten the brief or lyrics for Flash on this device.")
        }
        #endif
        var state = State(), input = prefix, history = [Int]()
        let k = music ? 100 : 30
        for index in 0..<count {
            try Task.checkCancellation()
            var scores = try await logits(input, state: &state, music: music)
            if music {
                for i in Set(history.suffix(50)) {
                    scores[i] = scores[i] < 0 ? scores[i] * 1.2 : scores[i] / 1.2
                }
            }
            let chosen = try Self.choose(scores, k: k, temperature: temperature,
                                         cutoff: music ? 0.95 : 0.9, seed: seed &+ UInt64(index))
            if !music && [248069, 248046, 248044].contains(chosen) { return history }
            history.append(chosen)
            input = [music ? Self.musicStart + chosen : chosen]
            report(index + 1)
        }
        guard music else { throw NativeEngineError.generationFailed("Flash couldn’t finish the plan. Try a shorter brief.") }
        return history
    }

    // Retain the k most likely tokens, then sample the shortest prefix meeting
    // the probability cutoff using a seeded Gumbel draw for each candidate.
    static func choose(_ scores: [Float], k: Int, temperature: Float, cutoff: Float, seed: UInt64) throws -> Int {
        var top = [Int]()
        for i in scores.indices {
            guard scores[i].isFinite else { throw SafetensorsReader.InvalidTensor("Invalid Flash prediction.") }
            if top.count == k && scores[i] <= scores[top[k - 1]] { continue }
            let index = top.firstIndex { scores[$0] < scores[i] } ?? top.count
            top.insert(i, at: index)
            if top.count > k { top.removeLast() }
        }
        guard let first = top.first else { throw SafetensorsReader.InvalidTensor("Empty Flash prediction.") }
        let weights = top.map { exp((scores[$0] - scores[first]) / temperature) }
        let threshold = weights.reduce(0, +) * cutoff
        var sum: Float = 0, best = -Float.infinity, chosen = first
        for j in top.indices where sum < threshold {
            let u = max(Float.leastNormalMagnitude, FlashNoise.uniform(seed: seed, count: top.count, index: j))
            let value = log(weights[j]) - log(-log(u))
            if value > best { best = value; chosen = top[j] }
            sum += weights[j]
        }
        return chosen
    }
}
#endif
