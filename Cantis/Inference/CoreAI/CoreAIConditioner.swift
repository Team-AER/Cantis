#if canImport(CoreAI)
import CoreAI
import Foundation

@available(macOS 27.0, *)
actor CoreAIConditioner {
    private struct Manifest: Decodable { let formatVersion: Int; let weightsSHA256: String }
    enum ConditionError: LocalizedError {
        case incompatiblePackage, invalidInput, invalidOutput

        var errorDescription: String? {
            switch self {
            case .incompatiblePackage: "The conditioning package does not match the active generator."
            case .invalidInput: "The conditioning input has an unsupported size."
            case .invalidOutput: "The conditioning function returned an unexpected tensor."
            }
        }
    }

    private let textFunction, lyricFunction, timbreFunction, coverFunction: InferenceFunction
    private let nullState: [Float]
    private static let width = 2048

    init(packageURL: URL, weightsURL: URL) async throws {
        let meta = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: packageURL.appending(path: "manifest.json")))
        guard meta.formatVersion == 1 else { throw ConditionError.incompatiblePackage }
        let digest = try await CoreAIModelPackage.weightsDigest(at: weightsURL)
        guard digest == meta.weightsSHA256 else { throw ConditionError.incompatiblePackage }
        let raw = try Data(contentsOf: packageURL.appending(path: "null.f32"))
        guard raw.count == Self.width * MemoryLayout<Float>.size else { throw ConditionError.incompatiblePackage }
        nullState = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let model = try await AIModel(contentsOf: packageURL.appending(path: "Conditioner.aimodel"))
        guard let text = try model.loadFunction(named: "text"), let lyric = try model.loadFunction(named: "lyrics"),
              let timbre = try model.loadFunction(named: "timbre"), let cover = try model.loadFunction(named: "cover") else {
            throw ConditionError.incompatiblePackage
        }
        textFunction = text; lyricFunction = lyric; timbreFunction = timbre; coverFunction = cover
    }

    /// Pack unpadded [lyrics, reference timbre, text] in the order consumed by cross-attention.
    func condition(text: [Float], lyricEmbeddings: [Float16], timbre: [Float]) async throws -> [Float] {
        guard text.count.isMultiple(of: 1024), text.count <= 256 * 1024,
              lyricEmbeddings.count.isMultiple(of: 1024), lyricEmbeddings.count <= 2048 * 1024 else {
            throw ConditionError.invalidInput
        }
        if text.isEmpty && lyricEmbeddings.isEmpty { return nullState }
        guard timbre.count == 750 * 64 else { throw ConditionError.invalidInput }
        let textLength = text.count / 1024, lyricLength = lyricEmbeddings.count / 1024
        var packed: [Float] = []
        packed.reserveCapacity((lyricLength + 1 + textLength) * Self.width)

        if lyricLength > 0 {
            let input = NDArray(scalars: lyricEmbeddings, shape: [1, lyricLength, 1024])
            try await append(lyricFunction, ["sequence": input, "positions": positions(lyricLength)],
                             length: lyricLength, width: Self.width, to: &packed)
        }
        let reference = NDArray(scalars: timbre, shape: [1, 750, 64])
        try await append(timbreFunction, ["sequence": reference, "positions": positions(750)],
                         length: 1, width: Self.width, to: &packed)
        if textLength > 0 {
            let input = NDArray(scalars: text, shape: [1, textLength, 1024])
            try await append(textFunction, ["sequence": input], length: textLength, width: Self.width, to: &packed)
        }
        return packed
    }

    /// Each five-frame group has independent pooling, FSQ, and detokenization.
    /// Like upstream `tokenize()`, a trailing partial group is completed with the
    /// model's silence latent, and the hints are cropped back to the source length.
    func coverHints(source: [Float], silence: [Float]) async throws -> [Float] {
        guard source.count.isMultiple(of: 64), !source.isEmpty, silence.count.isMultiple(of: 64), !silence.isEmpty else {
            throw ConditionError.invalidInput
        }
        let sourceFrames = source.count / 64
        let frames = (sourceFrames + 4) / 5 * 5
        var padded = source
        while padded.count < frames * 64 { padded.append(contentsOf: silence.prefix(frames * 64 - padded.count)) }
        let batchFrames = 40
        var hints: [Float] = []
        hints.reserveCapacity(frames * 64)
        for start in stride(from: 0, to: frames, by: batchFrames) {
            let end = min(frames, start + batchFrames)
            var values = Array(padded[(start * 64)..<(end * 64)])
            values.append(contentsOf: repeatElement(0, count: (batchFrames - (end - start)) * 64))
            let input = NDArray(scalars: values, shape: [1, batchFrames, 64])
            try await append(coverFunction, ["source": input], length: batchFrames, width: 64, keep: end - start, to: &hints)
        }
        return Array(hints.prefix(sourceFrames * 64))
    }

    private func positions(_ length: Int) -> NDArray {
        NDArray(scalars: (0..<length).map(Int32.init), shape: [length])
    }

    private func append(_ function: InferenceFunction, _ inputs: [String: NDArray], length: Int, width: Int,
                        keep: Int? = nil, to result: inout [Float]) async throws {
        try Task.checkCancellation()
        var outputs = try await function.run(inputs: inputs)
        guard let output = outputs.remove("hidden")?.ndArray, output.shape == [1, length, width],
              output.scalarType == .float32 else { throw ConditionError.invalidOutput }
        CoreAIModelPackage.append(output, time: 0..<(keep ?? length), channels: width, to: &result)
    }
}
#endif
