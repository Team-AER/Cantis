#if canImport(CoreAI)
import CoreAI
import Foundation

/// Runs a converted text-conditioning package from the active model's text directory.
@available(macOS 27.0, *)
actor CoreAITextEncoder {
    private struct Manifest: Decodable {
        struct Architecture: Decodable { let width, vocab: Int }
        let formatVersion, textLimit, lyricLimit: Int
        let architecture: Architecture
        let weightsSHA256: String
    }

    enum EncoderError: LocalizedError {
        case invalidPackage, weightsMismatch, invalidTokens, invalidOutput

        var errorDescription: String? {
            switch self {
            case .invalidPackage: "The Core AI text package is incompatible with this encoder."
            case .weightsMismatch: "The Core AI text package was exported from different text weights."
            case .invalidTokens: "The token IDs or token count are outside the encoder’s supported range."
            case .invalidOutput: "The Core AI text encoder returned an unexpected tensor."
            }
        }
    }

    nonisolated let width: Int
    private let manifest: Manifest
    private let textFunction: InferenceFunction
    private let lyricFunction: InferenceFunction

    init(packageURL: URL, weightsURL: URL, expectedWidth: Int = 1024) async throws {
        let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: packageURL.appending(path: "manifest.json")))
        guard manifest.formatVersion == 1, manifest.architecture.width == expectedWidth,
              (1...256).contains(manifest.textLimit), (1...2048).contains(manifest.lyricLimit),
              (1...Int(Int32.max)).contains(manifest.architecture.vocab) else { throw EncoderError.invalidPackage }
        let digest = try await CoreAIModelPackage.weightsDigest(at: weightsURL)
        guard digest == manifest.weightsSHA256 else { throw EncoderError.weightsMismatch }
        let model = try await AIModel(contentsOf: packageURL.appending(path: "Conditioning.aimodel"))
        guard let text = try model.loadFunction(named: "encode"), let lyric = try model.loadFunction(named: "embed") else {
            throw EncoderError.invalidPackage
        }
        self.manifest = manifest
        width = manifest.architecture.width
        textFunction = text
        lyricFunction = lyric
    }

    /// Last hidden states from the full causal transformer, contiguous [1, tokenCount, width].
    func encode(_ tokens: [Int]) async throws -> [Float] {
        try await run(tokens, capacity: manifest.textLimit, using: textFunction, type: .float32, as: Float.self)
    }

    /// Unprocessed lyric embedding table values, contiguous [1, tokenCount, width].
    func embed(_ tokens: [Int]) async throws -> [Float16] {
        try await run(tokens, capacity: manifest.lyricLimit, using: lyricFunction, type: .float16, as: Float16.self)
    }

    private func run<Scalar: BitwiseCopyable>(_ tokens: [Int], capacity: Int, using function: InferenceFunction,
                                              type: NDArray.ScalarType, as: Scalar.Type) async throws -> [Scalar] {
        guard !tokens.isEmpty, tokens.count <= capacity,
              tokens.allSatisfy({ $0 >= 0 && $0 < manifest.architecture.vocab }) else { throw EncoderError.invalidTokens }
        var padded = tokens.map(Int32.init)
        padded.append(contentsOf: repeatElement(0, count: capacity - tokens.count))
        let ids = NDArray(scalars: padded, shape: [1, capacity])
        var outputs = try await function.run(inputs: ["tokens": ids])
        guard let hidden = outputs.remove("hidden")?.ndArray, hidden.scalarType == type,
              hidden.shape == [1, capacity, width] else { throw EncoderError.invalidOutput }
        var result: [Scalar] = []
        result.reserveCapacity(tokens.count * width)
        CoreAIModelPackage.append(hidden, time: 0..<tokens.count, channels: width, to: &result)
        return result
    }
}
#endif
