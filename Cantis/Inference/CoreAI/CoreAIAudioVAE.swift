#if canImport(CoreAI)
import CoreAI
import Foundation

@available(macOS 27.0, *)
actor CoreAIAudioVAE {
    private struct Manifest: Decodable { let formatVersion: Int; let weightsSHA256: String }
    enum CodecError: LocalizedError {
        case incompatiblePackage, invalidInput, invalidOutput

        var errorDescription: String? {
            switch self {
            case .incompatiblePackage: "The Core AI audio codec does not match the active VAE weights."
            case .invalidInput: "The audio codec requires complete 64-channel latent frames or aligned stereo input."
            case .invalidOutput: "The Core AI audio codec returned an unexpected tensor."
            }
        }
    }

    private let decoder: InferenceFunction
    private let encoder: InferenceFunction
    private static let hop = 1920
    private let chunk: Int
    private static let overlap = 16

    init(packageURL: URL, weightsURL: URL, chunkFrames: Int = 50) async throws {
        guard chunkFrames > 0 else { throw CodecError.invalidInput }
        chunk = chunkFrames
        let meta = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: packageURL.appending(path: "manifest.json")))
        guard meta.formatVersion == 1 else { throw CodecError.incompatiblePackage }
        let digest = try await CoreAIModelPackage.weightsDigest(at: weightsURL)
        guard digest == meta.weightsSHA256 else { throw CodecError.incompatiblePackage }
        let model = try await AIModel(contentsOf: packageURL.appending(path: "Codec.aimodel"))
        guard let decode = try model.loadFunction(named: "decode"), let encode = try model.loadFunction(named: "encode") else {
            throw CodecError.incompatiblePackage
        }
        decoder = decode
        encoder = encode
    }

    /// Input is contiguous [1, frames, 64]. Output is interleaved stereo at 48 kHz.
    func decode(_ latent: [Float], progress: @Sendable (Int, Int) async -> Void = { _, _ in }) async throws -> [Float] {
        try await run(latent, using: decoder, inputHop: 1, inputChannels: 64, outputHop: Self.hop, outputChannels: 2, progress: progress)
    }

    /// Input is interleaved stereo, padded by the audio loader to 1920-sample units.
    /// Output contains the posterior mean in contiguous [1, frames, 64] order.
    func encode(_ stereo: [Float]) async throws -> [Float] {
        try await run(stereo, using: encoder, inputHop: Self.hop, inputChannels: 2, outputHop: 1, outputChannels: 64)
    }

    private func run(_ data: [Float], using function: InferenceFunction, inputHop: Int, inputChannels: Int,
                     outputHop: Int, outputChannels: Int, progress: @Sendable (Int, Int) async -> Void = { _, _ in }) async throws -> [Float] {
        let elementsPerFrame = inputHop * inputChannels
        guard !data.isEmpty, data.count.isMultiple(of: elementsPerFrame) else { throw CodecError.invalidInput }
        let totalFrames = data.count / elementsPerFrame
        await progress(0, totalFrames)
        var result: [Float] = []
        result.reserveCapacity(totalFrames * outputHop * outputChannels)
        for start in stride(from: 0, to: totalFrames, by: chunk) {
            try Task.checkCancellation()
            let end = min(start + chunk, totalFrames)
            let lower = max(0, start - Self.overlap), upper = min(totalFrames, end + Self.overlap)
            let length = upper - lower
            let values = data[(lower * elementsPerFrame)..<(upper * elementsPerFrame)]
            let signal = NDArray(scalars: values, shape: [1, length * inputHop, inputChannels])
            var outputs = try await function.run(inputs: ["signal": signal])
            guard let output = outputs.remove("output")?.ndArray, output.scalarType == .float32,
                  output.shape == [1, length * outputHop, outputChannels] else { throw CodecError.invalidOutput }
            let time = ((start - lower) * outputHop)..<((end - lower) * outputHop)
            CoreAIModelPackage.append(output, time: time, channels: outputChannels, to: &result)
            await progress(end, totalFrames)
        }
        return result
    }
}
#endif
