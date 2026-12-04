#if canImport(CoreAI)
import Accelerate
import CoreAI
import Foundation

/// Hybrid Transformer Demucs by Rouard, Massa and Défossez (Meta, MIT).
/// Core AI port adapted from ArrayPress/swift-vocal-isolation at 5c42e925.
@available(macOS 27.0, *)
final class DemucsNetwork {
    static let segment = 343_980
    static let hop = segment * 3 / 4
    static let rate = 44_100.0
    let transform: DemucsSTFT
    let function: InferenceFunction

    init(modelURL: URL) async throws {
        guard let transform = DemucsSTFT() else { throw StemSeparationError.processing }
        self.transform = transform
        let model = try await AIModel(contentsOf: modelURL, options: SpecializationOptions(preferredComputeUnitKind: .gpu))
        guard let function = try model.loadFunction(named: "main") else { throw StemSeparationError.invalidModel }
        self.function = function
    }

    /// Output order is voices, drums and bass. The fourth stem (other) is
    /// reconstructed on the source grid so the four lanes mix to the input.
    func predict(_ segment: [[Float]]) async throws -> [[[Float]]] {
        let (spectrogram, frames) = transform.spectrogram(segment)
        let wave = segment[0] + segment[1]
        let stats = Self.stats(spectrogram) + Self.stats(wave)
        let inputs = [
            "mix": NDArray(scalars: wave, shape: [1, 2, Self.segment]),
            "mag": NDArray(scalars: spectrogram, shape: [1, 4, DemucsSTFT.bins, frames]),
            "stats": NDArray(scalars: stats, shape: [4])
        ]
        var spectral = NDArray(shape: [1, 16, DemucsSTFT.bins, frames], scalarType: .float32)
        var time = NDArray(shape: [1, 8, Self.segment], scalarType: .float32)
        var views = InferenceFunction.MutableViews()
        views.insert(spectral.mutableRawView(), for: "spec")
        views.insert(time.mutableRawView(), for: "time")
        _ = try await function.run(inputs: inputs, states: InferenceFunction.MutableViews(), outputViews: consume views)
        try Task.checkCancellation()
        let spectrum = try Self.samples(spectral)
        let samples = try Self.samples(time)
        let width = 4 * DemucsSTFT.bins * frames
        return [3, 0, 1].map { index in
            let spec = spectrum.withUnsafeBufferPointer { Array($0[(index * width)..<((index + 1) * width)]) }
            var out = transform.inverse(spec, frames: frames, length: Self.segment)
            for channel in 0..<2 {
                let offset = (index * 2 + channel) * Self.segment
                samples.withUnsafeBufferPointer { p in
                    out[channel].withUnsafeMutableBufferPointer { dst in
                        vDSP_vadd(p.baseAddress!.advanced(by: offset), 1, dst.baseAddress!, 1, dst.baseAddress!, 1, vDSP_Length(Self.segment))
                    }
                }
            }
            return out
        }
    }

    private static func samples(_ tensor: NDArray) throws -> [Float] {
        let view = tensor.view(as: Float.self)
        guard let storage = view.contiguousElements else { throw StemSeparationError.invalidModel }
        return storage.withUnsafeBufferPointer { Array($0) }
    }

    private static func stats(_ x: [Float]) -> [Float] {
        // Double accumulation matches PyTorch's mean and unbiased standard deviation.
        let values = vDSP.floatToDouble(x)
        let mean = vDSP.mean(values)
        let variance = vDSP.sumOfSquares(vDSP.add(-mean, values)) / Double(values.count - 1)
        return [Float(mean), Float(sqrt(variance))]
    }
}
#endif
