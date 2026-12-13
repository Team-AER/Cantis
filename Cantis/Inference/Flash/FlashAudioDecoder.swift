import Foundation
import MLX

/// 25 Hz latent frames to interleaved stereo at 48 kHz. Both channels use
/// the same residual decoder after the first, shared time-frequency block.
struct FlashAudioDecoder {
    private let w: [String: MLXArray]
    private static let strides = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)]

    init(root: URL) throws {
        w = try loadArrays(url: root.appending(path: "decoder/weights.safetensors")).mapValues { $0.asType(.float16) }
        eval(Array(w.values))
    }

    private func snake(_ x: MLXArray, _ name: String) -> MLXArray {
        let alpha = w[name + ".alpha"]!, inverse = w[name + ".inverse_beta"]!
        if x.ndim == 3 { return x + inverse * square(sin(x * alpha)) }
        let y = x.asType(.float32)
        let wave = sin(y * alpha.reshaped(-1, 1))
        return (y + inverse.reshaped(-1, 1) * square(wave)).asType(x.dtype)
    }

    private func linear(_ x: MLXArray, _ name: String) -> MLXArray {
        matmul(x, w[name + ".weight"]!.T) + w[name + ".bias"]!
    }

    private func block(_ x: MLXArray, _ name: String, _ stride: (Int, Int)) throws -> MLXArray {
        try Task.checkCancellation()
        let (t, f) = stride
        let shortcut = linear(x, name + ".projection") + w[name + ".transposed_conv.bias"]!
        let activated = snake(x, name + ".act")
        eval(shortcut, activated)
        let y = conv2d(activated, w[name + ".conv1.weight"]!, padding: 1) + w[name + ".conv1.bias"]!
        let input = snake(y, name + ".act")
        eval(input)
        let filter = w[name + ".transposed_conv.weight"]!
        let output = convTransposed2d(input, filter, stride: [t, f],
                                      padding: [(filter.dim(1) - t) / 2, (filter.dim(2) - f) / 2])
        let shape = [x.dim(0), x.dim(1), t, x.dim(2), f, filter.dim(0)]
        let skip = shortcut.reshaped(x.dim(0), x.dim(1), 1, x.dim(2), 1, filter.dim(0))
        let result = (output.reshaped(shape) + skip).reshaped(output.shape)
        eval(result)
        return result
    }

    private func spectrum(_ latent: MLXArray) throws -> MLXArray {
        let x = latent.asType(.float16)[.newAxis]
        let prefix = "bottleneck_block."
        let first = linear(snake(x, prefix + "act"), prefix + "conv1")
        let second = linear(snake(first, prefix + "act2"), prefix + "conv2") + linear(x, prefix + "shortcut")
        let shared = try block(second.reshaped(1, latent.dim(0), 1024, 8).transposed(0, 1, 3, 2),
                               "pre_split_block", (1, 1))
        var streams = concatenated(shared.split(parts: 2, axis: -1), axis: 0)
        for (index, stride) in Self.strides.enumerated() {
            streams = try block(streams, "decoder_stream.\(index)", stride)
        }
        return (conv2d(streams, w["output_conv.weight"]!, padding: 3) + w["output_conv.bias"]!).asType(.float32)
    }

    // Centered inverse STFT. Each output sample normalizes only the windows
    // actually covering it, including the first and last half windows.
    private static let overlap = MLXFast.metalKernel(
        name: "cantis_flash_ola", inputNames: ["signal", "window", "count"], outputNames: ["pcm"],
        source: """
        int i = thread_position_in_grid.x;
        int sample = i / 2 + 2048;
        int base = (i % 2) * count;
        float value = 0, power = 0;
        for (int t = max(0, (sample - 4096 + 480) / 480); t <= min(count-1, sample / 480); ++t) {
            int j = sample - t * 480;
            value += window[j] * signal[(base + t) * 4096 + j];
            power += window[j] * window[j];
        }
        pcm[i] = value / power;
        """)

    func decode(_ latent: MLXArray, report: (Int) -> Void) throws -> [Float] {
        let total = latent.dim(0)
        let window = 0.5 - 0.5 * cos(MLXArray(0..<4096).asType(.float32) * (2 * Float.pi / 4096))
        var pcm = [Float]()
        pcm.reserveCapacity(total * 3840)
        // Preserve 16 frames of context on both sides of each join. Smaller mobile
        // windows bound the working set of the stereo transposed convolutions.
        #if os(iOS)
        let windowFrames = 40
        #else
        let windowFrames = 128
        #endif
        let overlap = 16
        var start = 0, position = 0
        while position < total {
            let end = min(total, start + windowFrames)
            let spectrum = try spectrum(latent[start..<end])
            let bins = spectrum[.ellipsis, 0] + spectrum[.ellipsis, 1].asImaginary()
            let signal = MLXFFT.irfft(concatenated([bins, MLXArray.zeros([2, bins.dim(1), 1], dtype: .complex64)], axis: 2), n: 4096)
            let size = (end - start) * 3840
            let samples = Self.overlap([signal, window, Int32(signal.dim(1))], grid: (size, 1, 1),
                                       threadGroup: (256, 1, 1), outputShapes: [[size]], outputDTypes: [.float32])[0]
            let stop = end == total ? total : end - overlap
            pcm += samples[((position - start) * 3840)..<((stop - start) * 3840)].asArray(Float.self)
            position = stop
            report(position)
            start = min(start + windowFrames - 2 * overlap, total - windowFrames)
        }
        return pcm
    }
}
