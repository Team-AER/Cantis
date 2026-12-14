#if canImport(CoreAI)
import Accelerate
import CoreAI
import Foundation

/// Core AI predicts the stereo complex spectrum. Accelerate reconstructs the
/// interleaved 48 kHz waveform with a centered, window-normalized inverse STFT.
struct FlashAudioDecoder {
    private let program: FlashProgram

    init(root: URL) async throws {
        let reader = try SafetensorsReader(url: root.appending(path: "decoder/weights.safetensors"))
        program = try await FlashProgram("decoder", weights: reader)
    }

    private func reconstruct(_ bins: [Float], frames: Int) throws -> [Float] {
        let size = 4096, hop = 480, samples = frames * hop
        guard let fft = vDSP_create_fftsetup(12, FFTRadix(kFFTRadix2)) else {
            throw SafetensorsReader.InvalidTensor("Could not prepare Flash audio reconstruction.")
        }
        defer { vDSP_destroy_fftsetup(fft) }
        let window: [Float] = (0..<size).map { 0.5 - 0.5 * cos(Float($0) * (2 * Float.pi / Float(size))) }
        var pcm = [Float](repeating: 0, count: samples * 2)
        var power = [Float](repeating: 0, count: samples)
        var real = [Float](repeating: 0, count: size)
        var imag = real
        for frame in 0..<frames {
            let start = frame * hop - size / 2
            let visible = max(0, -start)..<min(size, samples - start)
            for j in visible { power[start + j] += window[j] * window[j] }
            for channel in 0..<2 {
                let base = (channel * frames + frame) * size
                real[0] = bins[base]
                imag[0] = 0
                real[size / 2] = 0
                imag[size / 2] = 0
                for j in 1..<(size / 2) {
                    let a = bins[base + 2 * j], b = bins[base + 2 * j + 1]
                    real[j] = a
                    real[size - j] = a
                    imag[j] = b
                    imag[size - j] = -b
                }
                real.withUnsafeMutableBufferPointer { r in
                    imag.withUnsafeMutableBufferPointer { i in
                        var split = DSPSplitComplex(realp: r.baseAddress!, imagp: i.baseAddress!)
                        vDSP_fft_zip(fft, &split, 1, 12, FFTDirection(kFFTDirection_Inverse))
                    }
                }
                for j in visible { pcm[(start + j) * 2 + channel] += window[j] * real[j] }
            }
        }
        for i in pcm.indices { pcm[i] /= Float(size) * power[i / 2] }
        return pcm
    }

    func decode(_ latent: [Float], report: @Sendable (Int) -> Void) async throws -> [Float] {
        let total = latent.count / 128
        var pcm = [Float]()
        pcm.reserveCapacity(total * 3840)
        #if os(iOS)
        let windowFrames = 28, overlap = 12
        #else
        let windowFrames = 64, overlap = 16
        #endif
        var start = 0, position = 0
        while position < total {
            let end = min(total, start + windowFrames)
            let input = Array(latent[(start * 128)..<(end * 128)])
            let tensor = NDArray(scalars: input, shape: [end - start, 128])
            var channels = try await program.run("channels", "", ["latent": tensor])
            let frames = (end - start) * 4
            var bins = [Float]()
            for name in ["left", "right"] {
                let stream = try channels.tensor(name, [1, end - start, 8, 1024])
                var output = try await program.run("spectrum", "", ["latent": stream])
                bins += try output.tensor("bins", [1, frames, 2048, 2]).floats()
            }
            let samples = try reconstruct(bins, frames: frames)
            let stop = end == total ? total : end - overlap
            pcm += samples[((position - start) * 3840)..<((stop - start) * 3840)]
            position = stop
            report(position)
            start = min(start + windowFrames - 2 * overlap, total - windowFrames)
        }
        return pcm
    }
}
#endif
