import Accelerate
import AVFAudio
import Foundation

/// Phase-preserving separation in the source's own time/frequency grid. Tonal
/// and transient estimates use FitzGerald's harmonic/percussive median masks
/// (DAFx 2010). Both channels share a mask so stereo placement is preserved.
enum SpectralStemFilter {
    private static let size = 2048
    private static let hop = size / 4
    private static let radius = 8
    private static let bins = size / 2 + 1
    private static let blockHops = 96

    private struct Spectrum {
        var real: [Float]
        var imag: [Float]
    }

    private final class Transform {
        let setup: FFTSetup
        let window: [Float]
        let levels = vDSP_Length(11)

        init() throws {
            guard let setup = vDSP_create_fftsetup(levels, FFTRadix(kFFTRadix2)) else {
                throw StemSeparationError.processing
            }
            self.setup = setup
            window = vDSP.window(ofType: Float.self, usingSequence: .hanningDenormalized, count: size, isHalfWindow: false)
        }

        deinit { vDSP_destroy_fftsetup(setup) }

        func forward(_ samples: ArraySlice<Float>) -> Spectrum {
            let count = size / 2
            var real = [Float](repeating: 0, count: count)
            var imaginary = real
            let input = vDSP.multiply(window, samples)
            real.withUnsafeMutableBufferPointer { rp in
                imaginary.withUnsafeMutableBufferPointer { ip in
                    var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                    input.withUnsafeBufferPointer { ptr in
                        ptr.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: count) {
                            vDSP_ctoz($0, 2, &split, 1, vDSP_Length(count))
                        }
                    }
                    vDSP_fft_zrip(setup, &split, 1, levels, FFTDirection(FFT_FORWARD))
                }
            }
            return Spectrum(real: real, imag: imaginary)
        }

        func inverse(_ spectrum: Spectrum, mask: [Float]) -> [Float] {
            let count = size / 2
            let positive = mask.prefix(count)
            var real = vDSP.multiply(spectrum.real, positive)
            var imaginary = vDSP.multiply(spectrum.imag, positive)
            imaginary[0] = spectrum.imag[0] * mask[count] // Packed Nyquist bin
            var result = [Float](repeating: 0, count: size)
            real.withUnsafeMutableBufferPointer { rp in
                imaginary.withUnsafeMutableBufferPointer { ip in
                    var split = DSPSplitComplex(realp: rp.baseAddress!, imagp: ip.baseAddress!)
                    vDSP_fft_zrip(setup, &split, 1, levels, FFTDirection(FFT_INVERSE))
                    result.withUnsafeMutableBufferPointer { ptr in
                        ptr.baseAddress!.withMemoryRebound(to: DSPComplex.self, capacity: count) {
                            vDSP_ztoc(&split, 1, $0, 2, vDSP_Length(count))
                        }
                    }
                }
            }
            // Forward real FFT scales by two. Four overlapping periodic Hann
            // windows sum to 1.5 after squaring the synthesis window.
            return vDSP.multiply(1 / (3 * Float(size)), vDSP.multiply(result, window))
        }
    }

    /// A stereo-linked power spectrum, including DC and Nyquist separately.
    private static func power(_ spectra: [Spectrum]) -> [Float] {
        var total = [Float](repeating: 0, count: bins)
        for spectrum in spectra {
            let power = vDSP.add(vDSP.square(spectrum.real), vDSP.square(spectrum.imag))
            total[0] += spectrum.real[0] * spectrum.real[0]
            for k in 1..<(bins - 1) { total[k] += power[k] }
            total[bins - 1] += spectrum.imag[0] * spectrum.imag[0]
        }
        return vDSP.multiply(1 / Float(spectra.count), total)
    }

    /// A five-point median subsampled over a 17-frame or 17-bin neighborhood.
    /// The five-point comparison network operates on whole frequency vectors.
    private static func median(_ a: [Float], _ b: [Float], _ c: [Float], _ d: [Float], _ e: [Float]) -> [Float] {
        let low = vDSP.maximum(vDSP.minimum(a, b), vDSP.minimum(c, d))
        let high = vDSP.minimum(vDSP.maximum(a, b), vDSP.maximum(c, d))
        return vDSP.maximum(vDSP.minimum(low, high), vDSP.minimum(vDSP.maximum(low, high), e))
    }

    private static func harmonicMask(_ powers: [[Float]], at i: Int) -> [Float] {
        let harmonic = median(powers[i - 8], powers[i - 4], powers[i], powers[i + 4], powers[i + 8])
        let center = powers[i]
        func shifted(_ offset: Int) -> [Float] {
            if offset < 0 { return Array(repeating: center[0], count: -offset) + center.dropLast(-offset) }
            return center.dropFirst(offset) + Array(repeating: center[bins - 1], count: offset)
        }
        let transient = median(shifted(-8), shifted(-4), center, shifted(4), shifted(8))
        return vDSP.divide(harmonic, vDSP.add(1e-20, vDSP.add(harmonic, transient)))
    }

    static func separate(source: AVAudioFile, first: AVAudioFile, remainder: AVAudioFile,
                         progress: @Sendable (Double) -> Void) throws {
        let channels = Int(source.processingFormat.channelCount)
        let length = Int(source.length)
        let transform = try Transform()
        let context = radius
        for start in stride(from: 0, to: length, by: blockHops * hop) {
            try Task.checkCancellation()
            let frames = min(blockHops * hop, length - start)
            let synthesisHops = (frames + hop - 1) / hop + 3
            let totalHops = synthesisHops + 2 * context
            let firstFrame = start - (3 + context) * hop
            let readLength = (totalHops - 1) * hop + size
            let input = try StemPCM.read(source, from: firstFrame, count: readLength)
            var spectra: [[Spectrum]] = []
            var powers: [[Float]] = []
            for t in 0..<totalHops {
                let slice = (t * hop)..<(t * hop + size)
                let row = input.map { transform.forward($0[slice]) }
                powers.append(power(row))
                if t >= context, t < totalHops - context { spectra.append(row) }
            }

            var extracted = Array(repeating: [Float](repeating: 0, count: frames), count: channels)
            for t in 0..<synthesisHops {
                let mask = harmonicMask(powers, at: t + context)
                let base = (t - 3) * hop
                let localStart = max(0, base), localEnd = min(frames, base + size)
                for channel in 0..<channels {
                    let inverse = transform.inverse(spectra[t][channel], mask: mask)
                    extracted[channel].withUnsafeMutableBufferPointer { output in
                        inverse.withUnsafeBufferPointer { signal in
                            let destination = output.baseAddress!.advanced(by: localStart)
                            vDSP_vadd(destination, 1, signal.baseAddress!.advanced(by: localStart - base), 1,
                                      destination, 1, vDSP_Length(localEnd - localStart))
                        }
                    }
                }
            }
            guard let output = AVAudioPCMBuffer(pcmFormat: first.processingFormat, frameCapacity: AVAudioFrameCount(frames)),
                  let samples = output.floatChannelData else { throw StemSeparationError.processing }
            output.frameLength = AVAudioFrameCount(frames)
            for c in 0..<channels {
                extracted[c].withUnsafeBufferPointer { samples[c].update(from: $0.baseAddress!, count: frames) }
            }
            try first.write(from: output)
            let blockOffset = start - firstFrame
            for c in 0..<channels {
                input[c].withUnsafeBufferPointer {
                    vDSP_vsub(samples[c], 1, $0.baseAddress!.advanced(by: blockOffset), 1, samples[c], 1, vDSP_Length(frames))
                }
            }
            try remainder.write(from: output)
            progress(Double(start + frames) / Double(length))
        }
    }
}
