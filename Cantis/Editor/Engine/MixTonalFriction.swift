import Accelerate
import AVFAudio
import Foundation

/// Spots persistent beating between strong partials in different layers. The listener judges the musical context.
enum MixTonalFriction {
    private static let window = 8_192
    private static let hop = window / 2
    private static let binWidth = MixSessionStore.sampleRate / Double(window)
    static let minimumFrames = window + 4 * hop

    private struct Partial {
        let frequency: Double
        let level: Double
    }

    private struct Pair {
        let focus: Double
        let backing: Double
        let score: Double

        func resembles(_ other: Self) -> Bool {
            abs(focus - other.focus) <= max(binWidth, focus * 0.012) &&
                abs(backing - other.backing) <= max(binWidth, backing * 0.012)
        }
    }

    static func strongest(in range: Range<Int64>, focus: MixTimelineReader,
                          accompaniment: MixTimelineReader) throws -> Range<Int64>? {
        guard range.count >= minimumFrames else { return nil }
        let count = AVAudioFrameCount(window)
        guard let primary = AVAudioPCMBuffer(pcmFormat: focus.format, frameCapacity: count),
              let backing = AVAudioPCMBuffer(pcmFormat: accompaniment.format, frameCapacity: count) else {
            throw MixAudioError.bufferAllocation
        }

        var passage = SustainedPassage(minimumFrames: Int64(minimumFrames))
        var anchor: Pair?
        for frame in stride(from: range.lowerBound, through: range.upperBound - Int64(window), by: hop) {
            try Task.checkCancellation()
            _ = try focus.read(into: primary, at: frame, count: Int64(window))
            _ = try accompaniment.read(into: backing, at: frame, count: Int64(window))
            guard let pair = strongestPair(primary, backing) else {
                anchor = nil
                passage.endPassage()
                continue
            }
            if anchor?.resembles(pair) != true {
                passage.endPassage()
                anchor = pair
            }
            passage.add(frame..<(frame + Int64(window)), qualifies: true)
        }
        return passage.best
    }

    private static func strongestPair(_ focus: AVAudioPCMBuffer, _ backing: AVAudioPCMBuffer) -> Pair? {
        guard let focusChannels = focus.floatChannelData, let backingChannels = backing.floatChannelData else { return nil }
        let focusLeft = rms(focusChannels[0]), focusRight = rms(focusChannels[1])
        let backingLeft = rms(backingChannels[0]), backingRight = rms(backingChannels[1])
        // The cue needs a shared channel. Hard-panned tracks in opposite channels don't beat in stereo.
        let left = min(focusLeft, backingLeft) >= min(focusRight, backingRight)
        let (focusLevel, backingLevel) = left ? (focusLeft, backingLeft) : (focusRight, backingRight)
        guard min(focusLevel, backingLevel) >= 0.008 else { return nil }
        let channel = left ? 0 : 1
        return strongestPair(partials(in: focusChannels[channel], level: focusLevel),
                             partials(in: backingChannels[channel], level: backingLevel))
    }

    private static func rms(_ samples: UnsafePointer<Float>) -> Double {
        let bufferSize = vDSP_Length(window)
        var value: Float = 0
        vDSP_rmsqv(samples, 1, &value, bufferSize)
        return Double(value)
    }

    private static func partials(in channel: UnsafePointer<Float>, level: Double) -> [Partial] {
        let samples = Array(UnsafeBufferPointer(start: channel, count: window))
        let spectrum = AudioFFT.magnitudes(samples: samples, fftSize: window)
        guard !spectrum.isEmpty else { return [] }
        let range = max(2, Int(75 / binWidth))..<min(spectrum.count - 2, Int(3_500 / binWidth))
        let peaks = range.filter { index in
            spectrum[index] >= 0.18 && spectrum[index] > spectrum[index - 1] && spectrum[index] >= spectrum[index + 1]
        }.sorted { spectrum[$0] > spectrum[$1] }.prefix(6)
        guard !peaks.isEmpty else { return [] }
        let totalPower = vDSP.sumOfSquares(spectrum)
        let peakPower = peaks.reduce(Float.zero) { sum, index in
            let center = spectrum[index]
            let left = spectrum[index - 1]
            let right = spectrum[index + 1]
            return sum + center * center + left * left + right * right
        }
        // Rhythmic attacks and broad noise rarely concentrate this much energy in a few narrow lobes.
        guard totalPower > 0, peakPower >= 0.48 * totalPower else { return [] }

        return peaks.map { index in
            let a = log(Double(max(0.000_001, spectrum[index - 1])))
            let b = log(Double(spectrum[index]))
            let c = log(Double(max(0.000_001, spectrum[index + 1])))
            let curvature = a - 2 * b + c
            let offset = curvature < 0 ? max(-0.5, min(0.5, 0.5 * (a - c) / curvature)) : 0
            return Partial(frequency: (Double(index) + offset) * binWidth, level: level * Double(spectrum[index]))
        }
    }

    private static func strongestPair(_ focus: [Partial], _ backing: [Partial]) -> Pair? {
        var strongest: Pair?
        for a in focus {
            for b in backing {
                let separation = abs(a.frequency - b.frequency)
                guard separation >= binWidth * 0.8 else { continue }
                // Sethares's fit to the Plomp–Levelt critical-band curves. Weight down masked partials.
                let x = 0.24 * separation / (0.021 * min(a.frequency, b.frequency) + 19)
                let beating = (exp(-3.5 * x) - exp(-5.75 * x)) / 0.18
                let balance = min(a.level, b.level) / max(a.level, b.level)
                let score = beating * balance
                if score >= 0.48, score > (strongest?.score ?? 0) {
                    strongest = Pair(focus: a.frequency, backing: b.frequency, score: score)
                }
            }
        }
        return strongest
    }
}
