import Accelerate
import AVFAudio
import Foundation

/// Listening copies use one constant gain per take. The raw renders and the user's volume stay independent.
enum ComparisonPlaybackLevels {
    struct Pair: Sendable {
        let original, personal: URL
        let matched: Bool
    }

    private struct Measurement {
        let integrated: Double?
        let peak: Double

        // Keep at least 1 dB of reconstructed peak headroom in both previews.
        var availableGainDB: Double { peak > 0 ? -1 - 20 * log10(peak) : .infinity }
        var highestTarget: Double { integrated.map { $0 + availableGainDB } ?? .infinity }

        func gain(for target: Double) -> Float {
            let decibels = integrated.map { target - $0 } ?? min(0, availableGainDB)
            return Float(pow(10, decibels / 20))
        }
    }

    @concurrent
    static func prepare(original: URL, personal: URL, in folder: URL) async throws -> Pair {
        let a = try read(original)
        let b = try read(personal)
        let originalLevel = try measure(a)
        let personalLevel = try measure(b)
        let target = min(-18, originalLevel.highestTarget, personalLevel.highestTarget)
        let pair = Pair(original: folder.appendingPathComponent("Listening-original.wav"),
                        personal: folder.appendingPathComponent("Listening-personal.wav"),
                        matched: originalLevel.integrated != nil && personalLevel.integrated != nil)
        do {
            try write(a, gain: originalLevel.gain(for: target), to: pair.original)
            try write(b, gain: personalLevel.gain(for: target), to: pair.personal)
            try Task.checkCancellation()
            return pair
        } catch {
            try? FileManager.default.removeItem(at: pair.original)
            try? FileManager.default.removeItem(at: pair.personal)
            throw error
        }
    }

    private static func read(_ url: URL) throws -> AVAudioPCMBuffer {
        try Task.checkCancellation()
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        guard (1...2).contains(file.processingFormat.channelCount),
              let count = AVAudioFrameCount(exactly: file.length), count > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: count)
        else { throw CocoaError(.fileReadCorruptFile) }
        try file.read(into: buffer)
        guard buffer.frameLength == count else { throw CocoaError(.fileReadCorruptFile) }
        return buffer
    }

    private static func write(_ buffer: AVAudioPCMBuffer, gain: Float, to url: URL) throws {
        try Task.checkCancellation()
        guard let channels = buffer.floatChannelData else { throw CocoaError(.fileReadCorruptFile) }
        var scale = gain
        for index in 0..<Int(buffer.format.channelCount) {
            vDSP_vsmul(channels[index], 1, &scale, channels[index], 1, vDSP_Length(buffer.frameLength))
        }
        var settings = buffer.format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        try file.write(from: buffer)
    }

    // ITU-R BS.1770-5, Annex 1. Each 400 ms observation advances by 100 ms.
    private static func measure(_ buffer: AVAudioPCMBuffer) throws -> Measurement {
        guard let channels = buffer.floatChannelData else { throw CocoaError(.fileReadCorruptFile) }
        let sampleRate = buffer.format.sampleRate
        let hop = Int((0.1 * sampleRate).rounded())
        let frames = Int(buffer.frameLength)
        let window = 4 * hop
        guard hop > 0 else { throw CocoaError(.fileReadCorruptFile) }
        var energies = [Double](repeating: 0, count: frames < window ? 0 : 1 + (frames - window) / hop)
        var peak: Float = 0
        let coefficients = kWeighting(sampleRate: sampleRate)
        for channel in 0..<Int(buffer.format.channelCount) {
            try Task.checkCancellation()
            let samples = UnsafeBufferPointer(start: channels[channel], count: frames)
            peak = max(peak, truePeak(samples))
            guard var filter = vDSP.Biquad(coefficients: coefficients, channelCount: 1, sectionCount: 2, ofType: Float.self)
            else { throw CocoaError(.fileReadCorruptFile) }
            let filtered = filter.apply(input: samples)
            filtered.withUnsafeBufferPointer { values in
                for index in energies.indices {
                    let start = index * hop
                    let block = UnsafeBufferPointer(rebasing: values[start..<(start + window)])
                    energies[index] += Double(vDSP.sumOfSquares(block)) / Double(window)
                }
            }
        }
        // Absolute gate at −70 LKFS and relative gate 10 LU below the ungated mean.
        let absoluteGate = pow(10.0, (-70.0 + 0.691) / 10)
        let aboveAbsoluteGate = energies.filter { $0 > absoluteGate }
        guard !aboveAbsoluteGate.isEmpty else { return Measurement(integrated: nil, peak: Double(peak)) }
        let relativeGate = aboveAbsoluteGate.reduce(0, +) / Double(aboveAbsoluteGate.count) * 0.1
        let gated = aboveAbsoluteGate.filter { $0 > relativeGate }
        let integrated = -0.691 + 10 * log10(gated.reduce(0, +) / Double(gated.count))
        return Measurement(integrated: integrated, peak: Double(peak))
    }

    private static func kWeighting(sampleRate: Double) -> [Double] {
        let shelf = tan(.pi * 1681.974450955533 / sampleRate)
        let gain = pow(10.0, 3.999843853973347 / 20)
        let shelfSlope = shelf / 0.7071752369554196
        let shelfMid = pow(gain, 0.4996667741545416) * shelfSlope
        let squared = shelf * shelf
        let divisor = 1 + shelfSlope + squared
        let cutoff = tan(.pi * 38.13547087602444 / sampleRate)
        let highPassSlope = cutoff / 0.5003270373238773
        let highPassDivisor = 1 + highPassSlope + cutoff * cutoff
        return [(gain + shelfMid + squared) / divisor, 2 * (squared - gain) / divisor,
                (gain - shelfMid + squared) / divisor, 2 * (squared - 1) / divisor,
                (1 - shelfSlope + squared) / divisor,
                1, -2, 1, 2 * (cutoff * cutoff - 1) / highPassDivisor,
                (1 - highPassSlope + cutoff * cutoff) / highPassDivisor]
    }

    // Four polyphase FIRs from BS.1770-5 Annex 2, including the filter's leading and trailing tails.
    private static let peakKernels: [[Float]] = {
        let a: [Float] = [0.001708984375, 0.010986328125, -0.0196533203125, 0.033203125, -0.0594482421875,
                          0.1373291015625, 0.97216796875, -0.102294921875, 0.047607421875, -0.026611328125,
                          0.014892578125, -0.00830078125]
        let b: [Float] = [-0.0291748046875, 0.029296875, -0.0517578125, 0.089111328125, -0.16650390625,
                          0.465087890625, 0.77978515625, -0.2003173828125, 0.1015625, -0.0582275390625,
                          0.0330810546875, -0.0189208984375]
        return [a, b, Array(b.reversed()), Array(a.reversed())]
    }()

    private static func truePeak(_ samples: UnsafeBufferPointer<Float>) -> Float {
        let tail = [Float](repeating: 0, count: peakKernels[0].count - 1)
        var padded = tail
        padded.append(contentsOf: samples)
        padded.append(contentsOf: tail)
        var maximum = vDSP.maximumMagnitude(samples)
        for kernel in peakKernels {
            maximum = max(maximum, vDSP.maximumMagnitude(vDSP.correlate(padded, withKernel: kernel)))
        }
        return maximum
    }
}
