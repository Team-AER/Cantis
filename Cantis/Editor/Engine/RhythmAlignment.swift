import Accelerate
import AVFAudio
import Foundation

/// Compares transient-derived beat positions without modifying either recording.
enum RhythmAlignment {
    struct Input: Sendable {
        let url: URL
        let channels: [Int]
        let trim: Range<Double>
        let position: Double
    }

    struct Anchor: Equatable, Sendable {
        let source: Double
        let target: Double
    }

    struct Hint: Sendable {
        let position: Double?
        let clipBPM: Double
        let referenceBPM: Double
        let anchors: [Anchor]

        var stretch: Double { clipBPM / referenceBPM }
    }

    static let analysisDuration: Double = 30
    private static let framesPerSecond = 200.0
    private static let fftSize = 2_048
    private static let frequencyBands: [Double] = [45, 110, 220, 440, 880, 1_760, 3_520, 7_040, 12_000]

    static func hint(for clip: Input, against reference: Input) throws -> Hint? {
        // Compare against the part of a long reference that is near the clip's current entrance.
        guard clip.position.isFinite, reference.position.isFinite, clip.position >= 0,
              reference.position >= 0, !clip.trim.isEmpty, !reference.trim.isEmpty else { return nil }
        let referenceEnd = reference.position + reference.trim.upperBound - reference.trim.lowerBound
        guard clip.position <= referenceEnd + 2 else { return nil }
        let leadIn = max(0, clip.position - reference.position - 2)
        let start = reference.trim.lowerBound + leadIn
        guard start < reference.trim.upperBound else { return nil }
        let nearby = Input(url: reference.url, channels: reference.channels,
                           trim: start..<reference.trim.upperBound, position: reference.position + leadIn)
        guard let source = try pulse(clip), let target = try pulse(nearby) else { return nil }

        // Start near the existing entrance. The first complete beat need not be at the trimmed edge.
        let available = target.beats.dropLast(3)
        let nearest = available.enumerated().min { a, b in
            abs(nearby.position + a.element - source.beats[0] - clip.position)
                < abs(nearby.position + b.element - source.beats[0] - clip.position)
        }
        guard let nearest else { return nil }

        let paired = zip(source.beats, target.beats.dropFirst(nearest.offset)).map { source, target in
            Anchor(source: clip.trim.lowerBound + source, target: nearby.position + target)
        }
        guard paired.count >= 4 else { return nil }

        let offsets = paired.map { $0.target - ($0.source - clip.trim.lowerBound) }
        let offset = median(offsets)
        let disagreement = median(offsets.map { abs($0 - offset) })
        let span = paired[paired.count - 1].source - paired[0].source
        let tempoDrift = span * abs(target.period / source.period - 1)
        let timingChanges = disagreement > 0.028 || tempoDrift > 0.065
        let earliest = offsets[0]
        let latest = offsets[offsets.count - 1]
        let possiblePosition = !timingChanges && abs(earliest - latest) <= 0.085 && offset >= -0.010
            ? max(0, offset) : nil
        return Hint(position: possiblePosition, clipBPM: 60 / source.period,
                    referenceBPM: 60 / target.period, anchors: paired)
    }

    private struct Pulse {
        let period: Double
        let beats: [Double]
    }

    private static func pulse(_ input: Input) throws -> Pulse? {
        let recording = try AVAudioFile(forReading: input.url, commonFormat: .pcmFormatFloat32, interleaved: false)
        let sampleRate = recording.processingFormat.sampleRate
        let duration = input.trim.upperBound - input.trim.lowerBound
        guard sampleRate.isFinite, sampleRate >= 8_000,
              input.trim.lowerBound >= 0, input.trim.upperBound.isFinite,
              duration >= 2, !input.channels.isEmpty,
              input.channels.allSatisfy({ (0..<Int(recording.processingFormat.channelCount)).contains($0) })
        else { return nil }

        let start = input.trim.lowerBound * sampleRate
        guard start < Double(recording.length) else { return nil }
        recording.framePosition = Int64(start.rounded())
        let length = min(recording.length - recording.framePosition,
                         Int64((min(duration, analysisDuration) * sampleRate).rounded()))
        guard length > 0, length <= Int64(UInt32.max),
              let buffer = AVAudioPCMBuffer(pcmFormat: recording.processingFormat, frameCapacity: AVAudioFrameCount(length))
        else { return nil }
        try recording.read(into: buffer)
        guard let channels = buffer.floatChannelData else { return nil }

        // Work from the strongest selected channel so opposing stereo phases cannot erase an attack.
        let count = Int(buffer.frameLength)
        guard count > 0 else { return nil }
        let channel = input.channels.max { first, second in
            meanSquare(channels[first], count: count) < meanSquare(channels[second], count: count)
        } ?? input.channels[0]
        let samples = UnsafeBufferPointer(start: channels[channel], count: count)
        let envelope = try onsetEnvelope(samples, sampleRate: sampleRate)
        guard let interval = preferredPeriod(envelope), let track = beatTrack(envelope, period: interval)
        else { return nil }
        return track
    }

    private static func meanSquare(_ values: UnsafePointer<Float>, count: Int) -> Float {
        var power: Float = 0
        vDSP_measqv(values, 1, &power, vDSP_Length(count))
        return power
    }

    /// Positive log-band spectral flux. A centred window and a nearby peak give a time in source seconds.
    private static func onsetEnvelope(_ samples: UnsafeBufferPointer<Float>, sampleRate: Double) throws -> [Double] {
        var peak: Float = 0
        vDSP_maxmgv(samples.baseAddress!, 1, &peak, vDSP_Length(samples.count))
        guard peak.isFinite, peak > 0.000_03,
              let setup = vDSP_DFT_zop_CreateSetup(nil, vDSP_Length(fftSize), .FORWARD) else { return [] }
        defer { vDSP_DFT_DestroySetup(setup) }

        let hop = max(1, Int((sampleRate / framesPerSecond).rounded()))
        let bins = frequencyBands.map { min(fftSize / 2, max(1, Int(($0 * Double(fftSize) / sampleRate).rounded()))) }
        let imaginary = [Float](repeating: 0, count: fftSize)
        var real = imaginary, spectrumReal = imaginary, spectrumImaginary = imaginary
        var window = imaginary
        vDSP_hann_window(&window, vDSP_Length(fftSize), Int32(vDSP_HANN_NORM))
        var previous = [Double](repeating: 0, count: bins.count - 1)
        var envelope: [Double] = []
        envelope.reserveCapacity(samples.count / hop)
        let scale = 80 / (Double(peak) * Double(fftSize))

        for center in stride(from: 0, to: samples.count, by: hop) {
            if center % (hop * 128) == 0 { try Task.checkCancellation() }
            let begin = center - fftSize / 2
            for i in real.indices {
                let index = begin + i
                real[i] = samples.indices.contains(index) ? samples[index] * window[i] : 0
            }
            vDSP_DFT_Execute(setup, real, imaginary, &spectrumReal, &spectrumImaginary)
            var flux = 0.0
            for band in previous.indices {
                let range = bins[band]..<bins[band + 1]
                if range.isEmpty { continue }
                var power = 0.0
                for index in range {
                    let re = Double(spectrumReal[index]), im = Double(spectrumImaginary[index])
                    power += re * re + im * im
                }
                let level = log1p(scale * sqrt(power))
                flux += max(0, level - previous[band])
                previous[band] = level
            }
            envelope.append(flux)
        }
        if !envelope.isEmpty { envelope[0] = 0 }
        return envelope
    }

    /// Compare a pulse and its harmonics so subdivisions alone do not become the tempo.
    private static func preferredPeriod(_ onset: [Double]) -> Int? {
        guard onset.count >= Int(framesPerSecond * 2), let peak = onset.max(), peak > 0.003 else { return nil }
        let mean = onset.reduce(0, +) / Double(onset.count)
        let centered = onset.map { $0 - mean }
        let energy = centered.reduce(0) { $0 + $1 * $1 }
        guard energy > 0 else { return nil }
        let low = Int(framesPerSecond * 60 / 175), high = Int(framesPerSecond * 60 / 55)
        let limit = min(high * 2 + 2, centered.count - 1)
        let correlation = (0...limit).map { lag in
            var total = 0.0
            for i in lag..<centered.count { total += centered[i] * centered[i - lag] }
            return total / energy
        }
        var winner = 0
        var score = 0.0
        for lag in low...min(high, limit - 1) {
            let base = correlation[lag]
            guard base >= correlation[lag - 1], base > correlation[lag + 1], base > 0.085 else { continue }
            let twice = lag * 2 <= limit ? max(0, correlation[lag * 2]) : 0
            let half = max(0, correlation[lag / 2])
            let bpm = 60 * framesPerSecond / Double(lag)
            let prior = exp(-0.5 * pow(log2(bpm / 105) / 0.8, 2))
            let candidate = (base + 0.45 * twice + 0.25 * half) * prior
            if candidate > score { winner = lag; score = candidate }
        }
        return score >= 0.14 ? winner : nil
    }

    /// Ellis-style dynamic programming. Reward observed attacks, penalise departures from the pulse,
    /// and allow a quiet beat between attacks to follow the locally changing timing.
    private static func beatTrack(_ onset: [Double], period: Int) -> Pulse? {
        let levels = onset.sorted()
        let scale = levels[Int(Double(levels.count - 1) * 0.96)]
        guard scale > 0.002 else { return nil }
        let local = onset.map { min(2, $0 / scale) }
        let minStep = Int(Double(period) * 0.72), maxStep = Int(Double(period) * 1.28)
        var score = Array(repeating: 0.0, count: local.count)
        var predecessor = Array(repeating: -1, count: local.count)
        let costs = (minStep...maxStep).map { 8 * pow(log(Double($0) / Double(period)), 2) }
        for i in local.indices {
            var best = 0.0
            if i >= minStep {
                for step in minStep...min(maxStep, i) {
                    let candidate = score[i - step] - costs[step - minStep]
                    if candidate > best {
                        best = candidate
                        predecessor[i] = i - step
                    }
                }
            }
            score[i] = best + local[i] - 0.35
        }
        guard var end = score.indices.max(by: { score[$0] < score[$1] }) else { return nil }
        var beats: [Int] = []
        while end >= 0 {
            beats.append(end)
            end = predecessor[end]
        }
        beats.reverse()
        guard let first = beats.first, let last = beats.last, beats.count >= 4, last - first >= period * 3
        else { return nil }
        let supported = beats.filter { local[$0] >= 0.4 }.count
        guard supported >= 4, Double(supported) >= Double(beats.count) * 0.55 else { return nil }
        let intervals = zip(beats.dropFirst(), beats).map { Double($0 - $1) / framesPerSecond }
        return Pulse(period: median(intervals), beats: beats.map { Double($0) / framesPerSecond })
    }

    private static func median(_ samples: [Double]) -> Double {
        let sorted = samples.sorted()
        let mid = sorted.count / 2
        return sorted.count.isMultiple(of: 2) ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid]
    }
}
