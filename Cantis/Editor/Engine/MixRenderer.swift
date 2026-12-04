import Accelerate
import AVFAudio
import Foundation

struct MixRenderResult: Sendable {
    let duration: Double
    /// Positive when the complete mix needed attenuation to fit a PCM export.
    let attenuationDB: Double
}

extension MixSessionStore {
    /// Both playback and export use this stereo mix. The floating-point intermediate allows
    /// a single, constant attenuation for an overloaded mix without flattening its transients.
    @discardableResult
    func render(_ session: MixSession, to url: URL) throws -> MixRenderResult {
        try Self.validate(session)
        let manager = FileManager.default
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }

        let staging = try manager.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                      appropriateFor: url, create: true)
        defer { try? manager.removeItem(at: staging) }
        let intermediate = staging.appending(path: "mix.caf")
        let completed = staging.appending(path: "mix.wav")
        let peak = try mixFloat(session, to: intermediate)
        let gain: Float = peak > 1 ? 1 / peak : 1
        try Self.writeWave(from: intermediate, to: completed, gain: gain)
        try Task.checkCancellation()
        if manager.fileExists(atPath: url.path) {
            _ = try manager.replaceItemAt(url, withItemAt: completed)
        } else {
            try manager.moveItem(at: completed, to: url)
        }
        return MixRenderResult(duration: session.duration, attenuationDB: -20 * log10(Double(gain)))
    }

    /// Supply the selected source region to downstream processing, independently of its mixer fader.
    func renderClip(_ track: MixTrack, in sessionID: UUID, to url: URL, timelineLength: Int64? = nil) throws {
        var source = track
        source.offset = 0
        var session = MixSession()
        session.tracks = [source]
        try Self.validate(session)

        let reader = try AVAudioFile(forReading: sourceURL(for: track, in: sessionID), commonFormat: .pcmFormatFloat32, interleaved: false)
        guard track.channels.allSatisfy({ $0 < reader.processingFormat.channelCount }),
              let format = AVAudioFormat(standardFormatWithSampleRate: Self.sampleRate, channels: AVAudioChannelCount(track.channelCount)),
              let input = AVAudioPCMBuffer(pcmFormat: reader.processingFormat, frameCapacity: Self.blockSize),
              let output = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: Self.blockSize),
              let from = input.floatChannelData, let to = output.floatChannelData else { throw MixAudioError.invalidTrack }
        let start = Self.frame(track.trimStart), end = Self.frame(track.trimEnd)
        guard start < end, end <= reader.length else { throw MixAudioError.invalidTrack }
        reader.framePosition = start
        let writer = try Self.floatFile(at: url, format: format)
        let leadingFrames = timelineLength == nil ? 0 : Self.frame(track.offset)
        let trailingFrames = (timelineLength ?? (end - start)) - leadingFrames - (end - start)
        guard leadingFrames >= 0, trailingFrames >= 0 else { throw MixAudioError.invalidTrack }
        func writeSilence(_ frames: Int64) throws {
            guard frames > 0 else { return }
            for side in 0..<track.channelCount { vDSP_vclr(to[side], 1, vDSP_Length(Self.blockSize)) }
            var left = frames
            while left > 0 {
                try Task.checkCancellation()
                output.frameLength = AVAudioFrameCount(min(left, Int64(Self.blockSize)))
                try writer.write(from: output)
                left -= Int64(output.frameLength)
            }
        }
        try writeSilence(leadingFrames)
        var remaining = end - start
        while remaining > 0 {
            try Task.checkCancellation()
            let count = AVAudioFrameCount(min(Int64(Self.blockSize), remaining))
            try reader.read(into: input, frameCount: count)
            guard input.frameLength > 0 else { throw MixAudioError.emptySource }
            output.frameLength = input.frameLength
            for (side, channel) in track.channels.enumerated() {
                to[side].update(from: from[channel], count: Int(input.frameLength))
                if track.isPolarityInverted == true, track.channelCount == 1 || side == 1 {
                    vDSP_vneg(to[side], 1, to[side], 1, vDSP_Length(input.frameLength))
                }
            }
            try writer.write(from: output)
            remaining -= Int64(input.frameLength)
        }
        try writeSilence(trailingFrames)
    }

    static func validate(_ session: MixSession) throws {
        guard !session.tracks.isEmpty else { throw MixAudioError.emptyMix }
        let maxTime = Double(Int64.max / 4) / sampleRate
        for track in session.tracks {
            guard track.sourceDuration.isFinite, track.sourceDuration <= maxTime,
                  track.trimStart >= 0, track.trimStart < track.trimEnd, track.trimEnd <= track.sourceDuration,
                  track.offset >= 0, track.offset <= maxTime,
                  track.gainDB.isFinite, track.gainDB <= 48, (-1...1).contains(track.pan),
                  (1...2).contains(track.channels.count), track.channels.allSatisfy({ $0 >= 0 })
            else { throw MixAudioError.invalidTrack }
        }
    }

    private func mixFloat(_ session: MixSession, to url: URL) throws -> Float {
        let timeline = try MixTimelineReader(session: session, store: self)
        let format = timeline.format
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: Self.blockSize) else {
            throw MixAudioError.bufferAllocation
        }
        let writer = try Self.floatFile(at: url, format: format)
        var position: Int64 = 0
        var peak = Float.zero
        while position < timeline.length {
            try Task.checkCancellation()
            let count = min(Int64(Self.blockSize), timeline.length - position)
            let blockPeak = try timeline.read(into: buffer, at: position, count: count)
            peak = max(peak, blockPeak)
            try writer.write(from: buffer)
            position += count
        }
        return peak
    }

    static func frame(_ seconds: Double) -> Int64 {
        Int64((seconds * sampleRate).rounded())
    }

    private static func writeWave(from source: URL, to destination: URL, gain: Float) throws {
        let reader = try AVAudioFile(forReading: source, commonFormat: .pcmFormatFloat32, interleaved: false)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: reader.processingFormat, frameCapacity: blockSize),
              let channels = buffer.floatChannelData else { throw MixAudioError.bufferAllocation }
        let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM,
                                      AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: 2,
                                      AVLinearPCMBitDepthKey: 24, AVLinearPCMIsFloatKey: false,
                                      AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false]
        let writer = try AVAudioFile(forWriting: destination, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        var multiplier = gain
        while reader.framePosition < reader.length {
            try Task.checkCancellation()
            try reader.read(into: buffer, frameCount: blockSize)
            guard buffer.frameLength > 0 else { throw MixAudioError.emptySource }
            if gain < 1 {
                for channel in 0..<2 {
                    vDSP_vsmul(channels[channel], 1, &multiplier, channels[channel], 1, vDSP_Length(buffer.frameLength))
                }
            }
            try writer.write(from: buffer)
        }
    }
}

/// One owner reads this cursor at a time. Export and transport share the exact same mixer.
final class MixTimelineReader {
    let format: AVAudioFormat
    private(set) var length: Int64 = 0
    private(set) var leftPeak = Float.zero
    private(set) var rightPeak = Float.zero
    private let store: MixSessionStore
    private var inputs: [UUID: MixInput] = [:]
    private var orderedInputs: [MixInput] = []

    init(session: MixSession, store: MixSessionStore) throws {
        self.store = store
        guard let stereo = AVAudioFormat(standardFormatWithSampleRate: MixSessionStore.sampleRate, channels: 2) else {
            throw MixAudioError.unsupportedAudio
        }
        format = stereo
        try update(session)
    }

    func update(_ session: MixSession) throws {
        try MixSessionStore.validate(session)
        var updated: [UUID: MixInput] = [:]
        var ordered: [MixInput] = []
        let lastFrame = session.tracks.map { $0.timelineFrames.upperBound }.max() ?? 0
        for track in session.audibleTracks {
            let url = store.sourceURL(for: track, in: session.id)
            let input: MixInput
            if let existing = inputs[track.id], existing.url == url {
                input = existing
            } else {
                input = try MixInput(url: url)
            }
            try input.update(track)
            updated[track.id] = input
            ordered.append(input)
        }
        guard lastFrame > 0 else { throw MixAudioError.emptyMix }
        inputs = updated
        orderedInputs = ordered
        length = lastFrame
    }

    func read(into buffer: AVAudioPCMBuffer, at position: Int64, count: Int64) throws -> Float {
        guard let samples = buffer.floatChannelData, count <= buffer.frameCapacity else { throw MixAudioError.bufferAllocation }
        buffer.frameLength = AVAudioFrameCount(count)
        for side in 0..<2 { vDSP_vclr(samples[side], 1, vDSP_Length(count)) }
        for input in orderedInputs { try input.add(to: samples, from: position, until: position + count) }
        vDSP_maxmgv(samples[0], 1, &leftPeak, vDSP_Length(count))
        vDSP_maxmgv(samples[1], 1, &rightPeak, vDSP_Length(count))
        return max(leftPeak, rightPeak)
    }
}

private final class MixInput {
    let url: URL
    private let file: AVAudioFile
    private let buffer: AVAudioPCMBuffer
    private var channels: [Int] = []
    private var gains: [Float] = []
    private var sourceStart: Int64 = 0
    private var start: Int64 = 0
    private var end: Int64 = 0

    init(url: URL) throws {
        self.url = url
        guard FileManager.default.fileExists(atPath: url.path) else { throw MixAudioError.missingAudio }
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        self.file = file
        guard file.processingFormat.sampleRate == MixSessionStore.sampleRate,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: MixSessionStore.blockSize)
        else { throw MixAudioError.invalidTrack }
        self.buffer = buffer
    }

    func update(_ track: MixTrack) throws {
        guard track.channels.allSatisfy({ $0 < file.processingFormat.channelCount }) else { throw MixAudioError.invalidTrack }
        sourceStart = MixSessionStore.frame(track.trimStart)
        let last = MixSessionStore.frame(track.trimEnd)
        guard last <= file.length else { throw MixAudioError.invalidTrack }
        start = MixSessionStore.frame(track.offset)
        end = start + last - sourceStart
        channels = track.channels
        let amplitude = pow(10, track.gainDB / 20)
        let polarity = track.isPolarityInverted == true ? -1.0 : 1.0
        if channels.count == 2 {
            gains = [Float(amplitude * (1 - max(0, track.pan))), Float(polarity * amplitude * (1 + min(0, track.pan)))]
        } else {
            // Equal-power panning places a mono source onto the stereo bus.
            let angle = (track.pan + 1) * .pi / 4
            gains = [Float(polarity * amplitude * cos(angle)), Float(polarity * amplitude * sin(angle))]
        }
    }

    func add(to output: UnsafePointer<UnsafeMutablePointer<Float>>, from blockStart: Int64, until blockEnd: Int64) throws {
        let first = max(blockStart, start), last = min(blockEnd, end)
        guard first < last else { return }
        let count = AVAudioFrameCount(last - first)
        let position = sourceStart + first - start
        if file.framePosition != position { file.framePosition = position }
        var read: AVAudioFrameCount = 0
        while read < count {
            try file.read(into: buffer, frameCount: count - read)
            guard buffer.frameLength > 0, let samples = buffer.floatChannelData else { throw MixAudioError.emptySource }
            for side in 0..<2 {
                let input = samples[channels[channels.count == 1 ? 0 : side]]
                let destination = output[side] + Int(first - blockStart) + Int(read)
                var gain = gains[side]
                vDSP_vsma(input, 1, &gain, destination, 1, destination, 1, vDSP_Length(buffer.frameLength))
            }
            read += buffer.frameLength
        }
    }
}
