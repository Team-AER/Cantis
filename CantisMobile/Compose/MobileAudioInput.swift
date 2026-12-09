import AVFoundation
import Foundation

struct MobileAudioInput: Codable, Sendable {
    private enum Location: Codable, Sendable {
        case documents(String)
        case applicationSupport(String)
        case absolute(URL)

        init(url: URL) {
            let path = url.standardizedFileURL.path
            let documents = URL.documentsDirectory.standardizedFileURL.path + "/"
            let support = URL.applicationSupportDirectory.standardizedFileURL.path + "/"
            if path.hasPrefix(documents) {
                self = .documents(String(path.dropFirst(documents.count)))
            } else if path.hasPrefix(support) {
                self = .applicationSupport(String(path.dropFirst(support.count)))
            } else {
                self = .absolute(url)
            }
        }

        var url: URL {
            switch self {
            case .documents(let path): URL.documentsDirectory.appending(path: path)
            case .applicationSupport(let path): URL.applicationSupportDirectory.appending(path: path)
            case .absolute(let url): url
            }
        }
    }

    let name: String
    let duration: TimeInterval
    private let location: Location
    /// The library recording this audio is, or was cut from: the link between a take and the recording it came
    /// from. Inputs saved by earlier builds decode as nil.
    let recordingID: UUID?
    var url: URL { location.url }
    var isAvailable: Bool { MobileLibraryStore.hasFile(at: url) }

    /// `url` is the recording's own file, or a part of it cut for this take (see `ClipTrim`), in which case
    /// `duration` is that part's length.
    init(recording: MobilePersonalRecording, url: URL, duration: TimeInterval? = nil) {
        name = recording.originalName
        self.duration = duration ?? recording.duration
        location = Location(url: url)
        recordingID = recording.id
    }
}

enum MobileAudioError: LocalizedError {
    case empty, unsupported, decodingFailed, invalidLatent

    var errorDescription: String? {
        switch self {
        case .empty: "The recording has no readable audio."
        case .unsupported: "This recording could not be converted to stereo at 48 kHz."
        case .decodingFailed: "The selected recording could not be decoded."
        case .invalidLatent: "The model returned incompatible audio conditioning."
        }
    }
}

enum MobileAudioGeometry {
    static let sampleRate = 48_000
    static let samplesPerFrame = 1920
    static let latentWidth = 64
    static let referenceFrames = 750
    static let coverMinimumSeconds = 0.2
    static let latentSeconds = 0.04

    struct Clip: Sendable {
        let pcm: [Float]
        let decodedSamples: Int
        var duration: Double { Double(decodedSamples) / Double(sampleRate) }
        var latentFrames: Int { pcm.count / (samplesPerFrame * 2) }
    }

    /// Read up to the chosen duration from the recording. `padToPreset` fills the rest
    /// of the slot with zeros; without it the clip keeps only its own codec frames.
    static func decode(_ url: URL, preset: MobilePreset, padToPreset: Bool) throws -> Clip {
        guard url.isFileURL else { throw MobileAudioError.unsupported }
        let file = try AVAudioFile(forReading: url)
        let inputFormat = file.processingFormat
        let inputRate = inputFormat.sampleRate
        guard inputRate.isFinite, inputRate > 0, inputRate <= 768_000, inputFormat.channelCount > 0 else {
            throw MobileAudioError.unsupported
        }
        guard file.length > 0 else { throw MobileAudioError.empty }
        let sourceCeiling = min(file.length, AVAudioFramePosition((Double(preset.rawValue) * inputRate).rounded(.down)))
        let targetCeiling = preset.frames * samplesPerFrame
        let inputChunk: AVAudioFrameCount = min(8_192, max(1, 65_536 / inputFormat.channelCount))
        guard let targetFormat = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate),
                                               channels: 2, interleaved: false),
              let converter = AVAudioConverter(from: inputFormat, to: targetFormat),
              let input = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: inputChunk),
              let output = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: 8_192) else {
            throw MobileAudioError.unsupported
        }
        if inputFormat.channelCount == 1 { converter.channelMap = [0, 0] }
        final class Source: @unchecked Sendable {
            let file: AVAudioFile
            let buffer: AVAudioPCMBuffer
            var remaining: AVAudioFramePosition
            var failure: (any Error)?

            init(file: AVAudioFile, buffer: AVAudioPCMBuffer, remaining: AVAudioFramePosition) {
                self.file = file
                self.buffer = buffer
                self.remaining = remaining
            }

            func read(_ requested: AVAudioPacketCount, _ status: UnsafeMutablePointer<AVAudioConverterInputStatus>) -> AVAudioBuffer? {
                guard remaining > 0, requested > 0 else { status.pointee = .endOfStream; return nil }
                let count = AVAudioFrameCount(min(remaining, AVAudioFramePosition(requested),
                                                 AVAudioFramePosition(buffer.frameCapacity)))
                do {
                    buffer.frameLength = 0
                    try file.read(into: buffer, frameCount: count)
                    if buffer.frameLength > 0 {
                        remaining -= AVAudioFramePosition(buffer.frameLength)
                        status.pointee = .haveData
                        return buffer
                    }
                } catch {
                    failure = error
                }
                remaining = 0
                status.pointee = .endOfStream
                return nil
            }
        }
        let source = Source(file: file, buffer: input, remaining: sourceCeiling)
        var pcm = [Float](repeating: 0, count: targetCeiling * 2)
        var written = 0
        while written < targetCeiling {
            try Task.checkCancellation()
            let previousRemaining = source.remaining
            output.frameLength = 0
            var error: NSError?
            let status = converter.convert(to: output, error: &error) { source.read($0, $1) }
            if let failure = source.failure ?? error { throw failure }
            if status == .error { throw MobileAudioError.decodingFailed }

            let count = min(Int(output.frameLength), targetCeiling - written)
            if count > 0 {
                guard let channels = output.floatChannelData else { throw MobileAudioError.decodingFailed }
                for frame in 0..<count {
                    let left = channels[0][frame]
                    let right = channels[1][frame]
                    guard left.isFinite, right.isFinite else { throw MobileAudioError.decodingFailed }
                    pcm[(written + frame) * 2] = left
                    pcm[(written + frame) * 2 + 1] = right
                }
                written += count
            }
            if status == .endOfStream || (count == 0 && source.remaining == 0) { break }
            if count == 0 && previousRemaining == source.remaining { throw MobileAudioError.decodingFailed }
        }
        guard written > 0 else { throw MobileAudioError.empty }
        if !padToPreset {
            let aligned = ((written + samplesPerFrame - 1) / samplesPerFrame) * samplesPerFrame
            pcm.removeLast((targetCeiling - aligned) * 2)
        }
        return Clip(pcm: pcm, decodedSamples: written)
    }

    static func tiledLatent(_ source: [Float], frames: Int) throws -> [Float] {
        guard !source.isEmpty, source.count.isMultiple(of: latentWidth) else { throw MobileAudioError.invalidLatent }
        let count = frames * latentWidth
        if source.count >= count { return Array(source.prefix(count)) }
        var result: [Float] = []
        result.reserveCapacity(count)
        while result.count < count { result.append(contentsOf: source.prefix(count - result.count)) }
        return result
    }

    /// The clip's latents followed by the silence latent, filling a decoder slot of `frames`.
    static func filled(_ source: [Float], with silence: [Float], frames: Int) throws -> [Float] {
        guard !source.isEmpty, source.count.isMultiple(of: latentWidth), source.count <= frames * latentWidth,
              !silence.isEmpty, silence.count.isMultiple(of: latentWidth) else { throw MobileAudioError.invalidLatent }
        var result = source
        result.reserveCapacity(frames * latentWidth)
        while result.count < frames * latentWidth {
            result.append(contentsOf: silence.prefix(frames * latentWidth - result.count))
        }
        return result
    }

    static func context(source: [Float], preset: MobilePreset) throws -> [Float] {
        guard source.count == preset.frames * latentWidth else { throw MobileAudioError.invalidLatent }
        var context: [Float] = []
        context.reserveCapacity(source.count * 2)
        let mask = [Float](repeating: 1, count: latentWidth)
        for start in stride(from: 0, to: source.count, by: latentWidth) {
            context.append(contentsOf: source[start..<(start + latentWidth)])
            context.append(contentsOf: mask)
        }
        return context
    }
}
