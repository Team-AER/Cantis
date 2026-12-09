import AVFoundation
import Foundation

/// Cuts the part of a recording the musician kept, so it can be the clip a take is reimagined from. The recording
/// itself is never changed: the part is a new file in a `TemporaryWork` folder, which the launch and quit sweeps
/// remove. Run it off the main actor; a long recording takes a moment to copy.
enum ClipTrim {
    enum TrimError: LocalizedError, Equatable {
        case invalidRange
        case unreadable

        var errorDescription: String? {
            switch self {
            case .invalidRange: "Choose a part of the recording to keep."
            case .unreadable: "Cantis couldn’t read this recording."
            }
        }
    }

    /// The frames `start...end` seconds cover in a file of `length` frames at `sampleRate`, held to the file. Nil when
    /// nothing would be left.
    static func frames(from start: TimeInterval, to end: TimeInterval, sampleRate: Double,
                       length: AVAudioFramePosition) -> Range<AVAudioFramePosition>? {
        guard start.isFinite, end.isFinite, sampleRate.isFinite, sampleRate > 0, length > 0 else { return nil }
        let first = min(max(0, AVAudioFramePosition((start * sampleRate).rounded())), length)
        let last = min(max(0, AVAudioFramePosition((end * sampleRate).rounded())), length)
        return first < last ? first..<last : nil
    }

    /// Writes `start...end` seconds of `source` to a new uncompressed file (32-bit float PCM, the source's rate and
    /// channels, so nothing is lost) in a new `TemporaryWork` folder under `base`, and returns it. When the range
    /// keeps the whole file, returns `source` itself and writes nothing.
    static func keep(_ source: URL, from start: TimeInterval, to end: TimeInterval,
                     in base: URL = FileManager.default.temporaryDirectory) throws -> URL {
        let scoped = source.startAccessingSecurityScopedResource()
        defer { if scoped { source.stopAccessingSecurityScopedResource() } }
        let reader: AVAudioFile
        do { reader = try AVAudioFile(forReading: source) } catch { throw TrimError.unreadable }
        let format = reader.processingFormat
        guard let range = frames(from: start, to: end, sampleRate: reader.fileFormat.sampleRate, length: reader.length) else {
            throw TrimError.invalidRange
        }
        if range.lowerBound == 0, range.upperBound == reader.length { return source }

        // The processing format can run at a different rate from the file's in rare files; frames are counted in it.
        let ratio = format.sampleRate / reader.fileFormat.sampleRate
        let first = AVAudioFramePosition((Double(range.lowerBound) * ratio).rounded())
        let count = AVAudioFramePosition((Double(range.count) * ratio).rounded())
        let folder = try TemporaryWork.folder("trim", in: base)
        do {
            let stem = source.deletingPathExtension().lastPathComponent
            let destination = folder.appending(component: (stem.isEmpty ? "Clip" : stem) + ".caf", directoryHint: .notDirectory)
            var settings: [String: Any] = [
                AVFormatIDKey: kAudioFormatLinearPCM,
                AVSampleRateKey: format.sampleRate,
                AVNumberOfChannelsKey: format.channelCount,
                AVLinearPCMBitDepthKey: 32,
                AVLinearPCMIsFloatKey: true,
                AVLinearPCMIsBigEndianKey: false,
                AVLinearPCMIsNonInterleaved: false,
            ]
            if let layout = format.channelLayout, format.channelCount > 2 {
                settings[AVChannelLayoutKey] = RecordingStorage.layoutData(layout)
            }
            let writer = try AVAudioFile(forWriting: destination, settings: settings, commonFormat: .pcmFormatFloat32,
                                         interleaved: false)
            guard let block = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 65_536) else { throw TrimError.unreadable }
            reader.framePosition = first
            var remaining = count
            while remaining > 0 {
                try Task.checkCancellation()
                try reader.read(into: block, frameCount: AVAudioFrameCount(min(remaining, 65_536)))
                guard block.frameLength > 0 else { break }
                try writer.write(from: block)
                remaining -= AVAudioFramePosition(block.frameLength)
            }
            writer.close()
            guard remaining < count else { throw TrimError.unreadable }
            return destination
        } catch {
            try? FileManager.default.removeItem(at: folder)
            throw error
        }
    }
}
