import AudioToolbox
import AVFAudio
import Foundation

enum StemPCM {
    static let blockSize = 32_768

    static func writer(_ url: URL, format: AVAudioFormat) throws -> AVAudioFile {
        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        return try AVAudioFile(forWriting: url, settings: settings)
    }

    /// Clamp each disk read to the file and zero-fill any requested padding.
    /// Some codecs and the system resampler return short nonterminal reads.
    static func read(_ file: AVAudioFile, from start: Int, count: Int) throws -> [[Float]] {
        let channels = Int(file.processingFormat.channelCount)
        var samples = Array(repeating: [Float](repeating: 0, count: count), count: channels)
        let first = max(0, start), end = min(Int(file.length), start + count)
        guard first < end else { return samples }
        let capacity = AVAudioFrameCount(min(blockSize, end - first))
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: capacity),
              let pointers = buffer.floatChannelData else { throw StemSeparationError.processing }
        file.framePosition = AVAudioFramePosition(first)
        var position = first
        while position < end {
            try file.read(into: buffer, frameCount: min(capacity, AVAudioFrameCount(end - position)))
            let n = Int(buffer.frameLength)
            guard n > 0 else { throw StemSeparationError.unexpectedEnd }
            for c in 0..<channels {
                samples[c].withUnsafeMutableBufferPointer { dest in
                    dest.baseAddress!.advanced(by: position - start).update(from: pointers[c], count: n)
                }
            }
            position += n
        }
        return samples
    }

    static func write(_ channels: [[Float]], to output: AVAudioFile) throws {
        let length = channels[0].count
        guard let buffer = AVAudioPCMBuffer(pcmFormat: output.processingFormat, frameCapacity: AVAudioFrameCount(length)),
              let samples = buffer.floatChannelData else { throw StemSeparationError.processing }
        buffer.frameLength = AVAudioFrameCount(length)
        for ch in channels.indices {
            channels[ch].withUnsafeBufferPointer { samples[ch].update(from: $0.baseAddress!, count: length) }
        }
        try output.write(from: buffer)
    }

    static func resample(_ url: URL, channels: AVAudioChannelCount, rate: Double, to destination: URL) throws {
        var reference: ExtAudioFileRef?
        guard ExtAudioFileOpenURL(url as CFURL, &reference) == noErr, let file = reference else { throw StemSeparationError.unreadableClip }
        defer { ExtAudioFileDispose(file) }
        guard let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: channels),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(blockSize)) else {
            throw StemSeparationError.processing
        }
        var stream = format.streamDescription.pointee
        guard ExtAudioFileSetProperty(file, kExtAudioFileProperty_ClientDataFormat, UInt32(MemoryLayout.size(ofValue: stream)), &stream) == noErr else {
            throw StemSeparationError.processing
        }
        let output = try writer(destination, format: format)
        while true {
            try Task.checkCancellation()
            var frames = buffer.frameCapacity
            buffer.frameLength = frames
            guard ExtAudioFileRead(file, &frames, buffer.mutableAudioBufferList) == noErr else { throw StemSeparationError.unexpectedEnd }
            guard frames > 0 else { break }
            buffer.frameLength = frames
            try output.write(from: buffer)
        }
    }
}
