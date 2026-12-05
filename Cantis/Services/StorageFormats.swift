import AVFoundation
import Foundation
import os

// The formats Cantis stores what it makes in, and the musician's choices among them. Shared by the Mac and the
// iPhone and iPad apps: both read and write the same `StoragePreferences` keys in their own defaults.

/// How a new take is stored. Takes are made for listening, so the default is a transparent AAC.
enum TakeAudioFormat: String, CaseIterable, Identifiable, Codable, Sendable {
    /// AAC at about 128 kbps: a tenth of the WAV, fine for sketches and phones.
    case smallest
    /// AAC at 256 kbps, constrained VBR, the iTunes Plus rate: indistinguishable from the source for listening.
    case balanced
    /// Apple Lossless at 16 bits: bit-for-bit the 16-bit PCM Cantis used to write, about half the size.
    case lossless
    /// 16-bit WAV, as Cantis wrote before these choices.
    case uncompressed

    static let standard = TakeAudioFormat.balanced

    var id: String { rawValue }

    var title: String {
        switch self {
        case .smallest: "Smallest"
        case .balanced: "Balanced"
        case .lossless: "Lossless"
        case .uncompressed: "Uncompressed"
        }
    }

    /// The codec in a few words, as Settings shows it.
    var codec: String {
        switch self {
        case .smallest: "AAC, 128 kbps"
        case .balanced: "AAC, 256 kbps"
        case .lossless: "Apple Lossless, 16-bit"
        case .uncompressed: "WAV, 16-bit PCM"
        }
    }

    var fileExtension: String { self == .uncompressed ? "wav" : "m4a" }

    var isLossy: Bool { self == .smallest || self == .balanced }

    /// What a minute of 48 kHz stereo takes, roughly. AAC is close to its bit rate; Apple Lossless depends on the
    /// music, so this is a typical figure for a full mix.
    var bytesPerMinute: Int64 {
        switch self {
        case .smallest: 1_000_000
        case .balanced: 1_950_000
        case .lossless: 6_500_000
        case .uncompressed: 11_520_000
        }
    }

    /// `AVAudioFile` settings for this format.
    func settings(sampleRate: Double, channels: Int) -> [String: Any] {
        var settings: [String: Any] = [AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: channels]
        switch self {
        case .smallest, .balanced:
            settings[AVFormatIDKey] = kAudioFormatMPEG4AAC
            settings[AVEncoderBitRateStrategyKey] = AVAudioBitRateStrategy_VariableConstrained
            // Stereo rates; a mono take gets half.
            settings[AVEncoderBitRateKey] = (self == .smallest ? 128_000 : 256_000) * min(2, max(1, channels)) / 2
            settings[AVEncoderAudioQualityKey] = AVAudioQuality.max.rawValue
        case .lossless:
            settings[AVFormatIDKey] = kAudioFormatAppleLossless
            settings[AVEncoderBitDepthHintKey] = 16
        case .uncompressed:
            settings[AVFormatIDKey] = kAudioFormatLinearPCM
            settings[AVLinearPCMBitDepthKey] = 16
            settings[AVLinearPCMIsFloatKey] = false
            settings[AVLinearPCMIsBigEndianKey] = false
            settings[AVLinearPCMIsNonInterleaved] = false
        }
        return settings
    }
}

/// How audio that is edited and rendered again is stored: Mix lanes and the stems separation adds to them. Lossy
/// codecs would lose a little more each time, so the default is lossless.
enum WorkingAudioFormat: String, CaseIterable, Identifiable, Codable, Sendable {
    /// Apple Lossless in CAF: 16-bit for 16-bit or compressed sources, 24-bit otherwise. Audio louder than full
    /// scale, which Apple Lossless can't hold, stays 32-bit float.
    case lossless
    /// 32-bit float CAF, as Cantis wrote before these choices.
    case uncompressed

    static let standard = WorkingAudioFormat.lossless

    var id: String { rawValue }

    var title: String { self == .lossless ? "Lossless" : "Uncompressed" }

    var codec: String { self == .lossless ? "Apple Lossless, 16 or 24-bit" : "32-bit float PCM" }

    /// A minute of 48 kHz stereo, roughly.
    var bytesPerMinute: Int64 { self == .lossless ? 7_000_000 : 23_040_000 }
}

/// How covers are stored. HEIC through ImageIO wherever the system has an HEVC encoder; JPEG otherwise.
enum CoverQuality: String, CaseIterable, Identifiable, Codable, Sendable {
    /// HEIC at the pressed sleeve's own 1024 px, which covers the largest jacket and Now Playing.
    case efficient
    /// HEIC at up to 1536 px with finer compression, for printing or very large screens.
    case high

    static let standard = CoverQuality.efficient

    var id: String { rawValue }

    var title: String { self == .efficient ? "Efficient" : "High quality" }

    var maximumSide: Int { self == .efficient ? 1024 : 1536 }

    var compression: Double { self == .efficient ? 0.72 : 0.9 }

    var codec: String { "HEIC, up to \(maximumSide) px" }

    /// A typical cover, roughly.
    var typicalBytes: Int64 { self == .efficient ? 140_000 : 520_000 }
}

/// What Cantis keeps when the musician brings in a recording.
enum RecordingStoragePolicy: String, CaseIterable, Identifiable, Codable, Sendable {
    /// The file exactly as it came.
    case keepOriginal
    /// Uncompressed integer PCM (WAV, AIFF, CAF) becomes Apple Lossless: the same samples, bit for bit, in about
    /// half the space. Compressed files and floating-point PCM are kept as they came.
    case storeLossless

    static let standard = RecordingStoragePolicy.storeLossless

    var id: String { rawValue }

    var title: String { self == .keepOriginal ? "Keep original" : "Store lossless" }
}

/// The musician's storage choices.
struct StoragePreferences: Equatable, Sendable {
    var takes = TakeAudioFormat.standard
    var working = WorkingAudioFormat.standard
    var covers = CoverQuality.standard
    var recordings = RecordingStoragePolicy.standard
    /// The most the caches Cantis can rebuild may hold before the oldest entries go.
    var cacheLimit: Int64 = StoragePreferences.cacheLimits[2]

    /// The cache limits Settings offers.
    static let cacheLimits: [Int64] = [256_000_000, 512_000_000, 1_000_000_000, 2_000_000_000, 5_000_000_000]

    enum Keys {
        static let takes = "storage.takes"
        static let working = "storage.working"
        static let covers = "storage.covers"
        static let recordings = "storage.recordings"
        static let cacheLimit = "storage.cacheLimit"
    }

    init() {}

    init(defaults: UserDefaults) {
        takes = defaults.string(forKey: Keys.takes).flatMap(TakeAudioFormat.init(rawValue:)) ?? .standard
        working = defaults.string(forKey: Keys.working).flatMap(WorkingAudioFormat.init(rawValue:)) ?? .standard
        covers = defaults.string(forKey: Keys.covers).flatMap(CoverQuality.init(rawValue:)) ?? .standard
        recordings = defaults.string(forKey: Keys.recordings).flatMap(RecordingStoragePolicy.init(rawValue:)) ?? .standard
        if let limit = defaults.object(forKey: Keys.cacheLimit) as? Int64, Self.cacheLimits.contains(limit) {
            cacheLimit = limit
        }
    }

    func save(to defaults: UserDefaults) {
        defaults.set(takes.rawValue, forKey: Keys.takes)
        defaults.set(working.rawValue, forKey: Keys.working)
        defaults.set(covers.rawValue, forKey: Keys.covers)
        defaults.set(recordings.rawValue, forKey: Keys.recordings)
        defaults.set(cacheLimit, forKey: Keys.cacheLimit)
    }

    /// The defaults the running app keeps its choices in. The app points this at its own store at launch (a layout
    /// audit's temporary suite, for example); code that writes files reads `current` from it.
    private static let store = OSAllocatedUnfairLock<UserDefaults>(uncheckedState: .standard)

    static func use(_ defaults: UserDefaults) {
        store.withLockUnchecked { $0 = defaults }
    }

    static var defaults: UserDefaults { store.withLockUnchecked { $0 } }

    /// The choices in force now.
    static var current: StoragePreferences { StoragePreferences(defaults: defaults) }
}

// MARK: - Writing audio

enum AudioStorageError: LocalizedError {
    case invalidAudio
    case unverifiable(String)

    var errorDescription: String? {
        switch self {
        case .invalidAudio: "The audio has an invalid sample value or length."
        case .unverifiable(let name): "Cantis couldn’t read back “\(name)” after saving it."
        }
    }
}

/// Writes audio with the system's own encoders (AVFoundation's `AVAudioFile`, which drives AudioToolbox's AAC and
/// Apple Lossless encoders), atomically: a hidden file beside the destination is filled, read back, then moved
/// into place.
enum AudioStorageEncoder {
    /// AAC can overshoot full scale a little when it is decoded. Takes stored lossy keep their peak below this
    /// (-1 dBFS, Apple's mastering advice for AAC), so a decoded take is never clipped.
    static let lossyPeakCeiling: Float = 0.891

    /// Frames handed to the encoder at a time, so a ten-minute take never needs a second full-length buffer.
    static let block = 65_536

    /// Writes interleaved float PCM as a take at `url`, whose extension must be `format.fileExtension`. Loud audio
    /// is scaled down to fit, never clipped. Returns the number of frames written.
    @discardableResult
    static func writeTake(pcm floats: [Float], channels: Int, sampleRate: Int, format: TakeAudioFormat,
                          to url: URL) throws -> Int64 {
        guard !floats.isEmpty, channels > 0, sampleRate > 0, floats.count % channels == 0,
              floats.allSatisfy(\.isFinite) else { throw AudioStorageError.invalidAudio }
        let frames = floats.count / channels
        var peak: Float = 0
        floats.withUnsafeBufferPointer { samples in
            for sample in samples { peak = max(peak, abs(sample)) }
        }
        let ceiling: Float = format.isLossy ? lossyPeakCeiling : 1
        let gain: Float = peak > ceiling ? ceiling / peak : 1

        guard let processing = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Double(sampleRate),
                                             channels: AVAudioChannelCount(channels), interleaved: false),
              let buffer = AVAudioPCMBuffer(pcmFormat: processing, frameCapacity: AVAudioFrameCount(block)),
              let planes = buffer.floatChannelData else { throw AudioStorageError.invalidAudio }

        return try writeAtomically(to: url) { staging in
            let file = try AVAudioFile(forWriting: staging,
                                       settings: format.settings(sampleRate: Double(sampleRate), channels: channels),
                                       commonFormat: .pcmFormatFloat32, interleaved: false)
            var start = 0
            while start < frames {
                let count = min(block, frames - start)
                for channel in 0..<channels {
                    let plane = planes[channel]
                    for frame in 0..<count {
                        plane[frame] = max(-1, min(1, floats[(start + frame) * channels + channel] * gain))
                    }
                }
                buffer.frameLength = AVAudioFrameCount(count)
                try file.write(from: buffer)
                start += count
            }
            file.close()
            return Int64(frames)
        }
    }

    /// Runs `write` against a hidden file beside `url` that keeps `url`'s extension (AVFoundation picks the
    /// container from it), checks the result decodes to the frame count `write` returns, then moves it into place.
    /// Nothing is left behind if any step fails, and an existing file at `url` is only replaced by a good one.
    @discardableResult
    static func writeAtomically(to url: URL, _ write: (URL) throws -> Int64) throws -> Int64 {
        let manager = FileManager.default
        let folder = url.deletingLastPathComponent()
        try manager.createDirectory(at: folder, withIntermediateDirectories: true)
        let stem = url.deletingPathExtension().lastPathComponent
        let staging = folder.appending(path: ".\(stem).partial-\(UUID().uuidString.prefix(8)).\(url.pathExtension)",
                                       directoryHint: .notDirectory)
        defer { try? manager.removeItem(at: staging) }
        let frames = try write(staging)
        guard try decodedLength(of: staging) == frames else { throw AudioStorageError.unverifiable(url.lastPathComponent) }
        if manager.fileExists(atPath: url.path) {
            _ = try manager.replaceItemAt(url, withItemAt: staging)
        } else {
            try manager.moveItem(at: staging, to: url)
        }
        return frames
    }

    /// The file's length in frames once decoded, after reading its last block to prove it decodes to the end.
    static func decodedLength(of url: URL) throws -> Int64 {
        let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        guard file.length > 0,
              let probe = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 4096) else { return 0 }
        file.framePosition = max(0, file.length - 4096)
        try file.read(into: probe)
        guard probe.frameLength > 0 else { return 0 }
        return file.length
    }

    /// The codec a stored file uses, in a few words, for export and details.
    static func codecName(of url: URL) -> String? {
        guard let file = try? AVAudioFile(forReading: url) else { return nil }
        switch file.fileFormat.streamDescription.pointee.mFormatID {
        case kAudioFormatMPEG4AAC, kAudioFormatMPEG4AAC_HE, kAudioFormatMPEG4AAC_HE_V2: return "AAC"
        case kAudioFormatAppleLossless: return "Apple Lossless"
        case kAudioFormatLinearPCM: return "PCM"
        case kAudioFormatFLAC: return "FLAC"
        case kAudioFormatMPEGLayer3: return "MP3"
        default: return nil
        }
    }
}

/// Writes one Mix lane or stem in the chosen working format. Apple Lossless holds integer samples only, so the
/// first block louder than full scale moves what was written so far into a 32-bit float file and carries on there:
/// the asset is lossless either way.
final class WorkingAudioWriter {
    let url: URL
    private let processing: AVAudioFormat
    private var file: AVAudioFile
    private(set) var isFloat: Bool

    /// - Parameter integerBits: 16 for sources that are 16-bit or compressed, 24 otherwise. Ignored when
    ///   `storage` is uncompressed.
    init(url: URL, format processing: AVAudioFormat, storage: WorkingAudioFormat, integerBits: Int = 24) throws {
        self.url = url
        self.processing = processing
        isFloat = storage == .uncompressed
        if isFloat {
            file = try Self.floatFile(at: url, format: processing)
        } else {
            let settings: [String: Any] = [
                AVFormatIDKey: kAudioFormatAppleLossless,
                AVSampleRateKey: processing.sampleRate,
                AVNumberOfChannelsKey: processing.channelCount,
                AVEncoderBitDepthHintKey: integerBits <= 16 ? 16 : 24,
            ]
            file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        }
    }

    func write(from buffer: AVAudioPCMBuffer) throws {
        if !isFloat, Self.peak(of: buffer) > 1 { try moveToFloat() }
        try file.write(from: buffer)
    }

    /// Finishes the file. Apple Lossless writes its packet table here.
    func close() { file.close() }

    static func floatFile(at url: URL, format: AVAudioFormat) throws -> AVAudioFile {
        var settings = format.settings
        settings[AVLinearPCMIsNonInterleaved] = false
        return try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
    }

    private func moveToFloat() throws {
        file.close()
        let manager = FileManager.default
        let lossless = url.deletingLastPathComponent()
            .appending(path: ".\(url.deletingPathExtension().lastPathComponent).lossless-\(UUID().uuidString.prefix(8)).caf")
        try manager.moveItem(at: url, to: lossless)
        defer { try? manager.removeItem(at: lossless) }
        let replacement = try Self.floatFile(at: url, format: processing)
        let written = try AVAudioFile(forReading: lossless, commonFormat: .pcmFormatFloat32, interleaved: false)
        guard let block = AVAudioPCMBuffer(pcmFormat: written.processingFormat, frameCapacity: 65_536) else {
            throw AudioStorageError.invalidAudio
        }
        while written.framePosition < written.length {
            try written.read(into: block)
            guard block.frameLength > 0 else { break }
            try replacement.write(from: block)
        }
        file = replacement
        isFloat = true
    }

    private static func peak(of buffer: AVAudioPCMBuffer) -> Float {
        guard let planes = buffer.floatChannelData else { return 0 }
        var peak: Float = 0
        for channel in 0..<Int(buffer.format.channelCount) {
            let plane = planes[channel]
            for frame in 0..<Int(buffer.frameLength) { peak = max(peak, abs(plane[frame])) }
        }
        return peak
    }
}

/// Keeps a recording's copy in the chosen form.
enum RecordingStorage {
    /// When `policy` asks for it and `copy` is uncompressed integer PCM that Apple Lossless can hold, replaces it
    /// with an Apple Lossless `.m4a` of the same samples beside it and returns the new file; otherwise returns `copy`
    /// untouched. The PCM file goes only once the lossless one has been read back to the same length.
    static func store(_ copy: URL, policy: RecordingStoragePolicy) throws -> URL {
        guard policy == .storeLossless, let source = try? AVAudioFile(forReading: copy) else { return copy }
        let description = source.fileFormat.streamDescription.pointee
        let isFloat = description.mFormatFlags & kAudioFormatFlagIsFloat != 0
        let bits = Int(description.mBitsPerChannel)
        guard description.mFormatID == kAudioFormatLinearPCM, !isFloat, [16, 20, 24, 32].contains(bits),
              (1...8).contains(source.fileFormat.channelCount), source.length > 0 else { return copy }
        // Integer processing keeps every bit: 16-bit samples as Int16, deeper ones as Int32.
        let common: AVAudioCommonFormat = bits == 16 ? .pcmFormatInt16 : .pcmFormatInt32
        let reader = try AVAudioFile(forReading: copy, commonFormat: common, interleaved: false)
        let destination = copy.deletingPathExtension().appendingPathExtension("m4a")
        guard destination != copy, !FileManager.default.fileExists(atPath: destination.path) else { return copy }
        var settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatAppleLossless,
            AVSampleRateKey: reader.fileFormat.sampleRate,
            AVNumberOfChannelsKey: reader.fileFormat.channelCount,
            AVEncoderBitDepthHintKey: bits,
        ]
        if let layout = reader.fileFormat.channelLayout, reader.fileFormat.channelCount > 2 {
            settings[AVChannelLayoutKey] = Data(bytes: layout.layout, count: MemoryLayout<AudioChannelLayout>.size)
        }
        try AudioStorageEncoder.writeAtomically(to: destination) { staging in
            let writer = try AVAudioFile(forWriting: staging, settings: settings, commonFormat: common, interleaved: false)
            guard let block = AVAudioPCMBuffer(pcmFormat: reader.processingFormat, frameCapacity: 65_536) else {
                throw AudioStorageError.invalidAudio
            }
            while reader.framePosition < reader.length {
                try Task.checkCancellation()
                try reader.read(into: block)
                guard block.frameLength > 0 else { break }
                try writer.write(from: block)
            }
            writer.close()
            return reader.length
        }
        try FileManager.default.removeItem(at: copy)
        return destination
    }
}
