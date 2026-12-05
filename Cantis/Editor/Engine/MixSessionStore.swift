import Accelerate
import AudioToolbox
import AVFAudio
import Darwin
import Foundation

struct MixSessionStore: Sendable {
    static let sampleRate = 48_000.0
    static let blockSize: AVAudioFrameCount = 16_384
    private let root: URL
    private let lease: MixStoreLease?

    init(root: URL? = nil) {
        let path = root ?? FileUtilities.appSupportDirectory.appendingPathComponent("Mixes", isDirectory: true)
        self.root = path
        lease = MixStoreLease(root: path)
    }

    private var manifest: URL { root.appending(path: "Current.json") }

    func load() throws -> MixSession? {
        try currentID().map { try load($0) }
    }

    private func currentID() throws -> UUID? {
        guard FileManager.default.fileExists(atPath: manifest.path) else { return nil }
        return try JSONDecoder().decode(UUID.self, from: Data(contentsOf: manifest))
    }

    func load(_ id: UUID) throws -> MixSession {
        let url = assetDirectory(id).appending(path: "Session.json")
        return try JSONDecoder().decode(MixSession.self, from: Data(contentsOf: url))
    }

    func sessions() throws -> [MixSession] {
        let manager = FileManager.default
        guard manager.fileExists(atPath: root.path) else { return [] }
        let directories = try manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        var projects: [(date: Date, session: MixSession)] = []
        for directory in directories {
            guard let id = UUID(uuidString: directory.lastPathComponent) else { continue }
            let url = directory.appending(path: "Session.json")
            guard manager.fileExists(atPath: url.path) else { continue }
            let date = try url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate ?? .distantPast
            projects.append((date, try load(id)))
        }
        return projects.sorted { $0.date > $1.date }.map(\.session)
    }

    func save(_ session: MixSession) throws {
        let directory = assetDirectory(session.id)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let document = directory.appending(path: "Session.json")
        let encoded = try JSONEncoder().encode(session)
        let activeID = try JSONEncoder().encode(session.id)
        if (try? Data(contentsOf: manifest)) == activeID {
            try encoded.write(to: document, options: .atomic)
            return
        }

        let previous = FileManager.default.fileExists(atPath: document.path) ? try Data(contentsOf: document) : nil
        try encoded.write(to: document, options: .atomic)
        do {
            try activeID.write(to: manifest, options: .atomic)
        } catch {
            if let previous { try previous.write(to: document, options: .atomic) }
            else { try FileManager.default.removeItem(at: document) }
            throw error
        }
    }

    #if os(macOS)
    func trash(_ current: MixSession, opening replacement: MixSession?) throws {
        if let replacement {
            try save(replacement)
        } else {
            try FileManager.default.removeItem(at: manifest)
        }
        do {
            try FileManager.default.trashItem(at: assetDirectory(current.id), resultingItemURL: nil)
        } catch {
            try save(current)
            throw error
        }
    }
    #endif

    #if os(iOS)
    func remove(_ id: UUID, opening replacement: MixSession?) throws {
        try Task.checkCancellation()
        let manager = FileManager.default
        let active = try currentID() == id
        if active {
            if let replacement { try save(replacement) }
            else { try manager.removeItem(at: manifest) }
        }

        let retired = root.appending(path: ".removed-\(id.uuidString)", directoryHint: .isDirectory)
        do {
            try manager.moveItem(at: assetDirectory(id), to: retired)
        } catch {
            if active { try JSONEncoder().encode(id).write(to: manifest, options: .atomic) }
            throw error
        }
        // A later editor launch retries cleanup if removal is interrupted.
        try? manager.removeItem(at: retired)
    }
    #endif

    private func assetDirectory(_ sessionID: UUID) -> URL {
        root.appendingPathComponent(sessionID.uuidString, isDirectory: true)
    }

    func sourceURL(for track: MixTrack, in sessionID: UUID) -> URL {
        assetDirectory(sessionID).appending(path: track.assetID.uuidString + ".caf")
    }

    /// The sandbox grant is needed only during this streaming copy. The external original stays untouched.
    func importAudio(_ url: URL, into sessionID: UUID, name: String? = nil) throws -> [MixTrack] {
        try Task.checkCancellation()
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }

        var opened: ExtAudioFileRef?
        guard ExtAudioFileOpenURL(url as CFURL, &opened) == noErr, let reader = opened else {
            throw MixAudioError.unsupportedAudio
        }
        defer { ExtAudioFileDispose(reader) }
        var original = AudioStreamBasicDescription()
        var formatSize = UInt32(MemoryLayout.size(ofValue: original))
        try Self.check(ExtAudioFileGetProperty(reader, kExtAudioFileProperty_FileDataFormat, &formatSize, &original), "Reading audio format")
        guard original.mSampleRate.isFinite, original.mSampleRate > 0, (1...65_535).contains(original.mChannelsPerFrame),
              let layout = AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | original.mChannelsPerFrame)
        else { throw MixAudioError.unsupportedAudio }
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: Self.sampleRate, interleaved: false, channelLayout: layout)
        guard format.channelCount == original.mChannelsPerFrame
        else { throw MixAudioError.unsupportedAudio }
        var sourceLength: Int64 = 0
        var lengthSize = UInt32(MemoryLayout.size(ofValue: sourceLength))
        try Self.check(ExtAudioFileGetProperty(reader, kExtAudioFileProperty_FileLengthFrames, &lengthSize, &sourceLength), "Reading audio length")
        guard sourceLength > 0 else { throw MixAudioError.emptySource }
        var targetFormat = format.streamDescription.pointee
        try Self.check(ExtAudioFileSetProperty(reader, kExtAudioFileProperty_ClientDataFormat, formatSize, &targetFormat), "Converting audio")
        let importBlock = min(Self.blockSize, AVAudioFrameCount(1_048_576 / format.channelCount))
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: importBlock),
              let samples = buffer.floatChannelData else { throw MixAudioError.bufferAllocation }

        let manager = FileManager.default
        let directory = assetDirectory(sessionID)
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        let channelCount = Int(format.channelCount)
        let groups = channelCount <= 2 ? [Array(0..<channelCount)] : (0..<channelCount).map { [$0] }
        let ids = groups.map { _ in UUID() }
        let destinations = ids.map { directory.appending(path: $0.uuidString + ".caf") }
        var complete = false
        defer {
            if !complete {
                for destination in destinations { try? manager.removeItem(at: destination) }
            }
        }
        // A discrete multichannel file becomes one mono asset per lane. Reading, seeking
        // and mixing a 32-channel recording then scales linearly with its channel count.
        let mono: AVAudioPCMBuffer?
        if channelCount > 2 {
            guard let monoFormat = AVAudioFormat(standardFormatWithSampleRate: Self.sampleRate, channels: 1),
                  let buffer = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: importBlock)
            else { throw MixAudioError.bufferAllocation }
            mono = buffer
        } else {
            mono = nil
        }
        // Lanes and stems are edited and rendered again, so they are kept lossless (or uncompressed, if the
        // musician chose that in Storage). Sources no finer than 16-bit, compressed ones included, need no more.
        let storage = StoragePreferences.current.working
        let bits = Self.integerBits(for: original)
        let assets = try destinations.map {
            try WorkingAudioWriter(url: $0, format: mono?.format ?? format, storage: storage, integerBits: bits)
        }
        let estimatedLength = (Double(sourceLength) * Self.sampleRate / original.mSampleRate).rounded()
        guard estimatedLength.isFinite, estimatedLength < Double(Int64.max / 4) else { throw MixAudioError.unsupportedAudio }
        let expectedFrames = max(1, Int64(estimatedLength))
        let binCount = min(192, Int(expectedFrames))
        var peaks = Array(repeating: Array(repeating: Float.zero, count: binCount), count: channelCount)
        var frames: Int64 = 0
        while true {
            try Task.checkCancellation()
            var count = importBlock
            buffer.frameLength = count
            try Self.check(ExtAudioFileRead(reader, &count, buffer.mutableAudioBufferList), "Decoding audio")
            guard count > 0 else { break }
            buffer.frameLength = count
            if let mono, let lane = mono.floatChannelData?[0] {
                mono.frameLength = count
                for channel in 0..<channelCount {
                    lane.update(from: samples[channel], count: Int(count))
                    try assets[channel].write(from: mono)
                }
            } else {
                try assets[0].write(from: buffer)
            }
            var start = frames
            let end = frames + Int64(count)
            while start < end {
                let bin = min(Int(Double(start) * Double(binCount) / Double(expectedFrames)), binCount - 1)
                let stop = bin == binCount - 1 ? end : min(end, Int64(ceil(Double(bin + 1) * Double(expectedFrames) / Double(binCount))))
                for channel in 0..<channelCount {
                    var peak = Float.zero
                    vDSP_maxmgv(samples[channel] + Int(start - frames), 1, &peak, vDSP_Length(stop - start))
                    peaks[channel][bin] = max(peaks[channel][bin], peak)
                }
                start = stop
            }
            frames = end
        }
        guard frames > 0 else { throw MixAudioError.emptySource }
        for asset in assets { asset.close() }
        let duration = Double(frames) / Self.sampleRate
        let title = name ?? url.deletingPathExtension().lastPathComponent
        complete = true
        return groups.enumerated().map { index, channels in
            var track = MixTrack(name: title, assetID: ids[index], sourceDuration: duration,
                                 channels: Array(channels.indices), channelPeaks: channels.map { peaks[$0] }, trimEnd: duration)
            if channelCount > 2 {
                let channel = channels[0]
                track.name = "\(title) · Ch \(channel + 1)"
                track.pan = channel == 0 ? -1 : channel == 1 ? 1 : 0
            }
            return track
        }
    }

    /// Split lanes retain their timeline position, trim, gain and audibly identical stereo balance.
    func splitChannels(_ track: MixTrack) throws -> [MixTrack] {
        guard track.channels.count == 2, track.channelPeaks.count == 2 else { throw MixAudioError.invalidTrack }
        return [0, 1].map { side in
            var lane = track
            lane.id = UUID()
            lane.name += side == 0 ? " · Left" : " · Right"
            lane.channels = [track.channels[side]]
            lane.channelPeaks = [track.channelPeaks[side]]
            if side == 0 { lane.isPolarityInverted = nil }
            lane.pan = side == 0 ? -1 : 1
            let balance = side == 0 ? 1 - max(0, track.pan) : 1 + min(0, track.pan)
            if balance > 0 {
                lane.gainDB += 20 * log10(balance)
            } else {
                lane.isMuted = true
            }
            return lane
        }
    }

    /// Release files created during an import that was cancelled before the session adopted them.
    func discardImportedAudio(_ tracks: [MixTrack], in sessionID: UUID) {
        let document = assetDirectory(sessionID).appending(path: "Session.json")
        var retained: Set<UUID> = []
        if FileManager.default.fileExists(atPath: document.path) {
            guard let session = try? load(sessionID) else { return }
            retained = Set(session.tracks.map(\.assetID))
        }
        for track in tracks where !retained.contains(track.assetID) {
            try? FileManager.default.removeItem(at: sourceURL(for: track, in: sessionID))
        }
    }

    /// A 32-bit float CAF for intermediate audio: renders, clips handed to separation and tempo matching.
    static func floatFile(at url: URL, format: AVAudioFormat) throws -> AVAudioFile {
        try WorkingAudioWriter.floatFile(at: url, format: format)
    }

    /// The integer depth that holds every sample of a source losslessly: 16 for 16-bit or narrower PCM and Apple
    /// Lossless already at the Mix's rate, and for lossy codecs, whose decoded detail lies far below 16-bit's
    /// floor; 24 otherwise, resampled sources included.
    static func integerBits(for source: AudioStreamBasicDescription) -> Int {
        let native = source.mSampleRate == sampleRate
        switch source.mFormatID {
        case kAudioFormatLinearPCM:
            let isFloat = source.mFormatFlags & kAudioFormatFlagIsFloat != 0
            return native && !isFloat && source.mBitsPerChannel <= 16 ? 16 : 24
        case kAudioFormatAppleLossless:
            return native && source.mFormatFlags == kAppleLosslessFormatFlag_16BitSourceData ? 16 : 24
        case kAudioFormatMPEG4AAC, kAudioFormatMPEG4AAC_HE, kAudioFormatMPEG4AAC_HE_V2, kAudioFormatMPEGLayer3,
             kAudioFormatMPEGLayer2, kAudioFormatOpus:
            return 16
        default:
            return 24
        }
    }

    private static func check(_ status: OSStatus, _ operation: String) throws {
        if status != noErr { throw MixAudioError.audioOperation(operation, status) }
    }
}

/// Reclaim retired assets only when the first editor opens. Other windows or processes
/// can keep playing, importing or undoing edits for the entire lifetime of their store.
private final class MixStoreLease: Sendable {
    let descriptor: CInt

    init?(root: URL) {
        let manager = FileManager.default
        do { try manager.createDirectory(at: root, withIntermediateDirectories: true) }
        catch { return nil }
        descriptor = open(root.appending(path: ".active").path, O_RDWR | O_CREAT | O_CLOEXEC, S_IRUSR | S_IWUSR)
        guard descriptor >= 0 else { return nil }
        if flock(descriptor, LOCK_EX | LOCK_NB) == 0 {
            Self.reclaimOrphans(at: root)
        }
        guard flock(descriptor, LOCK_SH) == 0 else { return nil }
    }

    deinit { if descriptor >= 0 { close(descriptor) } }

    private static func reclaimOrphans(at root: URL) {
        let manager = FileManager.default
        guard let directories = try? manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else { return }
        #if os(iOS)
        let removedPrefix = ".removed-"
        for directory in directories where directory.lastPathComponent.hasPrefix(removedPrefix) {
            if UUID(uuidString: String(directory.lastPathComponent.dropFirst(removedPrefix.count))) != nil {
                try? manager.removeItem(at: directory)
            }
        }
        #endif
        for directory in directories where UUID(uuidString: directory.lastPathComponent) != nil {
            let manifest = directory.appending(path: "Session.json")
            var retained: Set<UUID> = []
            if manager.fileExists(atPath: manifest.path) {
                guard let data = try? Data(contentsOf: manifest),
                      let session = try? JSONDecoder().decode(MixSession.self, from: data),
                      session.id.uuidString == directory.lastPathComponent else { continue }
                retained = Set(session.tracks.map(\.assetID))
            }
            guard let assets = try? manager.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil) else { continue }
            for asset in assets where asset.pathExtension == "caf" {
                if let id = UUID(uuidString: asset.deletingPathExtension().lastPathComponent), !retained.contains(id) {
                    try? manager.removeItem(at: asset)
                }
            }
        }
    }
}
