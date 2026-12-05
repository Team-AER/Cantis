import AVFoundation
import CryptoKit
import Foundation

/// Audio the musician brought into Cantis: imported in Library or chosen as a clip in Compose.
struct LibraryRecording: Codable, Identifiable, Hashable, Sendable {
    let id: UUID
    let originalName: String
    let createdAt: Date
    let duration: TimeInterval
    /// The name of the file kept in the library when it differs from the original: an uncompressed recording kept
    /// as Apple Lossless is `<name>.m4a`. Nil when the original file is kept as it came.
    var storedName: String?
    /// The original file's size in bytes, for spotting a second import of the same file once its copy has been
    /// compressed. Nil when the stored file is the original.
    var sourceSize: Int?

    var title: String {
        let stem = (originalName as NSString).deletingPathExtension
        return stem.isEmpty ? originalName : stem
    }
}

/// Keeps a Cantis copy of each recording in its own folder: the audio under its original
/// name, a small JSON record, its SHA-256 and a cached sleeve waveform.
actor RecordingLibraryStore {
    /// A problem found while listing. A recording whose record can't be read names its folder, so
    /// the musician can still delete it.
    struct Issue: Identifiable, Hashable, Sendable {
        let message: String
        var recordingID: UUID?
        var id: String { (recordingID?.uuidString ?? "") + message }
    }

    struct Contents: Sendable {
        var recordings: [LibraryRecording] = []
        var issues: [Issue] = []
        /// Recordings whose saved audio file is missing or empty.
        var missingAudio: Set<UUID> = []
    }

    /// The outcome of an import. `reused` is true when the library already held a byte-identical file.
    struct ImportResult: Sendable {
        let recording: LibraryRecording
        let reused: Bool
    }

    nonisolated let root: URL
    /// How new recordings are kept. Nil follows the musician's Storage choice at each import.
    private let policy: RecordingStoragePolicy?
    private let files = FileManager.default
    private static let digestFile = "audio.sha256"
    private static let deletingPrefix = ".deleting-"
    nonisolated static let waveformBins = 36

    init(root: URL = FileUtilities.appSupportDirectory.appending(path: "Recordings", directoryHint: .isDirectory),
         policy: RecordingStoragePolicy? = nil) {
        self.root = root
        self.policy = policy
    }

    func contents() -> Contents {
        var result = Contents()
        let folders: [URL]
        do {
            folders = try files.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        } catch CocoaError.fileReadNoSuchFile {
            return result
        } catch CocoaError.fileNoSuchFile {
            return result
        } catch {
            result.issues.append(Issue(message: "Couldn’t load recordings. \(error.localizedDescription)"))
            return result
        }
        for folder in folders {
            let name = folder.lastPathComponent
            if name.hasPrefix(Self.deletingPrefix), UUID(uuidString: String(name.dropFirst(Self.deletingPrefix.count))) != nil {
                do { try files.removeItem(at: folder) }
                catch { result.issues.append(Issue(message: "Couldn’t finish removing a recording. \(error.localizedDescription)")) }
                continue
            }
            guard let id = UUID(uuidString: name) else { continue }
            do {
                let data = try Data(contentsOf: folder.appending(path: "recording.json"))
                let recording = try JSONDecoder().decode(LibraryRecording.self, from: data)
                guard recording.id == id, Self.validFilename(recording.originalName),
                      recording.storedName.map(Self.validFilename) ?? true,
                      recording.duration.isFinite, recording.duration > 0 else { throw RecordingError.invalidRecord }
                result.recordings.append(recording)
                if !Self.hasFile(at: audioURL(recording)) { result.missingAudio.insert(id) }
            } catch {
                result.issues.append(Issue(message: "Couldn’t open recording \(id.uuidString.prefix(8)). \(error.localizedDescription)",
                                           recordingID: id))
            }
        }
        result.recordings.sort { $0.createdAt > $1.createdAt }
        return result
    }

    /// Copies the file into the library unless a recording with the same bytes is already there,
    /// in which case the existing recording is returned and nothing is added.
    func importRecording(from source: URL) throws -> ImportResult {
        try Task.checkCancellation()
        let originalName = source.lastPathComponent
        guard Self.validFilename(originalName) else { throw RecordingError.invalidAudio }
        try files.createDirectory(at: root, withIntermediateDirectories: true)

        let id = UUID()
        let destination = directory(id)
        let staging = try files.url(for: .itemReplacementDirectory, in: .userDomainMask,
                                    appropriateFor: destination, create: true)
        defer { try? files.removeItem(at: staging) }
        let audioFolder = staging.appending(path: "Audio", directoryHint: .isDirectory)
        try files.createDirectory(at: audioFolder, withIntermediateDirectories: false)
        let copy = audioFolder.appending(component: originalName, directoryHint: .notDirectory)
        try copyAudio(from: source, to: copy)

        var digest: String?
        if let existing = try duplicate(of: copy, digest: &digest) {
            return ImportResult(recording: existing, reused: true)
        }
        if digest == nil { digest = try? Self.sha256(of: copy) }
        let sourceSize = try copy.resourceValues(forKeys: [.fileSizeKey]).fileSize
        let duration = try Self.audioDuration(copy)
        // Uncompressed PCM is kept as Apple Lossless when the musician asks for it: the same samples in less space.
        // A file that can't be converted exactly is kept as it came; only cancelling stops the import.
        let stored = try RecordingStorage.store(copy, policy: policy ?? StoragePreferences.current.recordings)
        var recording = LibraryRecording(id: id, originalName: originalName, createdAt: .now, duration: duration)
        if stored != copy {
            recording.storedName = stored.lastPathComponent
            recording.sourceSize = sourceSize
        }
        try JSONEncoder().encode(recording).write(to: staging.appending(path: "recording.json"), options: .atomic)
        if let digest { try? Data(digest.utf8).write(to: staging.appending(path: Self.digestFile), options: .atomic) }
        try Task.checkCancellation()
        try files.moveItem(at: staging, to: destination)
        return ImportResult(recording: recording, reused: false)
    }

    func deleteRecording(_ id: UUID) throws {
        let folder = directory(id)
        let values: URLResourceValues
        do {
            values = try folder.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        } catch CocoaError.fileReadNoSuchFile {
            return
        } catch CocoaError.fileNoSuchFile {
            return
        }
        guard values.isDirectory == true, values.isSymbolicLink != true else { throw RecordingError.invalidRecord }
        // One rename removes the recording from the library. A later listing retries cleanup.
        let discarded = root.appending(path: Self.deletingPrefix + id.uuidString, directoryHint: .isDirectory)
        try files.moveItem(at: folder, to: discarded)
        try? files.removeItem(at: discarded)
    }

    nonisolated func audioURL(_ recording: LibraryRecording) -> URL {
        directory(recording.id).appending(path: "Audio", directoryHint: .isDirectory)
            .appending(component: recording.storedName ?? recording.originalName, directoryHint: .notDirectory)
    }

    /// True for files this library already owns, which need no second copy.
    nonisolated func holds(_ url: URL) -> Bool { Self.file(url, isInside: root) }

    /// Compares standardized paths, so `/a/./b` and `/a/b` are the same file.
    nonisolated static func file(_ url: URL, isInside folder: URL) -> Bool {
        url.standardizedFileURL.path.hasPrefix(folder.standardizedFileURL.path + "/")
    }

    /// The sleeve's peak envelope, read once in chunks and cached beside the recording.
    /// Empty when the audio can't be decoded; throws only when cancelled.
    nonisolated static func waveform(of audio: URL, cache: URL) throws -> [Float] {
        if let data = try? Data(contentsOf: cache), data.count == waveformBins {
            return data.map { Float($0) / 255 }
        }
        guard let file = try? AVAudioFile(forReading: audio), file.length > 0,
              let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 65_536) else { return [] }
        var peaks = [Float](repeating: 0, count: waveformBins)
        let length = file.length
        while file.framePosition < length {
            try Task.checkCancellation()
            let start = file.framePosition
            guard (try? file.read(into: buffer)) != nil, buffer.frameLength > 0,
                  let channels = buffer.floatChannelData else { break }
            for channel in 0..<Int(buffer.format.channelCount) {
                let samples = channels[channel]
                for frame in 0..<Int(buffer.frameLength) {
                    let bin = min(waveformBins - 1, Int((start + Int64(frame)) * Int64(waveformBins) / length))
                    peaks[bin] = max(peaks[bin], abs(samples[frame]))
                }
            }
        }
        if let loudest = peaks.max(), loudest > 0 { peaks = peaks.map { $0 / loudest } }
        try? Data(peaks.map { UInt8((min(1, max(0, $0)) * 255).rounded()) }).write(to: cache, options: .atomic)
        return peaks
    }

    nonisolated func waveformCacheURL(_ recording: LibraryRecording) -> URL {
        directory(recording.id).appending(path: "waveform.peaks", directoryHint: .notDirectory)
    }

    static func hasFile(at url: URL) -> Bool {
        let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        return values?.isRegularFile == true && (values?.fileSize ?? 0) > 0
    }

    // MARK: - Private

    /// Everything for one recording lives in this folder.
    nonisolated func folder(_ id: UUID) -> URL { directory(id) }

    private nonisolated func directory(_ id: UUID) -> URL {
        root.appending(path: id.uuidString, directoryHint: .isDirectory)
    }

    /// Only recordings whose original had exactly the same byte count are hashed, and the new file is hashed at
    /// most once. Digests of the original bytes are saved beside the audio; `digest` returns the new file's hash
    /// when computed.
    private func duplicate(of file: URL, digest: inout String?) throws -> LibraryRecording? {
        guard let size = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize else { return nil }
        for recording in contents().recordings {
            try Task.checkCancellation()
            let audio = audioURL(recording)
            guard let existingSize = recording.sourceSize ?? (try? audio.resourceValues(forKeys: [.fileSizeKey]).fileSize),
                  existingSize == size else { continue }
            let cache = directory(recording.id).appending(path: Self.digestFile, directoryHint: .notDirectory)
            let existing: String
            if let data = try? Data(contentsOf: cache), let saved = String(data: data, encoding: .utf8), saved.count == 64 {
                existing = saved
            } else {
                guard let computed = try? Self.sha256(of: audio) else { continue }
                try? Data(computed.utf8).write(to: cache, options: .atomic)
                existing = computed
            }
            if digest == nil { digest = try Self.sha256(of: file) }
            if existing == digest { return recording }
        }
        return nil
    }

    private static func sha256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while true {
            try Task.checkCancellation()
            guard try autoreleasepool(invoking: {
                guard let data = try handle.read(upToCount: 1024 * 1024), !data.isEmpty else { return false }
                hash.update(data: data)
                return true
            }) else { break }
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private func copyAudio(from source: URL, to destination: URL) throws {
        let hasAccess = source.startAccessingSecurityScopedResource()
        defer { if hasAccess { source.stopAccessingSecurityScopedResource() } }

        let coordinator = NSFileCoordinator(filePresenter: nil)
        var coordinationError: NSError?
        var copyError: Error?
        coordinator.coordinate(readingItemAt: source, options: .withoutChanges, error: &coordinationError) { url in
            do {
                let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
                guard values.isRegularFile == true, values.isSymbolicLink != true else { throw RecordingError.invalidAudio }
                try files.copyItem(at: url, to: destination)
            } catch { copyError = error }
        }
        if let coordinationError { throw coordinationError }
        if let copyError { throw copyError }
    }

    private static func audioDuration(_ url: URL) throws -> TimeInterval {
        guard let file = try? AVAudioFile(forReading: url), file.length > 0,
              file.processingFormat.channelCount > 0, file.processingFormat.sampleRate > 0 else {
            throw RecordingError.invalidAudio
        }
        let channelCount = Int64(file.processingFormat.channelCount)
        let probeLength = AVAudioFrameCount(min(file.length, max(1, min(1024, 65_536 / channelCount))))
        guard let probe = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: probeLength) else {
            throw RecordingError.invalidAudio
        }
        try file.read(into: probe, frameCount: probeLength)
        let duration = Double(file.length) / file.processingFormat.sampleRate
        guard probe.frameLength > 0, duration.isFinite, duration > 0 else { throw RecordingError.invalidAudio }
        return duration
    }

    private static func validFilename(_ name: String) -> Bool {
        !name.isEmpty && name != "." && name != ".." && !name.contains("/") && !name.contains("\0")
    }

    private enum RecordingError: LocalizedError {
        case invalidAudio, invalidRecord

        var errorDescription: String? {
            switch self {
            case .invalidAudio: "Cantis couldn’t read audio from this file."
            case .invalidRecord: "This recording’s metadata is invalid."
            }
        }
    }
}
