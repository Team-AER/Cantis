import AVFAudio
import CryptoKit
import Foundation

struct MobilePersonalRecording: Codable, Identifiable, Sendable {
    let id: UUID
    let originalName: String
    let createdAt: Date
    let duration: TimeInterval
    /// The kept file's name when it differs from the original: an uncompressed recording kept as Apple Lossless is
    /// `<name>.m4a`.
    var storedName: String?
    /// The original file's size in bytes, for spotting a second import of the same file once its copy has been
    /// compressed.
    var sourceSize: Int?

    var title: String {
        let stem = (originalName as NSString).deletingPathExtension
        return stem.isEmpty ? originalName : stem
    }
}

actor MobileLibraryStore {
    struct Contents: Sendable {
        var favorites: Set<UUID> = []
        var recordings: [MobilePersonalRecording] = []
        var issues: [String] = []
        /// Recordings whose saved audio file is missing or empty.
        var missingAudio: Set<UUID> = []
    }

    private let files = FileManager.default
    private let root: URL
    private var favoritesDirectory: URL { root.appending(path: "Favorites", directoryHint: .isDirectory) }
    private nonisolated var recordingsDirectory: URL {
        root.appending(path: "Recordings", directoryHint: .isDirectory)
    }

    init(root: URL = .applicationSupportDirectory.appending(path: "Library", directoryHint: .isDirectory)) {
        self.root = root
    }

    func contents() -> Contents {
        var result = Contents()
        do {
            for marker in try children(of: favoritesDirectory) {
                if let id = UUID(uuidString: marker.lastPathComponent) { result.favorites.insert(id) }
            }
        } catch { result.issues.append("Couldn’t load favorites. \(error.localizedDescription)") }

        do {
            for folder in try children(of: recordingsDirectory, options: []) {
                let name = folder.lastPathComponent
                if name.hasPrefix(".deleting-"), UUID(uuidString: String(name.dropFirst(".deleting-".count))) != nil {
                    do { try files.removeItem(at: folder) }
                    catch { result.issues.append("Couldn’t finish removing a recording. \(error.localizedDescription)") }
                    continue
                }
                guard let id = UUID(uuidString: folder.lastPathComponent) else { continue }
                do {
                    let data = try Data(contentsOf: folder.appending(path: "recording.json"))
                    let recording = try JSONDecoder().decode(MobilePersonalRecording.self, from: data)
                    guard recording.id == id, Self.validFilename(recording.originalName),
                          recording.storedName.map(Self.validFilename) ?? true,
                          recording.duration.isFinite, recording.duration > 0 else { throw RecordingError.invalidRecord }
                    result.recordings.append(recording)
                    if !Self.hasFile(at: recordingURL(recording)) { result.missingAudio.insert(id) }
                } catch {
                    result.issues.append("Couldn’t open recording \(id.uuidString.prefix(8)). \(error.localizedDescription)")
                }
            }
        } catch { result.issues.append("Couldn’t load recordings. \(error.localizedDescription)") }
        result.recordings.sort { $0.createdAt > $1.createdAt }
        return result
    }

    func setFavorite(_ id: UUID, isFavorite: Bool) throws {
        let marker = favoritesDirectory.appending(path: id.uuidString, directoryHint: .notDirectory)
        if isFavorite {
            try files.createDirectory(at: favoritesDirectory, withIntermediateDirectories: true)
            try Data().write(to: marker, options: .atomic)
        } else {
            do { try files.removeItem(at: marker) }
            catch CocoaError.fileNoSuchFile { }
        }
    }

    /// The outcome of an import. `reused` is true when the library already held a byte-identical file.
    struct ImportResult: Sendable {
        let recording: MobilePersonalRecording
        let reused: Bool
    }

    func importRecording(from source: URL, named name: String? = nil) throws -> MobilePersonalRecording {
        try importRecordingReusingDuplicates(from: source, named: name).recording
    }

    /// Copies the file into the library unless a recording with the same bytes is already there,
    /// in which case the existing recording is returned and nothing is added. `name`, when given, names the new
    /// recording in place of the file's own name, as a take's title does for its `track` file.
    func importRecordingReusingDuplicates(from source: URL, named name: String? = nil) throws -> ImportResult {
        try Task.checkCancellation()
        let originalName = Self.filename(named: name, for: source)
        guard Self.validFilename(originalName) else { throw RecordingError.invalidAudio }
        try files.createDirectory(at: recordingsDirectory, withIntermediateDirectories: true)

        let id = UUID()
        let destination = recordingDirectory(id)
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
        let stored = try RecordingStorage.store(copy, policy: StoragePreferences.current.recordings)
        var recording = MobilePersonalRecording(id: id, originalName: originalName,
                                                createdAt: .now, duration: duration)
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

    /// The recording `id` as its record on disk describes it, or nil when it isn't in the library. A small read,
    /// so callers that can't wait for the actor may use it.
    nonisolated func recording(_ id: UUID) -> MobilePersonalRecording? {
        let record = recordingDirectory(id).appending(path: "recording.json")
        guard let data = try? Data(contentsOf: record),
              let recording = try? JSONDecoder().decode(MobilePersonalRecording.self, from: data),
              recording.id == id else { return nil }
        return recording
    }

    /// Gives the recording `id` a new name, as the library lists it. Its audio file keeps its own name on disk.
    func renameRecording(_ id: UUID, to name: String) throws -> MobilePersonalRecording {
        let record = recordingDirectory(id).appending(path: "recording.json")
        var recording = try JSONDecoder().decode(MobilePersonalRecording.self, from: Data(contentsOf: record))
        guard recording.id == id else { throw RecordingError.invalidRecord }
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != recording.title else { return recording }
        let renamed = Self.filename(named: trimmed, for: URL(filePath: recording.originalName))
        guard Self.validFilename(renamed) else { throw RecordingError.invalidRecord }
        // The file is found by its stored name, so a recording kept under its original name keeps that one.
        recording.storedName = recording.storedName ?? recording.originalName
        recording = MobilePersonalRecording(id: recording.id, originalName: renamed, createdAt: recording.createdAt,
                                            duration: recording.duration, storedName: recording.storedName,
                                            sourceSize: recording.sourceSize)
        try JSONEncoder().encode(recording).write(to: record, options: .atomic)
        return recording
    }

    /// Where a recording's sleeve waveform is cached. Deleting the recording removes it too.
    nonisolated func waveformCacheURL(_ recording: MobilePersonalRecording) -> URL {
        recordingDirectory(recording.id).appending(path: "waveform.peaks", directoryHint: .notDirectory)
    }

    private static let digestFile = "audio.sha256"

    /// Only recordings with exactly the same byte count are hashed, and the new file is hashed at
    /// most once. Digests are saved beside the audio; recordings imported before this were hashed
    /// on first comparison. `digest` returns the new file's hash when it had to be computed.
    private func duplicate(of file: URL, digest: inout String?) throws -> MobilePersonalRecording? {
        guard let size = try file.resourceValues(forKeys: [.fileSizeKey]).fileSize else { return nil }
        for recording in contents().recordings {
            try Task.checkCancellation()
            let audio = recordingURL(recording)
            guard let existingSize = recording.sourceSize ?? (try? audio.resourceValues(forKeys: [.fileSizeKey]).fileSize),
                  existingSize == size else { continue }
            let cache = recordingDirectory(recording.id).appending(path: Self.digestFile, directoryHint: .notDirectory)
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

    func deleteRecording(_ id: UUID) throws {
        let folder = recordingDirectory(id)
        let values: URLResourceValues
        do {
            values = try folder.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
        } catch CocoaError.fileReadNoSuchFile {
            return
        } catch CocoaError.fileNoSuchFile {
            return
        }
        guard values.isDirectory == true, values.isSymbolicLink != true else { throw RecordingError.invalidRecord }

        // One rename removes the recording from the library. A later listing can retry cleanup.
        let discarded = recordingsDirectory.appending(path: ".deleting-" + id.uuidString, directoryHint: .isDirectory)
        try files.moveItem(at: folder, to: discarded)
        try? files.removeItem(at: discarded)
    }

    /// Removes a take's folder (audio, brief and report) and its favorite mark. One rename takes it out of
    /// history at once, since history lists only folders named by a take's identifier.
    func deleteTake(_ id: UUID, in folder: URL) throws {
        let discarded = folder.deletingLastPathComponent()
            .appending(path: ".deleting-" + id.uuidString, directoryHint: .isDirectory)
        try files.moveItem(at: folder, to: discarded)
        // The take is already gone from history; `sweepDiscardedTakes` retries anything left behind.
        try? files.removeItem(at: discarded)
        // A stale favorite mark names no take, so failing to remove it does not fail the deletion.
        try? setFavorite(id, isFavorite: false)
    }

    /// Finishes take deletions that were interrupted after the rename, for example by the app being closed.
    func sweepDiscardedTakes(in renders: URL) {
        guard let folders = try? children(of: renders, options: []) else { return }
        for folder in folders where folder.lastPathComponent.hasPrefix(".deleting-") {
            try? files.removeItem(at: folder)
        }
    }

    nonisolated func recordingURL(_ recording: MobilePersonalRecording) -> URL {
        recordingDirectory(recording.id).appending(path: "Audio", directoryHint: .isDirectory)
            .appending(component: recording.storedName ?? recording.originalName, directoryHint: .notDirectory)
    }

    static func hasFile(at url: URL) -> Bool {
        let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        return values?.isRegularFile == true && (values?.fileSize ?? 0) > 0
    }

    private nonisolated func recordingDirectory(_ id: UUID) -> URL {
        recordingsDirectory.appending(path: id.uuidString, directoryHint: .isDirectory)
    }

    private func children(of folder: URL, options: FileManager.DirectoryEnumerationOptions = .skipsHiddenFiles) throws -> [URL] {
        do { return try files.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil, options: options) }
        catch CocoaError.fileReadNoSuchFile { return [] }
        catch CocoaError.fileNoSuchFile { return [] }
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
                guard values.isRegularFile == true, values.isSymbolicLink != true else {
                    throw RecordingError.invalidAudio
                }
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

    /// `name` made safe as a file name and given the source's extension, or the source's own name without one.
    private static func filename(named name: String?, for source: URL) -> String {
        let cleaned = String((name ?? "").replacing("/", with: "-").replacing(":", with: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines).prefix(120))
        guard !cleaned.isEmpty, cleaned != ".", cleaned != ".." else { return source.lastPathComponent }
        return source.pathExtension.isEmpty ? cleaned : cleaned + "." + source.pathExtension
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
