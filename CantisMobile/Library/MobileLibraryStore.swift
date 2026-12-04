import AVFAudio
import CryptoKit
import Foundation

struct MobilePersonalRecording: Codable, Identifiable, Sendable {
    let id: UUID
    let originalName: String
    let createdAt: Date
    let duration: TimeInterval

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
                          recording.duration.isFinite, recording.duration > 0 else { throw RecordingError.invalidRecord }
                    result.recordings.append(recording)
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

    func importRecording(from source: URL) throws -> MobilePersonalRecording {
        try importRecordingReusingDuplicates(from: source).recording
    }

    /// Copies the file into the library unless a recording with the same bytes is already there,
    /// in which case the existing recording is returned and nothing is added.
    func importRecordingReusingDuplicates(from source: URL) throws -> ImportResult {
        try Task.checkCancellation()
        let originalName = source.lastPathComponent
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

        let fingerprint = try Self.fingerprint(of: copy)
        if let existing = try duplicate(of: fingerprint) {
            return ImportResult(recording: existing, reused: true)
        }
        let duration = try Self.audioDuration(copy)
        let recording = MobilePersonalRecording(id: id, originalName: originalName,
                                                createdAt: .now, duration: duration)
        try JSONEncoder().encode(recording).write(to: staging.appending(path: "recording.json"), options: .atomic)
        try? Data(fingerprint.digest.utf8).write(to: staging.appending(path: Self.digestFile), options: .atomic)
        try Task.checkCancellation()
        try files.moveItem(at: staging, to: destination)
        return ImportResult(recording: recording, reused: false)
    }

    /// Where a recording's sleeve waveform is cached. Deleting the recording removes it too.
    nonisolated func waveformCacheURL(_ recording: MobilePersonalRecording) -> URL {
        recordingDirectory(recording.id).appending(path: "waveform.peaks", directoryHint: .notDirectory)
    }

    private struct Fingerprint {
        let size: Int
        let digest: String
    }

    private static let digestFile = "audio.sha256"

    /// Size is compared first so only same-length files are hashed. Recordings imported before
    /// digests were stored get theirs computed once and saved beside the audio.
    private func duplicate(of fingerprint: Fingerprint) throws -> MobilePersonalRecording? {
        for recording in contents().recordings {
            try Task.checkCancellation()
            let audio = recordingURL(recording)
            guard let size = try? audio.resourceValues(forKeys: [.fileSizeKey]).fileSize, size == fingerprint.size else { continue }
            let cache = recordingDirectory(recording.id).appending(path: Self.digestFile, directoryHint: .notDirectory)
            let digest: String
            if let data = try? Data(contentsOf: cache), let saved = String(data: data, encoding: .utf8), saved.count == 64 {
                digest = saved
            } else {
                guard let computed = try? Self.fingerprint(of: audio).digest else { continue }
                try? Data(computed.utf8).write(to: cache, options: .atomic)
                digest = computed
            }
            if digest == fingerprint.digest { return recording }
        }
        return nil
    }

    private static func fingerprint(of url: URL) throws -> Fingerprint {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        var size = 0
        while true {
            try Task.checkCancellation()
            guard let data = try handle.read(upToCount: 1024 * 1024), !data.isEmpty else { break }
            size += data.count
            hash.update(data: data)
        }
        return Fingerprint(size: size, digest: hash.finalize().map { String(format: "%02x", $0) }.joined())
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

    nonisolated func recordingURL(_ recording: MobilePersonalRecording) -> URL {
        recordingDirectory(recording.id).appending(path: "Audio", directoryHint: .isDirectory)
            .appending(component: recording.originalName, directoryHint: .notDirectory)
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
