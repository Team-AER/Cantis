import AVFoundation
import CryptoKit
import Foundation

/// Serializes per-project manifest commits and keeps potentially large audio I/O off the UI actor.
actor SoundLibraryStore {
    let root: URL
    private let files = FileManager.default

    init(root: URL = FileUtilities.appSupportDirectory.appendingPathComponent("Sounds")) { self.root = root }

    nonisolated func directory(_ id: UUID) -> URL { root.appendingPathComponent(id.uuidString) }
    nonisolated func adapterDirectory(_ id: UUID) -> URL { directory(id).appendingPathComponent("Adapter") }
    nonisolated func clipURL(_ clip: SoundSourceClip, in id: UUID) -> URL {
        directory(id).appendingPathComponent("Clips").appendingPathComponent(clip.filename)
    }

    struct Listing: Sendable {
        var projects: [SoundProject] = []
        var issues: [String] = []
    }

    func list() throws -> Listing {
        try files.createDirectory(at: root, withIntermediateDirectories: true)
        var listing = Listing()
        for folder in try files.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) {
            let name = folder.lastPathComponent
            if name.hasPrefix(".deleting-"), UUID(uuidString: String(name.dropFirst(".deleting-".count))) != nil {
                do { try files.removeItem(at: folder) }
                catch { listing.issues.append("Couldn’t finish deleting a sound: \(error.localizedDescription)") }
                continue
            }
            guard let id = UUID(uuidString: folder.lastPathComponent) else { continue }
            do {
                let sound = try project(id)
                listing.projects.append(sound)
                do { try discardUncommittedCopies(in: sound) }
                catch { listing.issues.append("Couldn’t clean up unfinished imports for \(sound.name): \(error.localizedDescription)") }
            } catch { listing.issues.append("Couldn’t open sound \(id.uuidString.prefix(8)): \(error.localizedDescription)") }
        }
        listing.projects.sort { $0.updatedAt > $1.updatedAt }
        return listing
    }

    func project(_ id: UUID) throws -> SoundProject {
        let url = directory(id).appendingPathComponent("project.json")
        let value = try JSONDecoder().decode(SoundProject.self, from: Data(contentsOf: url))
        guard value.id == id,
              Set(value.clips.map(\.id)).count == value.clips.count,
              value.clips.allSatisfy({ $0.fileExtension == Self.safeExtension($0.fileExtension) && $0.duration.isFinite && $0.duration > 0 && (0...$0.latestExcerptStart).contains($0.trainingStart) })
        else { throw LibraryError.invalidProject }
        return value
    }

    func create(name: String) throws -> SoundProject {
        let value = SoundProject(id: UUID(), name: try Self.cleanName(name))
        let folder = directory(value.id)
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        do { try commit(value) } catch { try? files.removeItem(at: folder); throw error }
        return value
    }

    func rename(_ id: UUID, to name: String) throws {
        var value = try project(id)
        value.name = try Self.cleanName(name)
        try commit(value)
    }

    /// Detach the whole project in one rename. A later listing completes cleanup
    /// if the process stopped while reclaiming copies, prepared examples or weights.
    func delete(_ id: UUID) throws {
        let projectFolder = directory(id)
        let deleted = root.appendingPathComponent(".deleting-" + id.uuidString)
        if files.fileExists(atPath: projectFolder.path) {
            let properties = try projectFolder.resourceValues(forKeys: [.isSymbolicLinkKey, .isDirectoryKey])
            guard properties.isSymbolicLink != true, properties.isDirectory == true else { throw LibraryError.invalidProject }
            let lease = try SoundTrainingWorkspace(output: adapterDirectory(id))
            try withExtendedLifetime(lease) {
                try files.moveItem(at: projectFolder, to: deleted)
            }
        }
        // The rename committed the deletion. Any cleanup failure is reported by
        // list(), which retries without reintroducing a partially deleted project.
        if files.fileExists(atPath: deleted.path) { try? files.removeItem(at: deleted) }
    }

    /// Each successfully copied recording receives its own commit. A bad file does not undo prior imports.
    func addClips(_ urls: [URL], to id: UUID) throws -> [String] {
        var value = try project(id)
        try files.createDirectory(at: directory(id).appendingPathComponent("Clips"), withIntermediateDirectories: true)
        var issues: [String] = []
        for url in urls {
            do {
                let clip = try copyRecording(url, into: value)
                value.clips.append(clip)
                do { try commit(value) }
                catch {
                    value.clips.removeLast()
                    try? files.removeItem(at: clipURL(clip, in: id))
                    throw error
                }
            } catch { issues.append("\(url.lastPathComponent) — \(error.localizedDescription)") }
        }
        return issues
    }

    func edit(_ clipID: UUID, in id: UUID, caption: String, role: SoundSourceClip.Role, excerptStart: TimeInterval? = nil) throws {
        var value = try project(id)
        guard let index = value.clips.firstIndex(where: { $0.id == clipID }) else { throw LibraryError.missingClip }
        if let excerptStart {
            guard (0...value.clips[index].latestExcerptStart).contains(excerptStart) else { throw LibraryError.invalidExcerpt }
            value.clips[index].excerptStart = excerptStart == 0 ? nil : excerptStart
        }
        value.clips[index].caption = caption.trimmingCharacters(in: .whitespacesAndNewlines)
        value.clips[index].role = role
        try commit(value)
    }

    func remove(_ clipID: UUID, from id: UUID) throws {
        var value = try project(id)
        guard let index = value.clips.firstIndex(where: { $0.id == clipID }) else { throw LibraryError.missingClip }
        let clip = value.clips.remove(at: index)
        try commit(value)
        let url = clipURL(clip, in: id)
        if files.fileExists(atPath: url.path) { try files.removeItem(at: url) }
    }

    private func commit(_ value: SoundProject) throws {
        var latest = value
        latest.updatedAt = .now
        let data = try JSONEncoder().encode(latest)
        try data.write(to: directory(value.id).appendingPathComponent("project.json"), options: .atomic)
    }

    private func copyRecording(_ url: URL, into project: SoundProject) throws -> SoundSourceClip {
        let access = url.startAccessingSecurityScopedResource()
        defer { if access { url.stopAccessingSecurityScopedResource() } }
        let source = url.resolvingSymlinksInPath()
        guard try source.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else { throw LibraryError.invalidAudio }
        let clipID = UUID()
        let ext = Self.safeExtension(url.pathExtension)
        let name = ext.isEmpty ? clipID.uuidString : "\(clipID.uuidString).\(ext)"
        let destination = directory(project.id).appendingPathComponent("Clips").appendingPathComponent(name)
        do {
            try files.copyItem(at: source, to: destination)
            guard let reader = try? AVAudioFile(forReading: destination),
                  reader.length > 0, reader.processingFormat.channelCount > 0, reader.processingFormat.sampleRate > 0
            else { throw LibraryError.invalidAudio }
            let probeLength = AVAudioFrameCount(min(reader.length, 1024))
            guard let probe = AVAudioPCMBuffer(pcmFormat: reader.processingFormat, frameCapacity: probeLength) else { throw LibraryError.invalidAudio }
            try reader.read(into: probe, frameCount: probeLength)
            guard probe.frameLength > 0 else { throw LibraryError.invalidAudio }
            let duration = Double(reader.length) / reader.processingFormat.sampleRate
            guard duration.isFinite && duration > 0 else { throw LibraryError.invalidAudio }
            let handle = try FileHandle(forReadingFrom: destination)
            defer { try? handle.close() }
            var digest = SHA256()
            while let bytes = try handle.read(upToCount: 1024 * 1024), !bytes.isEmpty { digest.update(data: bytes) }
            let checksum = digest.finalize().map { String(format: "%02x", $0) }.joined()
            guard !project.clips.contains(where: { $0.checksum == checksum }) else { throw LibraryError.duplicate }
            return SoundSourceClip(id: clipID, originalName: url.lastPathComponent, fileExtension: ext, duration: duration,
                                   checksum: checksum, caption: "", role: .training)
        } catch { try? files.removeItem(at: destination); throw error }
    }

    /// A process can exit between the file operation and the atomic manifest commit.
    /// Only UUID-named files owned by this valid project are eligible for recovery.
    private func discardUncommittedCopies(in project: SoundProject) throws {
        let folder = directory(project.id).appendingPathComponent("Clips")
        guard files.fileExists(atPath: folder.path) else { return }
        let referenced = Set(project.clips.map(\.filename))
        let copies = try files.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.isRegularFileKey])
        for copy in copies where !referenced.contains(copy.lastPathComponent) {
            if UUID(uuidString: copy.deletingPathExtension().lastPathComponent) != nil,
               try copy.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
                try files.removeItem(at: copy)
            }
        }
    }

    private static func cleanName(_ name: String) throws -> String {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw LibraryError.emptyName }
        return trimmed
    }

    private static func safeExtension(_ name: String) -> String {
        let lowered = name.lowercased()
        return lowered.count <= 12 && lowered.allSatisfy({ $0.isASCII && ($0.isLetter || $0.isNumber) }) ? lowered : ""
    }

    private enum LibraryError: LocalizedError {
        case emptyName, invalidProject, invalidAudio, invalidExcerpt, duplicate, missingClip
        var errorDescription: String? {
            switch self {
            case .emptyName: "Enter a name for your sound."
            case .invalidProject: "The sound manifest contains invalid data."
            case .invalidAudio: "Cantis couldn’t read audio from this file."
            case .invalidExcerpt: "Choose a passage within this recording."
            case .duplicate: "This recording is already in the sound."
            case .missingClip: "This clip has already been removed."
            }
        }
    }
}
