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
    nonisolated func versionsDirectory(_ id: UUID) -> URL { adapterDirectory(id).appendingPathComponent("Versions") }
    nonisolated func versionURL(_ versionID: UUID, in id: UUID) -> URL {
        versionsDirectory(id).appendingPathComponent(versionID.uuidString + "." + SoundVersionArchive.fileExtension)
    }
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
                var sound = try project(id)
                do {
                    let reconciled = try reconcileVersions(of: sound)
                    sound = reconciled.project
                    listing.issues += reconciled.issues
                } catch { listing.issues.append("Couldn’t check the versions of \(sound.name): \(error.localizedDescription)") }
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
              Set(value.versions.map(\.id)).count == value.versions.count,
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

    // MARK: - Versions

    /// Record a version whose adapter is already at `versionURL`. Committing the same version again
    /// keeps its press number and any name or note the musician gave it in the meantime.
    @discardableResult
    func commitVersion(_ version: SoundVersion, to id: UUID, activate: Bool = true) throws -> SoundVersion {
        var value = try project(id)
        guard files.fileExists(atPath: versionURL(version.id, in: id).path) else { throw LibraryError.missingVersion }
        var record = version
        record.name = record.name.trimmingCharacters(in: .whitespacesAndNewlines)
        if let index = value.versions.firstIndex(where: { $0.id == version.id }) {
            let existing = value.versions.remove(at: index)
            record.number = existing.number
            if record.name.isEmpty || existing.name != SoundVersion.defaultName(existing.number) { record.name = existing.name }
            if !existing.note.isEmpty { record.note = existing.note }
        }
        Self.press(&record, in: &value)
        value.versions.append(record)
        value.versions.sort { $0.number > $1.number }
        if activate || value.version(value.activeVersionID) == nil { value.activeVersionID = record.id }
        try commit(value)
        return record
    }

    /// An empty name returns the version to its default, "Version N".
    func renameVersion(_ versionID: UUID, in id: UUID, to name: String) throws {
        var value = try project(id)
        guard let index = value.versions.firstIndex(where: { $0.id == versionID }) else { throw LibraryError.missingVersion }
        let trimmed = String(name.trimmingCharacters(in: .whitespacesAndNewlines).prefix(SoundVersion.maximumNameLength))
        value.versions[index].name = trimmed.isEmpty ? SoundVersion.defaultName(value.versions[index].number) : trimmed
        try commit(value)
        relabel(value.versions[index], in: id)
    }

    func editVersionNote(_ versionID: UUID, in id: UUID, note: String) throws {
        var value = try project(id)
        guard let index = value.versions.firstIndex(where: { $0.id == versionID }) else { throw LibraryError.missingVersion }
        value.versions[index].note = String(note.trimmingCharacters(in: .whitespacesAndNewlines).prefix(SoundVersion.maximumNoteLength))
        try commit(value)
        relabel(value.versions[index], in: id)
    }

    /// Write the name and note into the version's file too, so an older build or a lost manifest
    /// still finds them. The manifest is the record; this copy is best effort. Only the header is
    /// rewritten and the file is replaced atomically, so a renderer holding the old file is unaffected.
    private func relabel(_ version: SoundVersion, in id: UUID) {
        let url = versionURL(version.id, in: id)
        try? SoundVersionArchive.copy(url, to: url, adding: SoundVersionArchive.labelMetadata(for: version))
    }

    func setActiveVersion(_ versionID: UUID, in id: UUID) throws {
        var value = try project(id)
        guard value.version(versionID) != nil else { throw LibraryError.missingVersion }
        value.activeVersionID = versionID
        try commit(value)
    }

    /// Remove one version. The training lock keeps a running job from losing the version it
    /// continues from. The file is set aside before the manifest commit so a failed removal can
    /// never bring the version back to the shelf.
    @discardableResult
    func deleteVersion(_ versionID: UUID, from id: UUID) throws -> SoundProject {
        let lease = try SoundTrainingWorkspace(output: adapterDirectory(id))
        return try withExtendedLifetime(lease) {
            var value = try project(id)
            guard let index = value.versions.firstIndex(where: { $0.id == versionID }) else { throw LibraryError.missingVersion }
            let file = versionURL(versionID, in: id)
            let detached = versionsDirectory(id).appendingPathComponent(".deleting-" + file.lastPathComponent)
            let moved = files.fileExists(atPath: file.path)
            if moved { try files.moveItem(at: file, to: detached) }
            value.versions.remove(at: index)
            if value.activeVersionID == versionID { value.activeVersionID = value.versions.first?.id }
            do { try commit(value) }
            catch {
                if moved { try? files.moveItem(at: detached, to: file) }
                throw error
            }
            if moved { try? files.removeItem(at: detached) }
            // A job marker that published this version must not come back as a paused run.
            SoundTrainingWorkspace.discardJob(publishing: versionID, output: adapterDirectory(id))
            return value
        }
    }

    /// A version's file as it is exported, for a save dialog to write.
    func exportData(_ versionID: UUID, in id: UUID) throws -> Data {
        guard let version = try project(id).version(versionID) else { throw LibraryError.missingVersion }
        return try SoundVersionArchive.relabeled(versionURL(versionID, in: id), adding: SoundVersionArchive.exportMetadata(for: version))
    }

    /// Write a copy of a version, with its name, note and training record in the file's metadata.
    func exportVersion(_ versionID: UUID, in id: UUID, to destination: URL) throws {
        guard let version = try project(id).version(versionID) else { throw LibraryError.missingVersion }
        let access = destination.startAccessingSecurityScopedResource()
        defer { if access { destination.stopAccessingSecurityScopedResource() } }
        try SoundVersionArchive.copy(versionURL(versionID, in: id), to: destination,
                                     adding: SoundVersionArchive.exportMetadata(for: version))
    }

    /// Add an exported version file to a sound as its newest pressing.
    @discardableResult
    func importVersion(from source: URL, into id: UUID) throws -> SoundVersion {
        var value = try project(id)
        let access = source.startAccessingSecurityScopedResource()
        defer { if access { source.stopAccessingSecurityScopedResource() } }
        // Check the file before copying any of it.
        let resolved = source.resolvingSymlinksInPath()
        let properties = try resolved.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        guard properties.isRegularFile == true else { throw SoundVersionArchive.InvalidAdapter("This isn’t a file Cantis can import.") }
        guard let size = properties.fileSize, size <= SoundVersionArchive.maximumFileSize else {
            throw SoundVersionArchive.InvalidAdapter("This file is far larger than a Cantis sound version.")
        }
        try SoundVersionArchive.validate(resolved)
        let versionID = UUID()
        let folder = versionsDirectory(id)
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        let staged = folder.appendingPathComponent(".importing-\(versionID.uuidString).\(SoundVersionArchive.fileExtension)")
        let destination = versionURL(versionID, in: id)
        try files.copyItem(at: resolved, to: staged)
        let metadata: [String: String]
        do {
            metadata = try SoundVersionArchive.validate(staged).metadata
            try files.moveItem(at: staged, to: destination)
        } catch {
            try? files.removeItem(at: staged)
            throw error
        }
        var version = SoundVersionArchive.version(from: metadata, id: versionID,
                                                  fallbackName: source.deletingPathExtension().lastPathComponent,
                                                  createdAt: .now, origin: .imported)
        Self.press(&version, in: &value)
        value.versions.insert(version, at: 0)
        if value.version(value.activeVersionID) == nil { value.activeVersionID = version.id }
        do { try commit(value) }
        catch { try? files.removeItem(at: destination); throw error }
        return version
    }

    /// Bring the manifest and the version files into agreement: move a pre-versions adapter onto the
    /// shelf as its first version, adopt version files a stopped process never recorded, drop entries
    /// whose file has gone and keep an active version whenever any exist.
    func reconcileVersions(of project: SoundProject) throws -> (project: SoundProject, issues: [String]) {
        var value = project
        var issues: [String] = []
        var changed = false
        let folder = versionsDirectory(project.id)
        let legacy = adapterDirectory(project.id).appendingPathComponent("adapter.safetensors")
        var migrated: UUID?
        if files.fileExists(atPath: legacy.path) {
            try files.createDirectory(at: folder, withIntermediateDirectories: true)
            // Reuse the training job's ID so a job marker left from before the move still reads as finished.
            var versionID = (try? SafetensorsReader(url: legacy))?.metadata[SoundVersionArchive.Key.trainingJobID].flatMap(UUID.init) ?? UUID()
            if value.version(versionID) != nil || files.fileExists(atPath: versionURL(versionID, in: project.id).path) { versionID = UUID() }
            try files.moveItem(at: legacy, to: versionURL(versionID, in: project.id))
            migrated = versionID
        }
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .creationDateKey]
        let entries = files.fileExists(atPath: folder.path)
            ? try files.contentsOfDirectory(at: folder, includingPropertiesForKeys: Array(keys)) : []
        var orphans: [(url: URL, id: UUID, created: Date)] = []
        for entry in entries {
            let name = entry.lastPathComponent
            if name.hasPrefix(".deleting-") || name.hasPrefix(".importing-") {
                try? files.removeItem(at: entry)
                continue
            }
            guard entry.pathExtension == SoundVersionArchive.fileExtension,
                  let versionID = UUID(uuidString: entry.deletingPathExtension().lastPathComponent),
                  value.version(versionID) == nil,
                  let properties = try? entry.resourceValues(forKeys: keys), properties.isRegularFile == true else { continue }
            orphans.append((entry, versionID, properties.creationDate ?? .now))
        }
        for orphan in orphans.sorted(by: { $0.created < $1.created }) {
            guard let reader = try? SoundVersionArchive.validate(orphan.url) else {
                // Set it aside under a name the shelf ignores, so it is reported once and kept for recovery.
                let quarantined = folder.appendingPathComponent(".unreadable-" + orphan.url.lastPathComponent)
                try? files.moveItem(at: orphan.url, to: quarantined)
                issues.append("A version file of \(project.name), \(orphan.url.lastPathComponent), couldn’t be read. It was set aside as \(quarantined.lastPathComponent) in the sound’s Versions folder.")
                continue
            }
            var version = SoundVersionArchive.version(from: reader.metadata, id: orphan.id, fallbackName: "",
                                                      createdAt: orphan.created,
                                                      origin: orphan.id == migrated ? .migrated : .trained)
            Self.press(&version, in: &value)
            value.versions.append(version)
            changed = true
        }
        let present = value.versions.filter { files.fileExists(atPath: versionURL($0.id, in: project.id).path) }
        if present.count != value.versions.count {
            let lost = value.versions.count - present.count
            issues.append((lost == 1 ? "A version" : "\(lost) versions") + " of \(project.name) went missing from this Mac and left the shelf.")
            value.versions = present
            changed = true
        }
        value.versions.sort { $0.number > $1.number }
        if value.version(value.activeVersionID) == nil, value.activeVersionID != value.versions.first?.id {
            value.activeVersionID = value.versions.first?.id
            changed = true
        }
        // Housekeeping is not an edit, so the library's order stays as the musician left it.
        if changed { try commit(value, touch: false) }
        return (value, issues)
    }

    /// Give a version its press number and, without a chosen name, the default "Version N".
    private static func press(_ version: inout SoundVersion, in project: inout SoundProject) {
        if version.number <= 0 { version.number = project.nextVersionNumber }
        project.pressings = max(project.pressings, version.number)
        if version.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            version.name = SoundVersion.defaultName(version.number)
        }
    }

    private func commit(_ value: SoundProject, touch: Bool = true) throws {
        var latest = value
        if touch { latest.updatedAt = .now }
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
        case emptyName, invalidProject, invalidAudio, invalidExcerpt, duplicate, missingClip, missingVersion
        var errorDescription: String? {
            switch self {
            case .emptyName: "Enter a name for your sound."
            case .invalidProject: "The sound manifest contains invalid data."
            case .invalidAudio: "Cantis couldn’t read audio from this file."
            case .invalidExcerpt: "Choose a passage within this recording."
            case .duplicate: "This recording is already in the sound."
            case .missingClip: "This clip has already been removed."
            case .missingVersion: "This version is no longer on the shelf."
            }
        }
    }
}
