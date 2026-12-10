import Foundation

/// What this device knows about a sound beyond its manifest, kept beside it in `device.json`. It describes this
/// device only and is never synced.
struct SoundDeviceState: Codable, Sendable, Equatable {
    /// Keep the sound only on this device: sync leaves it out, and removes it from iCloud if it was there.
    var keepOnThisDevice = false
    /// Clips and versions whose file is in iCloud. A missing file for one of these is "not downloaded", never "gone",
    /// so listing the library keeps it on the shelf.
    var cloudFiles: Set<UUID> = []
    /// Files the musician removed from this device. They stay in iCloud and aren't fetched again unless asked for.
    var evicted: Set<UUID> = []
    /// Files the musician asked for on this device that haven't arrived yet.
    var requested: Set<UUID> = []
    /// The iCloud account (as the engine's account hash) this sound belonged to when another account took over on
    /// this device. Sync leaves it out of every other account, without deleting anything anywhere, until the
    /// musician lets it sync; signing back in to that account lets it rejoin by itself.
    var heldForAccount: String?
    /// When another device deleted the sound while this one had recordings or versions iCloud never got. The sound
    /// stays here with that work, kept on this device, until the musician decides.
    var deletedElsewhere: Date?
    /// Recordings and versions another device deleted whose file never left this device. No other device could have
    /// had their audio, so they stay here, on this device only, and sync leaves them out.
    var localOnlyItems: Set<UUID> = []

    init() {}

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        keepOnThisDevice = try values.decodeIfPresent(Bool.self, forKey: .keepOnThisDevice) ?? false
        cloudFiles = try values.decodeIfPresent(Set<UUID>.self, forKey: .cloudFiles) ?? []
        evicted = try values.decodeIfPresent(Set<UUID>.self, forKey: .evicted) ?? []
        requested = try values.decodeIfPresent(Set<UUID>.self, forKey: .requested) ?? []
        heldForAccount = try values.decodeIfPresent(String.self, forKey: .heldForAccount)
        deletedElsewhere = try values.decodeIfPresent(Date.self, forKey: .deletedElsewhere)
        localOnlyItems = try values.decodeIfPresent(Set<UUID>.self, forKey: .localOnlyItems) ?? []
    }
}

/// One sound as sync sees it on this device: its manifest, its device state and which of its files are here.
struct SoundSyncLocalSound: Sendable {
    var project: SoundProject
    var device: SoundDeviceState
    /// Clips and versions whose file is on this device, with the file's size in bytes.
    var files: [UUID: Int64]

    var id: UUID { project.id }
}

enum SoundSyncLookup: Sendable {
    case present(SoundSyncLocalSound)
    /// No folder: the sound isn't on this device.
    case missing
    /// A folder whose manifest can't be read. Sync never treats it as deleted.
    case unreadable
}

/// The store's side of iCloud sync. Every change here goes through the same manifest commits and staged file moves
/// as the musician's own edits, so a stopped process never leaves a half-applied change. Nothing in this extension
/// trusts a path from iCloud: files are named by the UUIDs in the manifest.
extension SoundLibraryStore {
    nonisolated func deviceStateURL(_ id: UUID) -> URL { directory(id).appendingPathComponent("device.json") }

    func deviceState(_ id: UUID) -> SoundDeviceState {
        guard let data = try? Data(contentsOf: deviceStateURL(id)),
              let value = try? JSONDecoder().decode(SoundDeviceState.self, from: data) else { return SoundDeviceState() }
        return value
    }

    @discardableResult
    func updateDeviceState(_ id: UUID, _ change: (inout SoundDeviceState) -> Void) throws -> SoundDeviceState {
        guard files.fileExists(atPath: directory(id).appendingPathComponent("project.json").path) else { throw LibraryError.invalidProject }
        var value = deviceState(id)
        let before = value
        change(&value)
        guard value != before else { return value }
        try JSONEncoder().encode(value).write(to: deviceStateURL(id), options: .atomic)
        return value
    }

    // MARK: Reading

    func syncLookup(_ id: UUID) -> SoundSyncLookup {
        guard files.fileExists(atPath: directory(id).path) else { return .missing }
        guard var value = try? project(id) else { return .unreadable }
        if let reconciled = try? reconcileVersions(of: value) { value = reconciled.project }
        return .present(local(value))
    }

    /// Every readable sound, and the folders whose manifest couldn't be read.
    func syncLookupAll() throws -> (sounds: [SoundSyncLocalSound], unreadable: Set<UUID>) {
        let listing = try list()
        return (listing.projects.map(local), listing.unreadable)
    }

    private func local(_ value: SoundProject) -> SoundSyncLocalSound {
        var sizes: [UUID: Int64] = [:]
        for clip in value.clips { sizes[clip.id] = fileSize(clipURL(clip, in: value.id)) }
        for version in value.versions { sizes[version.id] = fileSize(versionURL(version.id, in: value.id)) }
        return SoundSyncLocalSound(project: value, device: deviceState(value.id), files: sizes)
    }

    private func fileSize(_ url: URL) -> Int64? {
        guard let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey]),
              values.isRegularFile == true, let size = values.fileSize else { return nil }
        return Int64(size)
    }

    // MARK: Changes from iCloud

    /// Create a sound that arrived from iCloud, or take its name and choices from `header`, keeping the clips and
    /// versions this device has. The press count only grows, and the library order follows the latest change.
    @discardableResult
    func applyRemoteSound(_ header: SoundProject, updatedAt: Date) throws -> SoundProject {
        var value = header
        value.clips = []
        value.versions = []
        if let local = try? project(header.id) {
            value.clips = local.clips
            value.versions = local.versions
            value.pressings = max(local.pressings, header.pressings, local.versions.map(\.number).max() ?? 0)
            value.updatedAt = max(local.updatedAt, updatedAt)
            try commit(value, touch: false)
            return value
        }
        let folder = directory(header.id)
        // A folder whose manifest can't be read is left for the musician; sync never writes over it.
        guard !files.fileExists(atPath: folder.path) else { throw LibraryError.invalidProject }
        value.updatedAt = updatedAt
        try files.createDirectory(at: root, withIntermediateDirectories: true)
        // The manifest is written beside the library and the folder moved into place, so a stopped process never
        // leaves a sound folder without one. `list()` clears a staging folder left behind.
        let staging = root.appendingPathComponent(".arriving-" + header.id.uuidString)
        try? files.removeItem(at: staging)
        try files.createDirectory(at: staging, withIntermediateDirectories: true)
        do {
            try JSONEncoder().encode(value).write(to: staging.appendingPathComponent("project.json"), options: .atomic)
            try files.moveItem(at: staging, to: folder)
        } catch {
            try? files.removeItem(at: staging)
            throw error
        }
        announce(.sound(header.id))
        return value
    }

    /// Add or update a clip from iCloud. Its recording may not be on this device yet. Returns true for a new clip.
    @discardableResult
    func applyRemoteClip(_ clip: SoundSourceClip, to id: UUID) throws -> Bool {
        var value = try project(id)
        try updateDeviceState(id) { $0.cloudFiles.insert(clip.id) }
        if let index = value.clips.firstIndex(where: { $0.id == clip.id }) {
            let existing = value.clips[index]
            // A recording never changes under its ID. A record that says otherwise isn't this clip.
            guard existing.checksum == clip.checksum, existing.fileExtension == clip.fileExtension else { throw LibraryError.invalidProject }
            value.clips[index] = clip
            try commit(value, touch: false)
            return false
        }
        value.clips.append(clip)
        try commit(value, touch: false)
        return true
    }

    /// Add or update a version from iCloud. Its file may not be on this device yet. Returns true for a new version.
    ///
    /// Two Macs that train the same sound while apart both press the next number. Every device settles such a tie
    /// the same way: the earlier version keeps the number and the later one takes the next free number (and the
    /// matching default name, if it still has one).
    @discardableResult
    func applyRemoteVersion(_ version: SoundVersion, to id: UUID) throws -> Bool {
        var value = try project(id)
        try updateDeviceState(id) { $0.cloudFiles.insert(version.id) }
        var record = version
        let isNew: Bool
        if let index = value.versions.firstIndex(where: { $0.id == version.id }) {
            value.versions.remove(at: index)
            isNew = false
        } else {
            isNew = true
        }
        Self.press(&record, in: &value)
        value.versions.append(record)
        Self.settleDuplicateNumbers(in: &value)
        value.versions.sort { $0.number > $1.number }
        try commit(value, touch: false)
        if !isNew, let saved = value.version(version.id), files.fileExists(atPath: versionURL(version.id, in: id).path) {
            relabel(saved, in: id)
        }
        return isNew
    }

    static func settleDuplicateNumbers(in project: inout SoundProject) {
        let groups = Dictionary(grouping: project.versions.indices, by: { project.versions[$0].number })
        for (number, indices) in groups.sorted(by: { $0.key < $1.key }) where indices.count > 1 {
            let ordered = indices.sorted {
                let a = project.versions[$0], b = project.versions[$1]
                return a.createdAt == b.createdAt ? a.id.uuidString < b.id.uuidString : a.createdAt < b.createdAt
            }
            for index in ordered.dropFirst() {
                let next = project.nextVersionNumber
                if project.versions[index].name == SoundVersion.defaultName(number) {
                    project.versions[index].name = SoundVersion.defaultName(next)
                }
                project.versions[index].number = next
                project.pressings = max(project.pressings, next)
            }
        }
    }

    /// Remove a clip deleted on another device. Nothing happens if it's already gone.
    func removeRemoteClip(_ clipID: UUID, from id: UUID) throws {
        guard let value = try? project(id), value.clips.contains(where: { $0.id == clipID }) else { return }
        try withTrainingLease(id) { try remove(clipID, from: id) }
        _ = try? updateDeviceState(id) { $0.forget(clipID) }
    }

    /// Remove a version deleted on another device. Nothing happens if it's already gone. A running training job
    /// on this sound holds its lock, so this throws and sync tries again later.
    func removeRemoteVersion(_ versionID: UUID, from id: UUID) throws {
        guard let value = try? project(id), value.version(versionID) != nil else { return }
        try deleteVersion(versionID, from: id)
        _ = try? updateDeviceState(id) { $0.forget(versionID) }
    }

    /// Remove a sound deleted on another device, or taken out of iCloud there to keep on that device alone.
    func removeRemoteSound(_ id: UUID) throws {
        guard files.fileExists(atPath: directory(id).path) else { return }
        try delete(id)
    }

    // MARK: Files

    /// Move a downloaded and checked version file into place, if the version is still on the shelf. Returns false
    /// when the version went while the file was on its way; the caller discards the download.
    @discardableResult
    func installVersionFile(_ staged: URL, version versionID: UUID, in id: UUID) throws -> Bool {
        guard let value = try? project(id), let version = value.version(versionID) else { return false }
        let destination = versionURL(versionID, in: id)
        if !files.fileExists(atPath: destination.path) {
            try files.createDirectory(at: versionsDirectory(id), withIntermediateDirectories: true)
            try files.moveItem(at: staged, to: destination)
            // The file keeps the name and note this device shows.
            relabel(version, in: id)
        }
        try updateDeviceState(id) { $0.arrived(versionID) }
        announce(.sound(id))
        return true
    }

    /// Move a downloaded and checked recording into place, if the clip is still in the sound.
    @discardableResult
    func installClipFile(_ staged: URL, clip clipID: UUID, in id: UUID) throws -> Bool {
        guard let value = try? project(id), let clip = value.clips.first(where: { $0.id == clipID }) else { return false }
        let destination = clipURL(clip, in: id)
        if !files.fileExists(atPath: destination.path) {
            try files.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try files.moveItem(at: staged, to: destination)
        }
        try updateDeviceState(id) { $0.arrived(clipID) }
        announce(.sound(id))
        return true
    }

    /// Remove a file from this device, keeping it in iCloud and on the shelf. Refused for a file iCloud doesn't have.
    func evictFile(_ itemID: UUID, in id: UUID) throws {
        let value = try project(id)
        guard deviceState(id).cloudFiles.contains(itemID) else { throw LibraryError.notInCloud }
        let url: URL
        if let clip = value.clips.first(where: { $0.id == itemID }) { url = clipURL(clip, in: id) }
        else if value.version(itemID) != nil { url = versionURL(itemID, in: id) }
        else { throw LibraryError.missingVersion }
        try withTrainingLease(id) {
            if files.fileExists(atPath: url.path) { try files.removeItem(at: url) }
        }
        try updateDeviceState(id) {
            $0.evicted.insert(itemID)
            $0.requested.remove(itemID)
        }
        announce(.sound(id))
    }

    /// Ask for a file on this device. An evicted file becomes wanted again.
    func requestFile(_ itemID: UUID, in id: UUID) throws {
        try updateDeviceState(id) {
            $0.evicted.remove(itemID)
            $0.requested.insert(itemID)
        }
    }

    /// The sound no longer has a copy in iCloud this device can reach. Versions whose file never came here leave the
    /// shelf the next time the library is listed.
    func forgetCloudCopies(of id: UUID) throws {
        try updateDeviceState(id) {
            $0.cloudFiles = []
            $0.evicted = []
            $0.requested = []
        }
    }

    // MARK: Importing on iPhone and iPad

    /// Make a new sound from an exported version file. An exported file is named "Sound – Version", so the sound
    /// takes the part before the dash unless a name is given.
    @discardableResult
    func importVersionAsNewSound(from source: URL, name: String? = nil) throws -> (sound: SoundProject, version: SoundVersion) {
        let stem = source.deletingPathExtension().lastPathComponent
        let guessed = stem.components(separatedBy: " – ").first?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let chosen = name?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let sound = try create(name: chosen.isEmpty ? (guessed.isEmpty ? "Imported sound" : guessed) : chosen)
        do {
            let version = try importVersion(from: source, into: sound.id)
            return (try project(sound.id), version)
        } catch {
            try? delete(sound.id)
            throw error
        }
    }
}

extension SoundDeviceState {
    mutating func forget(_ itemID: UUID) {
        cloudFiles.remove(itemID)
        evicted.remove(itemID)
        requested.remove(itemID)
    }

    mutating func arrived(_ itemID: UUID) {
        cloudFiles.insert(itemID)
        evicted.remove(itemID)
        requested.remove(itemID)
    }
}
