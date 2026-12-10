import Foundation
import Observation
import SwiftUI
import UIKit

/// Where a sound stands on this device, for the shelf's state mark and the line under its name.
enum MobileSoundPlace: Equatable, Sendable {
    /// The versions this device keeps for it are here.
    case here
    /// A version or recording is on its way. `version` names the version being fetched, when one is.
    case getting(version: String?, received: Int64, total: Int64)
    /// Its active versions are in iCloud and not on this device. `bytes` is what they would take, when known.
    case inCloud(bytes: Int64?)
    /// Its active versions are in iCloud, and iCloud is off on this device, so they can't come here until it's on.
    case away(bytes: Int64?)
    /// Its newest change is still going up to iCloud.
    case sending
    case failed(String)

    var fraction: Double {
        guard case let .getting(_, received, total) = self, total > 0 else { return 0 }
        return min(1, max(0, Double(received) / Double(total)))
    }
}

/// Something about a whole sound that sync decided and the musician should know, with the one thing they can do.
enum MobileSoundNote: Equatable, Sendable {
    /// It belongs to the iCloud account signed in before this one: held here, out of this account, deleted nowhere.
    case fromAnotherAccount
    /// Another device deleted it, but this one had recordings or versions that never reached iCloud, so it kept them.
    case keptAfterDeleteElsewhere

    init?(_ state: SoundSyncSoundState) {
        if state.fromAnotherAccount { self = .fromAnotherAccount }
        else if state.keptAfterDeleteElsewhere { self = .keptAfterDeleteElsewhere }
        else { return nil }
    }

    /// For the shelf row, after the recordings count.
    var shortLine: String {
        switch self {
        case .fromAnotherAccount: "from your previous iCloud account"
        case .keptAfterDeleteElsewhere: "deleted on another device, kept here"
        }
    }

    func sentence(device: String) -> String {
        switch self {
        case .fromAnotherAccount:
            "This sound came from the iCloud account that was signed in before. It stays on this \(device) and isn’t sent to the account signed in now, and nothing of it is deleted from either. It syncs with its own account again when that account signs back in."
        case .keptAfterDeleteElsewhere:
            "This sound was deleted on another device. This \(device) kept it because it has recordings or versions that never reached iCloud, so it’s only here now. Sync it to bring it back to your other devices, or delete it here too."
        }
    }

    var actionTitle: String {
        switch self {
        case .fromAnotherAccount: "Add to This iCloud Account"
        case .keptAfterDeleteElsewhere: "Sync It Again"
        }
    }
}

/// Where one recording's or version's file is, for the mark beside it.
enum MobileSoundItemPlace: Equatable, Sendable {
    case here
    case sending
    case inCloud(bytes: Int64?)
    /// In iCloud, with iCloud off on this device: it comes here once iCloud is on again.
    case away(bytes: Int64?)
    case downloading(received: Int64, total: Int64)
    case failed(String)
    /// Neither on this device nor anywhere this device can reach.
    case missing
    /// Here, and staying only here: iCloud won't take it ("Too large for iCloud, so it stays on this device.").
    case onlyHere(String)
    /// Not here, and in the iCloud account signed in before, which this sound belongs to.
    case otherAccount

    var isHere: Bool {
        switch self {
        case .here, .sending, .onlyHere: true
        default: false
        }
    }
    var fraction: Double {
        guard case let .downloading(received, total) = self, total > 0 else { return 0 }
        return min(1, max(0, Double(received) / Double(total)))
    }

    @MainActor var accessibilityLabel: String {
        switch self {
        case .here: "On this \(MobileSoundShelf.deviceName)"
        case .sending: "Sending to iCloud"
        case .inCloud: "In iCloud"
        case .away: "In iCloud. Turn on iCloud to get it"
        case .downloading: "Downloading"
        case .failed(let reason): reason
        case .missing: "Not on this \(MobileSoundShelf.deviceName)"
        case .onlyHere(let reason): reason
        case .otherAccount: "In the iCloud account signed in before"
        }
    }
}

/// The musician's sounds as the Sounds page, Compose and Record see them: the library listed from `SoundSync`'s
/// store, where each file is, and the actions the pages offer. One per app, beside `SoundSync`.
///
/// The library is listed again whenever sync lands a change (`SoundSync.libraryRevision`) and after each change
/// made here. Item states come live from `SoundSync`, so a download's progress never relists the library.
@MainActor @Observable
final class MobileSoundShelf {
    let sync: SoundSync
    private(set) var sounds: [SoundProject] = []
    /// What this device holds of each sound: which files are here, with their sizes, and its device choices.
    private(set) var local: [UUID: SoundSyncLocalSound] = [:]
    private(set) var loaded = false
    /// Bumps each time the library has been listed again, so pages can refresh choices made from it.
    private(set) var revision = 0
    @ObservationIgnored private var listings = 0

    init(sync: SoundSync) {
        self.sync = sync
    }

    var store: SoundLibraryStore { sync.store }

    /// "iPhone" or "iPad", for "on this iPhone".
    static var deviceName: String { UIDevice.current.userInterfaceIdiom == .pad ? "iPad" : "iPhone" }

    // MARK: Listing

    /// List the library again. Overlapping requests settle into one listing after the last.
    func reload() async {
        listings &+= 1
        let ticket = listings
        guard let all = try? await store.syncLookupAll(), ticket == listings else { return }
        sounds = all.sounds.map(\.project)
        local = Dictionary(all.sounds.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        loaded = true
        revision &+= 1
    }

    /// What the workspace watches to know when to list again.
    var listingKey: Int { sync.libraryRevision }

    func sound(_ id: UUID?) -> SoundProject? { id.flatMap { id in sounds.first { $0.id == id } } }

    /// The name of the sound recording at `url`, for the playback strip and the Lock Screen.
    func recordingTitle(at url: URL) -> String? {
        let store = store
        for sound in sounds {
            if let clip = sound.clips.first(where: { store.clipURL($0, in: sound.id) == url }) {
                return MobileSoundDetail.title(of: clip)
            }
        }
        return nil
    }

    // MARK: Where things are

    func itemPlace(_ item: UUID, in sound: UUID) -> MobileSoundItemPlace {
        Self.itemPlace(sync.items[item], present: local[sound]?.files[item] != nil, syncOn: sync.isEnabled,
                       held: note(of: sound) == .fromAnotherAccount)
    }

    /// What sync decided about the whole sound that the musician should know, if anything.
    func note(of sound: UUID) -> MobileSoundNote? { MobileSoundNote(sync.soundState(sound)) }

    /// Lets a held or kept sound sync with the iCloud account signed in now.
    @discardableResult
    func letSync(_ sound: UUID) async -> String? {
        if !sync.isEnabled { sync.setEnabled(true) }
        return await setKeepOnThisDevice(false, sound: sound)
    }

    func place(of project: SoundProject) -> MobileSoundPlace {
        Self.place(of: project, items: sync.items, files: local[project.id]?.files ?? [:], syncOn: sync.isEnabled)
    }

    /// The versions and recordings that are only in iCloud: turning iCloud off here leaves them out of reach.
    var onlyInCloud: (versions: Int, recordings: Int) {
        var versions = 0, recordings = 0
        for sound in sounds {
            versions += sound.versions.count { Self.onlyInCloud(sync.items[$0.id]) }
            recordings += sound.clips.count { Self.onlyInCloud(sync.items[$0.id]) }
        }
        return (versions, recordings)
    }

    private nonisolated static func onlyInCloud(_ state: SoundSyncItemState?) -> Bool {
        switch state {
        case .inCloudOnly?, .downloading?: true
        default: false
        }
    }

    /// What turning iCloud off on this device would leave out of reach, in words, or nil when nothing would be.
    nonisolated static func turningOffWarning(versions: Int, recordings: Int, device: String) -> String? {
        guard versions + recordings > 0 else { return nil }
        var away: [String] = []
        if versions > 0 { away.append(versions == 1 ? "1 version" : "\(versions) versions") }
        if recordings > 0 { away.append(recordings == 1 ? "1 recording" : "\(recordings) recordings") }
        let list = away.joined(separator: " and ")
        let verb = versions + recordings == 1 ? "isn’t" : "aren’t"
        return "Everything on this \(device) stays usable. \(list) \(verb) on this \(device) and can’t be used or played until you turn iCloud on again. Nothing is deleted from iCloud."
    }

    /// The versions this device keeps for a sound without being asked: each model's active version.
    nonisolated static func keptVersions(of project: SoundProject) -> [SoundVersion] {
        var kept: [SoundVersion] = []
        for model in SoundAdapter.tunableModels {
            if let version = project.activeVersion(for: model), !kept.contains(where: { $0.id == version.id }) { kept.append(version) }
        }
        // A version for a model this build doesn't know is never kept without being asked: it can't render here.
        if kept.isEmpty, let newest = project.versions.first(where: { !$0.isForUnknownModel }) { kept.append(newest) }
        return kept
    }

    nonisolated static func itemPlace(_ state: SoundSyncItemState?, present: Bool, syncOn: Bool = true,
                                      held: Bool = false) -> MobileSoundItemPlace {
        // A sound held for the previous account has the rest of its files in that account's iCloud, not lost.
        if held, !present, state != .inCloudAndHere {
            switch state {
            case .downloading?, .sending?: break
            default: return .otherAccount
            }
        }
        return switch state {
        case .onThisDeviceOnly?, .inCloudAndHere?: present || state == .inCloudAndHere ? .here : .missing
        case .sending?: .sending
        case .inCloudOnly(let size)?: syncOn ? .inCloud(bytes: size) : .away(bytes: size)
        case let .downloading(received, total)?: .downloading(received: received, total: total)
        case .failed(let failure)?:
            // A file that failed to send is still here; one that failed to arrive is not.
            if present, failure == .tooLarge { .onlyHere(failure.message) }
            else if present, failure == .storageFull || failure == .network { .here }
            else { .failed(failure.message) }
        case nil: present ? .here : .missing
        }
    }

    nonisolated static func place(of project: SoundProject, items: [UUID: SoundSyncItemState], files: [UUID: Int64],
                                  syncOn: Bool = true) -> MobileSoundPlace {
        let all = project.versions.map(\.id) + project.clips.map(\.id)
        var received: Int64 = 0, total: Int64 = 0
        var fetching: String?
        var anyDownload = false
        for id in all {
            guard case let .downloading(got, of)? = items[id] else { continue }
            anyDownload = true
            received += got
            total += of
            if fetching == nil, let version = project.version(id) { fetching = version.name }
        }
        if anyDownload { return .getting(version: fetching, received: received, total: total) }
        let kept = keptVersions(of: project).map(\.id)
        let places = kept.map { itemPlace(items[$0], present: files[$0] != nil, syncOn: syncOn) }
        if let failure = places.first(where: { if case .failed = $0 { true } else { false } }), case .failed(let reason) = failure {
            return .failed(reason)
        }
        let away = places.compactMap { place -> Int64?? in
            switch place {
            case .inCloud(let bytes), .away(let bytes): .some(bytes)
            default: nil
            }
        }
        if !away.isEmpty {
            let sizes = away.compactMap { $0 }
            let bytes = sizes.count == away.count ? sizes.reduce(0, +) : nil
            return syncOn ? .inCloud(bytes: bytes) : .away(bytes: bytes)
        }
        if places.contains(.missing) { return .failed(SoundSyncItemFailure.missing.message) }
        if all.contains(where: { if case .sending? = items[$0] { true } else { false } }) { return .sending }
        return .here
    }

    /// "6 recordings · tuned for Fast, Detailed", or what is happening to it.
    nonisolated static func summary(of project: SoundProject, place: MobileSoundPlace, note: MobileSoundNote? = nil) -> String {
        let count = project.clips.count
        var parts = [count == 1 ? "1 recording" : "\(count) recordings"]
        if let note {
            parts.append(note.shortLine)
            return parts.joined(separator: " · ")
        }
        switch place {
        case .getting(let version, _, _):
            parts.append(version.map { "getting \($0)" } ?? "getting recordings")
        case .failed(let reason):
            parts.append(reason.trimmingCharacters(in: CharacterSet(charactersIn: ".")).lowercasedFirst)
        default:
            if let tuned = tunedLine(project) { parts.append(tuned) }
            if case .inCloud = place { parts.append("in iCloud") }
            if case .away = place { parts.append("in iCloud, turn iCloud on to get it") }
        }
        return parts.joined(separator: " · ")
    }

    /// What a version made for a model this build doesn't know says instead of a model name.
    nonisolated static let unknownModelSentence =
        "Made for a model this version of Cantis doesn’t know. Update Cantis to use it."

    /// Sounds Compose and Record can render in: each has a version for a model this build knows.
    var usable: [SoundProject] { sounds.filter { !$0.tunedModels.isEmpty } }

    /// "tuned for Fast, Detailed", or nil for a sound with no versions.
    nonisolated static func tunedLine(_ project: SoundProject, joiner: String = ", ") -> String? {
        let models = SoundAdapter.tunableModels.filter { project.tunedModels.contains($0) }
        guard !models.isEmpty else { return nil }
        return "tuned for " + models.map(\.plainName).joined(separator: joiner)
    }

    /// "Tuned for Detailed and Fast. Cantis uses the version that fits the model you pick."
    nonisolated static func tunedSentence(_ project: SoundProject) -> String {
        // The model iPhone and iPad render with by default first.
        let order: [DiTVariant] = [.sft, .turbo, .base]
        let models = order.filter { project.tunedModels.contains($0) }
        switch models.count {
        case 0 where project.versions.contains(where: \.isForUnknownModel):
            return "Its versions were made for a model this version of Cantis doesn’t know. Update Cantis to use them."
        case 0: return "Not tuned yet. Tune it in Cantis on a Mac, and its versions arrive here."
        case 1: return "Tuned for \(models[0].plainName). Tune it for another model in Cantis on a Mac."
        default:
            let names = models.map(\.plainName)
            let list = names.dropLast().joined(separator: ", ") + " and " + names.last!
            return "Tuned for \(list). Cantis uses the version that fits the model you pick."
        }
    }

    // MARK: This device

    /// Sounds with a version here, and the bytes everything of theirs takes on this device.
    var onDevice: (sounds: Int, bytes: Int64) {
        var count = 0
        var bytes: Int64 = 0
        for sound in sounds {
            let files = local[sound.id]?.files ?? [:]
            bytes += files.values.reduce(0, +)
            if sound.versions.contains(where: { files[$0.id] != nil }) { count += 1 }
        }
        return (count, bytes)
    }

    /// The files of `sound` that are both here and in iCloud, so removing them from this device loses nothing.
    func removable(in project: SoundProject) -> [UUID] {
        (project.versions.map(\.id) + project.clips.map(\.id)).filter { sync.items[$0] == .inCloudAndHere }
    }

    var removableEverywhere: [(sound: UUID, item: UUID)] {
        sounds.flatMap { sound in removable(in: sound).map { (sound.id, $0) } }
    }

    /// What removing everything iCloud keeps would free on this device.
    var removableBytes: Int64 {
        removableEverywhere.reduce(0) { $0 + (local[$1.sound]?.files[$1.item] ?? 0) }
    }

    // MARK: Using a sound

    /// The sound as a render takes it, with `chosen` pinned when the musician picked one version.
    func selection(_ project: SoundProject, chosen: UUID? = nil) -> SoundSelection {
        let store = store
        return SoundSelection(project: project, chosen: chosen) { store.versionURL($0, in: project.id) }
    }

    /// `current` brought up to date with the library: renamed, with new versions and choices, or nil once deleted.
    func refreshed(_ current: SoundSelection?) -> SoundSelection? {
        guard let current else { return nil }
        guard loaded else { return current }
        guard let project = sound(current.id) else { return nil }
        return selection(project, chosen: current.chosenVersionID)
    }

    /// Brings the sounds Compose and Record render in up to date with the library: renamed, with new versions, or
    /// gone once deleted. Compose's sound stays as it is while a render uses it; call this again when it ends.
    func follow(studio: MobileStudio, record: MobileRecordRoom) {
        if studio.active == nil, let current = studio.sound { studio.useSound(refreshed(current)) }
        if let current = record.sound { record.sound = refreshed(current) }
    }

    // MARK: Changes
    //
    // Each change returns what went wrong, in a sentence, or nil, so the page that asked can say so in place.

    @discardableResult
    func setActive(_ version: SoundVersion, in sound: UUID) async -> String? {
        guard !version.isForUnknownModel else { return MobileSoundShelf.unknownModelSentence }
        return await perform { try await $0.setActiveVersion(version.id, in: sound) }
    }

    @discardableResult
    func rename(_ sound: UUID, to name: String) async -> String? {
        await perform { try await $0.rename(sound, to: name) }
    }

    @discardableResult
    func delete(_ sound: UUID) async -> String? {
        await perform { try await $0.delete(sound) }
    }

    @discardableResult
    func download(_ item: UUID, in sound: UUID) async -> String? {
        do {
            try await sync.download(item, in: sound)
            return nil
        } catch {
            return "Couldn’t download it. \(error.localizedDescription)"
        }
    }

    /// Download every version this device keeps for `project` that isn't here.
    @discardableResult
    func downloadKept(_ project: SoundProject) async -> String? {
        var failure: String?
        for version in Self.keptVersions(of: project) where !itemPlace(version.id, in: project.id).isHere {
            if let problem = await download(version.id, in: project.id), failure == nil { failure = problem }
        }
        return failure
    }

    @discardableResult
    func evict(_ item: UUID, in sound: UUID) async -> String? {
        let failure = await Self.removing([(sound, item)], from: sync)
        await reload()
        return failure
    }

    /// Remove from this device every file of the sound that iCloud keeps. Takes the sound's ID, so it acts on the
    /// sound as it is now rather than as a page last drew it.
    @discardableResult
    func evictAll(in sound: UUID) async -> String? {
        guard let project = self.sound(sound) else { return nil }
        let failure = await Self.removing(removable(in: project).map { (sound, $0) }, from: sync)
        await reload()
        return failure
    }

    @discardableResult
    func evictEverything() async -> String? {
        let failure = await Self.removing(removableEverywhere, from: sync)
        await reload()
        return failure
    }

    /// Removes each file, carrying on past failures, and sums them up: "Couldn’t remove 2 files. <first reason>".
    private static func removing(_ files: [(sound: UUID, item: UUID)], from sync: SoundSync) async -> String? {
        var failed = 0
        var first: String?
        for (sound, item) in files {
            do { try await sync.evict(item, in: sound) } catch {
                failed += 1
                if first == nil { first = error.localizedDescription }
            }
        }
        guard let first else { return nil }
        return (failed == 1 ? "Couldn’t remove a file. " : "Couldn’t remove \(failed) files. ") + first
    }

    @discardableResult
    func setKeepOnThisDevice(_ keep: Bool, sound: UUID) async -> String? {
        var failure: String?
        do { try await sync.setKeepOnThisDevice(keep, sound: sound) }
        catch { failure = error.localizedDescription }
        await reload()
        return failure
    }

    /// Add an exported version file, into `sound` or as a new sound: the sound it went into, or what went wrong.
    func importVersion(from url: URL, into sound: UUID?) async -> Result<UUID?, MobileSoundFailure> {
        do {
            let version = try await sync.importVersion(from: url, into: sound)
            await reload()
            return .success(sound ?? sounds.first { $0.version(version.id) != nil }?.id)
        } catch {
            return .failure(MobileSoundFailure("Couldn’t import that file. \(error.localizedDescription)"))
        }
    }

    private func perform(_ change: @escaping @Sendable (SoundLibraryStore) async throws -> Void) async -> String? {
        var failure: String?
        do { try await change(store) }
        catch { failure = error.localizedDescription }
        await reload()
        return failure
    }
}

/// Something that went wrong with a sound, for the page that asked to show where the musician is.
struct MobileSoundFailure: Error, Identifiable, Equatable {
    let id = UUID()
    let message: String
    init(_ message: String) { self.message = message }
}

extension View {
    /// Shows `failure` as an alert on this page, and forgets it once dismissed.
    func soundFailureAlert(_ failure: Binding<String?>) -> some View {
        alert("Sounds", isPresented: Binding(get: { failure.wrappedValue != nil }, set: { if !$0 { failure.wrappedValue = nil } })) {
            Button("OK", role: .cancel) { failure.wrappedValue = nil }
        } message: {
            Text(failure.wrappedValue ?? "")
        }
    }
}

private extension String {
    var lowercasedFirst: String { prefix(1).lowercased() + dropFirst() }
}
