import Foundation
import Observation
import SwiftData

/// Where the Mac app keeps each kind of thing it makes. A layout audit points every one of them at temporary
/// folders, so its Storage settings never read the musician's library.
struct StorageLocations: Sendable {
    var generated: URL
    var mixes: URL
    var recordings: URL
    var sounds: URL
    var models: URL
    var packs: URL
    var caches: URL
    var diagnostics: URL
    var temporary: URL

    /// The app's own folders.
    static var standard: StorageLocations {
        let support = FileUtilities.appSupportDirectory
        let caches = (FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory)
            .appending(path: Bundle.main.bundleIdentifier ?? "app.aer.cantis", directoryHint: .isDirectory)
        return StorageLocations(generated: FileUtilities.generatedAudioDirectory,
                                mixes: support.appending(path: "Mixes", directoryHint: .isDirectory),
                                recordings: support.appending(path: "Recordings", directoryHint: .isDirectory),
                                sounds: support.appending(path: "Sounds", directoryHint: .isDirectory),
                                models: FileUtilities.modelDirectory,
                                packs: support.appending(path: "CoreAIPacks", directoryHint: .isDirectory),
                                caches: caches,
                                diagnostics: FileUtilities.diagnosticsDirectory,
                                temporary: FileManager.default.temporaryDirectory)
    }

    // MARK: Measuring

    /// Each kind's size on disk. Slow on a large library: call it off the main thread.
    func measure() -> [StorageUsage] {
        let generatedFiles = { (cover: Bool) in
            StorageMeter.allocatedSize(of: generated) { url in
                !url.lastPathComponent.hasPrefix(".") && TakeCoverFile.isCover(named: url.lastPathComponent) == cover
            }
        }
        let stems = stemAssets()
        let stemBytes = stems.reduce(Int64(0)) { $0 + StorageMeter.allocatedSize(of: $1) }
        // A sound keeps its versions in Adapter, and its training run's working files in Adapter/Training.
        let adapters = soundFolders.map { $0.appending(path: "Adapter", directoryHint: .isDirectory) }
        let trainingFolders = adapters.map { $0.appending(path: "Training", directoryHint: .isDirectory) }
        let examples = trainingExamples(includingPending: true)
        let training = soundFolders.map { $0.appending(path: "Clips", directoryHint: .isDirectory) } + trainingFolders
        func total(_ urls: [URL], excluding excluded: [URL] = []) -> Int64 {
            urls.reduce(0) { $0 + StorageMeter.allocatedSize(of: $1, excluding: excluded) }
        }
        return [
            StorageUsage(kind: .takes, bytes: generatedFiles(false)),
            StorageUsage(kind: .covers, bytes: generatedFiles(true)),
            StorageUsage(kind: .mixes, bytes: max(0, StorageMeter.allocatedSize(of: mixes) - stemBytes)),
            StorageUsage(kind: .stems, bytes: stemBytes),
            StorageUsage(kind: .recordings, bytes: StorageMeter.allocatedSize(of: recordings)),
            StorageUsage(kind: .soundVersions, bytes: total(adapters, excluding: trainingFolders)),
            StorageUsage(kind: .soundTraining, bytes: total(training, excluding: examples)),
            StorageUsage(kind: .caches, bytes: total([caches, diagnostics] + examples)),
            StorageUsage(kind: .models, bytes: total([models, packs])),
        ]
    }

    private var soundFolders: [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: sounds, includingPropertiesForKeys: nil)) ?? [])
            .filter { UUID(uuidString: $0.lastPathComponent) != nil }
    }

    /// Mix assets that separation made, read from each session's manifest.
    private func stemAssets() -> [URL] {
        let sessions = ((try? FileManager.default.contentsOfDirectory(at: mixes, includingPropertiesForKeys: nil)) ?? [])
            .filter { UUID(uuidString: $0.lastPathComponent) != nil }
        return sessions.flatMap { folder -> [URL] in
            guard let data = try? Data(contentsOf: folder.appending(path: "Session.json")),
                  let session = try? JSONDecoder().decode(MixSession.self, from: data) else { return [] }
            return Set(session.tracks.filter { $0.isStem == true }.map(\.assetID))
                .map { folder.appending(path: $0.uuidString + ".caf") }
        }
    }

    /// Each sound's cache of encoded training examples. They can be rebuilt from its clips, so they count as
    /// cache, but a sound with a paused training run keeps them unless `includingPending`.
    func trainingExamples(includingPending: Bool) -> [URL] {
        soundFolders.compactMap { sound in
            let training = sound.appending(path: "Adapter/Training", directoryHint: .isDirectory)
            let examples = training.appending(path: "Examples", directoryHint: .isDirectory)
            guard FileManager.default.fileExists(atPath: examples.path) else { return nil }
            if !includingPending, FileManager.default.fileExists(atPath: training.appending(path: "job.json").path) { return nil }
            return examples
        }
    }

    // MARK: Caches

    /// What Clear caches empties: the app's Caches folder (Core AI's compiled models among them, rebuilt on the
    /// next render), diagnostics reports and the encoded examples of sounds without a paused run.
    var clearableCaches: [URL] { [caches, diagnostics] + trainingExamples(includingPending: false) }

    /// Keeps the caches within `limit`, oldest first. Returns the bytes freed.
    @discardableResult
    func trimCaches(to limit: Int64) -> Int64 {
        StorageMeter.trim(clearableCaches, to: limit)
    }

    // MARK: Leftovers

    /// Files nothing needs any more, apart from takes' files, which need the library (see `HistoryService.orphans`):
    /// unfinished work from ended sessions, half-finished deletes, and training checkpoints and staged versions no
    /// paused run will resume from. Saved sound versions are never listed.
    func leftovers() -> [StorageLeftover] {
        let manager = FileManager.default
        func item(_ url: URL, _ reason: String) -> StorageLeftover {
            StorageLeftover(url: url, bytes: StorageMeter.allocatedSize(of: url), reason: reason)
        }
        var found = TemporaryWork.leftovers(in: temporary).map { item($0, "Unfinished work") }
        for root in [recordings, sounds, mixes] {
            for child in (try? manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? [] {
                let name = child.lastPathComponent
                if name.hasPrefix(".deleting-") || name.hasPrefix(".removed-") { found.append(item(child, "Half-finished delete")) }
            }
        }
        for sound in soundFolders {
            let adapter = sound.appending(path: "Adapter", directoryHint: .isDirectory)
            let training = adapter.appending(path: "Training", directoryHint: .isDirectory)
            // A paused run resumes from its newest checkpoint, so that one stays.
            let pending = (try? Data(contentsOf: training.appending(path: "job.json")))
                .flatMap { try? JSONDecoder().decode(SoundTrainingWorkspace.Job.self, from: $0) }
            let keep = pending.map { "\($0.id.uuidString)-\($0.completedSteps).safetensors" }
            let checkpoints = training.appending(path: "Checkpoints", directoryHint: .isDirectory)
            for file in (try? manager.contentsOfDirectory(at: checkpoints, includingPropertiesForKeys: nil)) ?? []
            where file.pathExtension == "safetensors" && file.lastPathComponent != keep {
                found.append(item(file, "Checkpoint no run needs"))
            }
            for file in (try? manager.contentsOfDirectory(at: training, includingPropertiesForKeys: nil)) ?? []
            where file.pathExtension == "safetensors" && file.lastPathComponent.hasPrefix("publish-") {
                found.append(item(file, "Staged version copy"))
            }
        }
        return found
    }
}

/// The Storage settings' state: the musician's format choices, what each kind uses, and the clean-up actions.
@MainActor
@Observable
final class StorageCenter {
    enum Activity: Equatable {
        case measuring, findingLeftovers, removingLeftovers, clearingCaches
    }

    let locations: StorageLocations
    @ObservationIgnored private let defaults: UserDefaults

    var preferences: StoragePreferences {
        didSet {
            guard preferences != oldValue else { return }
            preferences.save(to: defaults)
            if preferences.cacheLimit < oldValue.cacheLimit { trimCaches() }
        }
    }

    private(set) var usage: [StorageUsage] = []
    private(set) var activity: Activity?
    /// What the last action did, in a sentence.
    private(set) var report: String?

    init(locations: StorageLocations, defaults: UserDefaults) {
        self.locations = locations
        self.defaults = defaults
        preferences = StoragePreferences(defaults: defaults)
        StoragePreferences.use(defaults)
    }

    /// The musician's own files and models, apart.
    var made: [StorageUsage] { usage.filter { !$0.kind.isModel } }
    var models: [StorageUsage] { usage.filter(\.kind.isModel) }
    func bytes(_ kind: StorageKind) -> Int64 { usage.first { $0.kind == kind }?.bytes ?? 0 }

    func measure() async {
        guard activity == nil else { return }
        activity = .measuring
        defer { activity = nil }
        let locations = self.locations
        usage = await Task.detached(priority: .utility) { locations.measure() }.value
    }

    /// Everything Remove leftovers would delete. Nothing is removed.
    func findLeftovers(context: ModelContext?) async -> [StorageLeftover] {
        guard activity == nil else { return [] }
        activity = .findingLeftovers
        defer { activity = nil }
        let locations = self.locations
        var found = await Task.detached(priority: .utility) { locations.leftovers() }.value
        if let context { found += (try? await HistoryService(context: context).orphans(in: locations.generated)) ?? [] }
        return found.sorted { $0.bytes > $1.bytes }
    }

    func remove(_ leftovers: [StorageLeftover]) async {
        guard activity == nil, !leftovers.isEmpty else { return }
        activity = .removingLeftovers
        let result = await Task.detached(priority: .utility) { StorageMeter.remove(leftovers) }.value
        activity = nil
        report = "Removed \(result.count) \(result.count == 1 ? "item" : "items"), \(StorageMeter.format(result.bytes)) freed."
        await measure()
    }

    func clearCaches() async {
        guard activity == nil else { return }
        activity = .clearingCaches
        let folders = locations.clearableCaches
        let freed = await Task.detached(priority: .utility) { StorageMeter.empty(folders) }.value
        URLCache.shared.removeAllCachedResponses()
        TakeCoverImages.shared.removeAll()
        activity = nil
        report = "Caches cleared, \(StorageMeter.format(freed)) freed."
        await measure()
    }

    /// At launch: sweeps unfinished work from ended sessions and keeps the caches within their limit.
    func maintainAtLaunch() {
        let locations = self.locations
        let limit = preferences.cacheLimit
        Task.detached(priority: .background) {
            TemporaryWork.sweep(in: locations.temporary)
            locations.trimCaches(to: limit)
        }
    }

    /// At quit: this session's own unfinished work goes too.
    func cleanUpAtQuit() {
        TemporaryWork.sweep(in: locations.temporary, includingOwn: true)
    }

    private func trimCaches() {
        let locations = self.locations
        let limit = preferences.cacheLimit
        Task.detached(priority: .utility) { locations.trimCaches(to: limit) }
    }
}
