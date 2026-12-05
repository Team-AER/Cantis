import Foundation

/// Where the Mac app keeps each kind of thing it makes. A layout audit points every one of them at temporary
/// folders, so its Storage settings never read the musician's library.
struct StorageLocations: StorageInventory {
    var generated: URL
    var mixes: URL
    var recordings: URL
    var sounds: URL
    var models: URL
    var packs: URL
    /// The `Library/Caches` folder the app's caches are in. Only `cacheName`'s folders inside it are measured or cleared.
    var caches: URL
    var cacheName = AppCaches.name
    var diagnostics: URL
    var temporary: URL

    /// The app's own folders.
    static var standard: StorageLocations {
        let support = FileUtilities.appSupportDirectory
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory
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
            StorageUsage(kind: .caches, bytes: total(appCaches + [diagnostics] + examples)),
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

    /// The app's own Caches folder and Core AI's compiled models.
    private var appCaches: [URL] {
        [AppCaches.own(in: caches, named: cacheName)] + AppCaches.compiledModels(in: caches, named: cacheName)
    }

    /// What Clear caches empties: the app's Caches folder, Core AI's compiled models (rebuilt on the next render),
    /// diagnostics reports and the encoded examples of sounds without a paused run.
    var clearableCaches: [URL] { appCaches + [diagnostics] + trainingExamples(includingPending: false) }

    /// What the cache limit thins out, least recently used first: compiled models a model at a time, reports and
    /// examples a file at a time. URL loading bounds its own cache.
    var boundedCaches: [URL] {
        AppCaches.compiledModels(in: caches, named: cacheName) + [diagnostics] + trainingExamples(includingPending: false)
    }

    // MARK: Leftovers

    /// Files nothing needs any more, apart from takes' files, which need the library (see `HistoryService.orphans`):
    /// unfinished work from ended sessions, half-finished deletes, saves a crash interrupted, and training checkpoints
    /// and staged versions no run will resume from. Saved sound versions are never listed.
    func leftovers() -> [StorageLeftover] {
        let manager = FileManager.default
        func item(_ url: URL, _ reason: String) -> StorageLeftover {
            StorageLeftover(url: url, bytes: StorageMeter.allocatedSize(of: url), reason: reason)
        }
        var found = TemporaryWork.leftovers(in: temporary).map { item($0, "Unfinished work") }
        // Generated is swept against the track library, which lists its unfinished saves too.
        found += StorageMeter.unfinishedSaves(under: [recordings, sounds, mixes]).map { item($0, "Unfinished save") }
        for root in [recordings, sounds, mixes] {
            for child in (try? manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? [] {
                let name = child.lastPathComponent
                if name.hasPrefix(".deleting-") || name.hasPrefix(".removed-") { found.append(item(child, "Half-finished delete")) }
            }
        }
        for sound in soundFolders {
            let adapter = sound.appending(path: "Adapter", directoryHint: .isDirectory)
            let training = adapter.appending(path: "Training", directoryHint: .isDirectory)
            let pending = (try? Data(contentsOf: training.appending(path: "job.json")))
                .flatMap { try? JSONDecoder().decode(SoundTrainingWorkspace.Job.self, from: $0) }
            let checkpoints = training.appending(path: "Checkpoints", directoryHint: .isDirectory)
            for file in (try? manager.contentsOfDirectory(at: checkpoints, includingPropertiesForKeys: nil)) ?? []
            where file.pathExtension == "safetensors" && !Self.isNeeded(checkpoint: file.lastPathComponent, by: pending) {
                found.append(item(file, "Checkpoint no run needs"))
            }
            for file in (try? manager.contentsOfDirectory(at: training, includingPropertiesForKeys: nil)) ?? []
            where file.pathExtension == "safetensors" && file.lastPathComponent.hasPrefix("publish-") {
                found.append(item(file, "Staged version copy"))
            }
        }
        return found
    }

    /// A run resumes from the checkpoint its marker names. A running job saves its next checkpoint before the marker
    /// moves on to it, so the job's later steps are needed too; only its earlier ones, and every other job's, are not.
    static func isNeeded(checkpoint name: String, by job: SoundTrainingWorkspace.Job?) -> Bool {
        guard let job else { return false }
        let prefix = job.id.uuidString + "-"
        guard name.hasPrefix(prefix), name.hasSuffix(".safetensors"),
              let step = Int(name.dropFirst(prefix.count).dropLast(".safetensors".count)) else { return false }
        return step >= job.completedSteps
    }
}

