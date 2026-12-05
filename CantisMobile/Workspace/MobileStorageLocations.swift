import Foundation

/// Where the iPhone and iPad app keeps what it makes: takes and their covers in `Documents/Renders/<id>/`, recordings
/// in Application Support's Library, Mix sessions beside them, and the model packs in Documents.
struct MobileStorageLocations: StorageInventory {
    var renders: URL
    var recordings: URL
    var mixes: URL
    var models: [URL]
    /// The `Library/Caches` folder. Only `cacheName`'s folders inside it are measured or cleared: the system and its
    /// frameworks keep their own caches there too.
    var caches: URL
    var cacheName = AppCaches.name
    var temporary: URL

    static var standard: MobileStorageLocations {
        MobileStorageLocations(renders: RenderMeasurement.renders,
                               recordings: URL.applicationSupportDirectory.appending(path: "Library/Recordings", directoryHint: .isDirectory),
                               mixes: FileUtilities.appSupportDirectory.appending(path: "Mixes", directoryHint: .isDirectory),
                               models: MobilePack.allCases.map { URL.documentsDirectory.appending(path: $0.rawValue, directoryHint: .isDirectory) },
                               caches: URL.cachesDirectory,
                               temporary: URL.temporaryDirectory)
    }

    /// The kinds this app makes. Sounds are trained on the Mac.
    static let kinds: [StorageKind] = [.takes, .covers, .mixes, .stems, .recordings, .caches, .models]

    func measure() -> [StorageUsage] {
        let takes = StorageMeter.allocatedSize(of: renders) { url in
            let name = url.lastPathComponent
            return !name.hasPrefix(".") && !TakeCoverFile.isCover(named: name) && name != "metrics.json"
        }
        let covers = StorageMeter.allocatedSize(of: renders) { TakeCoverFile.isCover(named: $0.lastPathComponent) }
        let stems = stemAssets().reduce(Int64(0)) { $0 + StorageMeter.allocatedSize(of: $1) }
        return [
            StorageUsage(kind: .takes, bytes: takes),
            StorageUsage(kind: .covers, bytes: covers),
            StorageUsage(kind: .mixes, bytes: max(0, StorageMeter.allocatedSize(of: mixes) - stems)),
            StorageUsage(kind: .stems, bytes: stems),
            StorageUsage(kind: .recordings, bytes: StorageMeter.allocatedSize(of: recordings)),
            StorageUsage(kind: .caches, bytes: clearableCaches.reduce(0) { $0 + StorageMeter.allocatedSize(of: $1) }),
            StorageUsage(kind: .models, bytes: models.reduce(0) { $0 + StorageMeter.allocatedSize(of: $1) }),
        ]
    }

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

    /// The app's own Caches folder and Core AI's compiled models.
    var clearableCaches: [URL] {
        [AppCaches.own(in: caches, named: cacheName)] + boundedCaches
    }

    /// Compiled models go a model at a time, least recently used first. URL loading bounds its own cache.
    var boundedCaches: [URL] { AppCaches.compiledModels(in: caches, named: cacheName) }

    /// Unfinished work from earlier sessions, half-finished deletes, saves a crash interrupted, and take folders
    /// whose report is gone, so nothing can show or play them.
    func leftovers() -> [StorageLeftover] {
        let manager = FileManager.default
        func item(_ url: URL, _ reason: String) -> StorageLeftover {
            StorageLeftover(url: url, bytes: StorageMeter.allocatedSize(of: url), reason: reason)
        }
        var found = TemporaryWork.leftovers(in: temporary).map { item($0, "Unfinished work") }
        found += StorageMeter.unfinishedSaves(under: [renders, recordings, mixes]).map { item($0, "Unfinished save") }
        for root in [renders, recordings, mixes] {
            for child in (try? manager.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? [] {
                let name = child.lastPathComponent
                if name.hasPrefix(".deleting-") || name.hasPrefix(".removed-") {
                    found.append(item(child, "Half-finished delete"))
                } else if root == renders, UUID(uuidString: name) != nil,
                          !manager.fileExists(atPath: child.appending(path: "metrics.json").path) {
                    found.append(item(child, "Take without its record"))
                }
            }
        }
        // An unfinished save inside a folder that goes whole is not listed twice.
        let folders = found.map { $0.url.standardizedFileURL.path + "/" }
        return found.filter { leftover in !folders.contains { leftover.url.standardizedFileURL.path.hasPrefix($0) } }
    }
}
