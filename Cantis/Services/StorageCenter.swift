import Foundation
import Observation

/// Where one app keeps what it makes, and how to measure and tidy it. The Mac's `StorageLocations` and the iPhone
/// and iPad's `MobileStorageLocations` adopt it.
protocol StorageInventory: Sendable {
    /// Each kind's size on disk. Slow on a large library: call it off the main thread.
    func measure() -> [StorageUsage]
    /// Files nothing needs any more, apart from any the app finds against its own library.
    func leftovers() -> [StorageLeftover]
    /// What Clear caches empties and the cache limit bounds.
    var clearableCaches: [URL] { get }
    /// The temporary folder scratch work goes in.
    var temporary: URL { get }
}

extension StorageInventory {
    /// Keeps the caches within `limit`, oldest first. Returns the bytes freed.
    @discardableResult
    func trimCaches(to limit: Int64) -> Int64 {
        StorageMeter.trim(clearableCaches, to: limit)
    }
}

/// The Storage settings' state: the musician's format choices, what each kind uses, and the clean-up actions.
@MainActor
@Observable
final class StorageCenter {
    enum Activity: Equatable {
        case measuring, findingLeftovers, removingLeftovers, clearingCaches
    }

    let locations: any StorageInventory
    @ObservationIgnored private let defaults: UserDefaults

    var preferences: StoragePreferences {
        didSet {
            guard preferences != oldValue else { return }
            preferences.save(to: defaults)
            if preferences.cacheLimit < oldValue.cacheLimit { trimCaches() }
        }
    }

    /// Takes' files no take refers to, found against the track library. The app sets this once its library is open.
    @ObservationIgnored var takeOrphans: (@MainActor () async -> [StorageLeftover])?

    private(set) var usage: [StorageUsage] = []
    private(set) var activity: Activity?
    /// What the last action did, in a sentence.
    private(set) var report: String?

    init(locations: any StorageInventory, defaults: UserDefaults) {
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
    func findLeftovers() async -> [StorageLeftover] {
        guard activity == nil else { return [] }
        activity = .findingLeftovers
        defer { activity = nil }
        let locations = self.locations
        var found = await Task.detached(priority: .utility) { locations.leftovers() }.value
        if let takeOrphans { found += await takeOrphans() }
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
