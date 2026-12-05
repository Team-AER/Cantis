import Foundation
import Observation

/// Where one app keeps what it makes, and how to measure and tidy it. The Mac's `StorageLocations` and the iPhone
/// and iPad's `MobileStorageLocations` adopt it.
protocol StorageInventory: Sendable {
    /// Each kind's size on disk. Slow on a large library: call it off the main thread.
    func measure() -> [StorageUsage]
    /// Files nothing needs any more, apart from any the app finds against its own library.
    func leftovers() -> [StorageLeftover]
    /// What Clear caches empties.
    var clearableCaches: [URL] { get }
    /// What the cache limit bounds: the clearable caches that can be thinned out an entry at a time.
    var boundedCaches: [URL] { get }
    /// The temporary folder scratch work goes in.
    var temporary: URL { get }
}

extension StorageInventory {
    /// Keeps the caches within `limit`, least recently used first. Returns the bytes freed.
    @discardableResult
    func trimCaches(to limit: Int64) -> Int64 {
        StorageMeter.trim(boundedCaches, to: limit)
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

    /// True while a render or a training run is writing files. The app sets this; reading it in a view's body follows
    /// the app's own observable state.
    @ObservationIgnored var workInProgress: (@MainActor () -> Bool)?

    /// The clean-up actions wait while a render or training runs: a take or checkpoint it is writing can look like a
    /// leftover, and a compiled model it is loading must stay.
    var isWorkRunning: Bool { workInProgress?() ?? false }

    private(set) var usage: [StorageUsage] = []
    /// What Clear caches would free now, as the last measurement found it.
    private(set) var clearableBytes: Int64 = 0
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

    /// Measures every kind. Cancelling (the settings closing, say) stops the walk and keeps the last figures.
    func measure() async {
        guard activity == nil else { return }
        activity = .measuring
        defer { activity = nil }
        let locations = self.locations
        let walk = Task.detached(priority: .utility) { () -> ([StorageUsage], Int64) in
            let usage = locations.measure()
            let clearable = locations.clearableCaches.reduce(Int64(0)) { $0 + StorageMeter.allocatedSize(of: $1) }
            return (usage, clearable)
        }
        let measured = await withTaskCancellationHandler { await walk.value } onCancel: { walk.cancel() }
        guard !Task.isCancelled else { return }
        (usage, clearableBytes) = measured
    }

    /// Measures what Clear caches would free now, for its confirmation.
    func measureClearable() async {
        let folders = locations.clearableCaches
        clearableBytes = await Task.detached(priority: .userInitiated) {
            folders.reduce(Int64(0)) { $0 + StorageMeter.allocatedSize(of: $1) }
        }.value
    }

    /// Everything Remove leftovers would delete. Nothing is removed.
    func findLeftovers() async -> [StorageLeftover] {
        guard activity == nil else { return [] }
        activity = .findingLeftovers
        defer { activity = nil }
        return await currentLeftovers().sorted { $0.bytes > $1.bytes }
    }

    private func currentLeftovers() async -> [StorageLeftover] {
        let locations = self.locations
        var found = await Task.detached(priority: .utility) { locations.leftovers() }.value
        if let takeOrphans { found += await takeOrphans() }
        return found
    }

    /// Removes those of `leftovers` that are still leftovers now: the list is looked for again first, so anything
    /// a take, a mix or a training run has claimed since it was shown stays.
    func remove(_ leftovers: [StorageLeftover]) async {
        guard activity == nil, !leftovers.isEmpty else { return }
        guard !isWorkRunning else {
            report = "Nothing removed while a render or training runs."
            return
        }
        activity = .removingLeftovers
        let still = Dictionary(await currentLeftovers().map { ($0.url, $0) }, uniquingKeysWith: { first, _ in first })
        let confirmed = leftovers.compactMap { still[$0.url] }
        let result = await Task.detached(priority: .utility) { StorageMeter.remove(confirmed) }.value
        activity = nil
        report = "Removed \(result.count) \(result.count == 1 ? "item" : "items"), \(StorageMeter.format(result.bytes)) freed."
        await measure()
    }

    func clearCaches() async {
        guard activity == nil, !isWorkRunning else { return }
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

    /// A lower limit applies at once unless a render or training runs; the next launch applies it then.
    private func trimCaches() {
        guard !isWorkRunning else { return }
        let locations = self.locations
        let limit = preferences.cacheLimit
        Task.detached(priority: .utility) { locations.trimCaches(to: limit) }
    }
}
