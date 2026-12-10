import Foundation
import Observation
import Synchronization

/// Sound sync for the UI: one per app, created at launch and put in the environment.
///
/// Sync is off by default and is a per-device choice (`isEnabled`, stored in this device's defaults). Everything the
/// UI shows comes from `status`, `items`, `sounds`, `cloud` and `arrivals`; everything it can ask for is a method
/// here. Views that list sounds reload when `libraryRevision` changes, which happens when a change from iCloud lands.
///
/// Entry points for the UI:
/// - `setEnabled(_:)`: the one switch. Off stops syncing and keeps every local file.
/// - `setKeepOnThisDevice(_:sound:)`: "Keep only on this Mac/iPhone/iPad" for one sound.
/// - `download(_:in:)` and `evict(_:in:)`: fetch a recording or version now, or remove it from this device while
///   it stays in iCloud.
/// - `itemState(_:)`, `soundState(_:)`: where a file or sound is.
/// - `arrivals`, `consumeArrival(_:)`: versions from another device, to animate once.
/// - `useCurrentAccount()`: after `.unavailable(.accountChanged)`, start syncing with the account now signed in.
/// - `importVersion(from:into:)`: add an exported version file, into a sound or as a new one (iPhone and iPad).
/// - `refresh()`: sync now, as "Try again" does. Coalesced: one runs, and at most one more waits behind it.
/// - `refreshIfStale()`: when the app comes forward. Also throttled, so it is cheap to call on every activation.
/// - `fetchForPush()`: from a remote-notification handler. Fetches only, within the background time limit.
@MainActor
@Observable
final class SoundSync {
    static let enabledKey = "sync.sounds.enabled"

    private(set) var isEnabled: Bool
    private(set) var status: SoundSyncStatus = .off
    /// Each recording's and version's state, by its ID.
    private(set) var items: [UUID: SoundSyncItemState] = [:]
    private(set) var sounds: [UUID: SoundSyncSoundState] = [:]
    private(set) var cloud = SoundSyncCloudSummary()
    private(set) var arrivals: [SoundSyncArrival] = []
    private(set) var libraryRevision = 0
    /// Whether this build can use iCloud at all. False in `swift build` binaries and unsigned builds.
    let isAvailableInThisBuild: Bool

    let store: SoundLibraryStore
    @ObservationIgnored private let engine: SoundSyncEngine
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private var listener: Task<Void, Never>?
    @ObservationIgnored private var started = false
    /// The latest request handed to the engine, so `settle()` can wait for it.
    @ObservationIgnored private var lastCommand: Task<Void, Never>?
    /// The refresh running, if any, and whether another was asked for meanwhile: they collapse into one more.
    @ObservationIgnored private var refreshing: Task<Void, Never>?
    @ObservationIgnored private var refreshAgain = false
    @ObservationIgnored private var lastRefresh: Date?
    /// Arrivals the UI has animated, so a snapshot made before the engine heard of it can't bring one back.
    @ObservationIgnored private var consumedArrivals: Set<UUID> = []
    @ObservationIgnored private let now: @Sendable () -> Date

    /// The least time between two refreshes. `CKSyncEngine` also syncs by itself on pushes and on its own schedule,
    /// so coming forward often needs no more than this.
    static let refreshInterval: TimeInterval = 60
    /// How long a push may keep the app busy in the background, well inside the system's limit of about 30 seconds.
    static let pushTimeLimit: Duration = .seconds(20)

    /// `makeTransport` is nil when the build can't use iCloud; the engine then never touches CloudKit.
    init(store: SoundLibraryStore, folder: URL, policy: SoundSyncEngine.DownloadPolicy, defaults: UserDefaults,
         makeTransport: (@Sendable () -> any SoundSyncTransport)?, now: @escaping @Sendable () -> Date = { Date() }) {
        self.store = store
        self.defaults = defaults
        self.now = now
        isEnabled = defaults.bool(forKey: Self.enabledKey)
        isAvailableInThisBuild = makeTransport != nil
        var configuration = SoundSyncEngine.Configuration(folder: folder, policy: policy)
        configuration.now = now
        engine = SoundSyncEngine(store: store, configuration: configuration, makeTransport: makeTransport)
    }

    /// The app's sync: CloudKit when this build is entitled to it, otherwise a sync that reports
    /// "not available in this build". Macs download everything; iPhone and iPad download on demand.
    static func standard(store: SoundLibraryStore, defaults: UserDefaults = .standard,
                         folder: URL = FileUtilities.appSupportDirectory.appendingPathComponent("Sync/Sounds", isDirectory: true),
                         policy chosen: SoundSyncEngine.DownloadPolicy? = nil) -> SoundSync {
        #if os(macOS)
        let policy = chosen ?? .everything
        #else
        let policy = chosen ?? .activeVersions
        #endif
        let entitled = !FileUtilities.isRunningTests && CloudEntitlement.hasCloudKit(container: CloudKitSoundTransport.containerIdentifier)
        var makeTransport: (@Sendable () -> any SoundSyncTransport)?
        if entitled { makeTransport = { @Sendable () -> any SoundSyncTransport in CloudKitSoundTransport() } }
        return SoundSync(store: store, folder: folder, policy: policy, defaults: defaults, makeTransport: makeTransport)
    }

    /// Start following the library and, if sync is on, sync. Call once at launch.
    func start() {
        guard !started else { return }
        started = true
        SoundSyncLog.info("Sound sync is \(isEnabled ? "on" : "off"); iCloud is \(isAvailableInThisBuild ? "" : "not ")available in this build.")
        let engine = engine
        listener = Task { [weak self] in
            for await snapshot in engine.snapshots {
                self?.apply(snapshot)
            }
        }
        let enabled = isEnabled
        // The launch sync counts as a refresh: becoming active right after it needs no other.
        if enabled { lastRefresh = now() }
        command { await engine.activate(enabled: enabled) }
    }

    func setEnabled(_ on: Bool) {
        guard on != isEnabled else { return }
        isEnabled = on
        defaults.set(on, forKey: Self.enabledKey)
        let engine = engine
        command { await engine.setEnabled(on) }
    }

    /// Sync now. While a sync runs, any number of further requests collapse into one that runs after it, so a
    /// change made during a sync is never missed and repeated requests never pile up.
    func refresh() {
        guard isEnabled else { return }
        if refreshing != nil {
            refreshAgain = true
            return
        }
        lastRefresh = now()
        refreshAgain = false
        let engine = engine
        let task = command { await engine.syncNow() }
        refreshing = task
        Task { [weak self] in
            await task.value
            guard let self else { return }
            refreshing = nil
            if refreshAgain { refresh() }
        }
    }

    /// Sync because the app came forward or became active, unless a sync is running or started less than
    /// `refreshInterval` ago. `CKSyncEngine` follows pushes by itself, so this only catches up after a long absence.
    func refreshIfStale() {
        guard isEnabled, refreshing == nil else { return }
        if let lastRefresh, now().timeIntervalSince(lastRefresh) < Self.refreshInterval { return }
        refresh()
    }

    /// Fetch what other devices changed, for a remote notification, and send nothing. iPhone and iPad leave
    /// downloads for when the app comes forward. Returns nil if it didn't finish within `limit` (the fetch carries
    /// on while the system allows), otherwise whether anything changed.
    func fetchForPush(limit: Duration = SoundSync.pushTimeLimit) async -> Bool? {
        guard isEnabled else { return false }
        let engine = engine
        #if os(macOS)
        let holdDownloads = false
        #else
        let holdDownloads = true
        #endif
        let outcome = Mutex<CheckedContinuation<Bool?, Never>?>(nil)
        @Sendable func finish(_ value: Bool?) {
            outcome.withLock { continuation in
                continuation?.resume(returning: value)
                continuation = nil
            }
        }
        return await withCheckedContinuation { continuation in
            outcome.withLock { $0 = continuation }
            Task { finish(await engine.fetchNow(holdDownloads: holdDownloads)) }
            Task {
                try? await Task.sleep(for: limit)
                finish(nil)
            }
        }
    }

    /// Fetch and send now and wait for that, without waiting for downloads.
    func syncNow() async {
        guard isEnabled else { return }
        let engine = engine
        command { await engine.syncNow() }
        await lastCommand?.value
    }

    func setKeepOnThisDevice(_ keep: Bool, sound: UUID) async throws {
        try await engine.setKeepOnThisDevice(keep, sound: sound)
    }

    func download(_ item: UUID, in sound: UUID) async throws {
        try await engine.requestDownload(item, in: sound)
    }

    func evict(_ item: UUID, in sound: UUID) async throws {
        try await engine.evict(item, in: sound)
    }

    func useCurrentAccount() async {
        await engine.useCurrentAccount()
    }

    func itemState(_ id: UUID) -> SoundSyncItemState? { items[id] }

    func diagnostics() async -> SoundSyncDiagnostics { await engine.diagnostics() }
    func soundState(_ id: UUID) -> SoundSyncSoundState { sounds[id] ?? SoundSyncSoundState() }

    func consumeArrival(_ id: UUID) {
        consumedArrivals.insert(id)
        arrivals.removeAll { $0.id == id }
        let engine = engine
        Task { await engine.consumeArrival(id) }
    }

    /// Add an exported version file (the Mac's "Export version…" format). With no sound it becomes a new one.
    @discardableResult
    func importVersion(from url: URL, into sound: UUID?) async throws -> SoundVersion {
        if let sound { return try await store.importVersion(from: url, into: sound) }
        return try await store.importVersionAsNewSound(from: url).version
    }

    /// Wait for sync's queued work and downloads. For tests and previews.
    func settle() async {
        await lastCommand?.value
        await engine.settle()
        apply(await engine.snapshot())
    }

    func shutdown() {
        listener?.cancel()
        let engine = engine
        Task { await engine.shutdown() }
    }

    /// Run engine requests in the order the UI made them.
    @discardableResult
    private func command(_ work: @escaping @Sendable () async -> Void) -> Task<Void, Never> {
        let previous = lastCommand
        let task = Task {
            await previous?.value
            await work()
        }
        lastCommand = task
        return task
    }

    /// Take the engine's latest snapshot. Internal for tests.
    func apply(_ snapshot: SoundSyncSnapshot) {
        if status != snapshot.status { status = snapshot.status }
        if items != snapshot.items { items = snapshot.items }
        if sounds != snapshot.sounds { sounds = snapshot.sounds }
        if cloud != snapshot.cloud { cloud = snapshot.cloud }
        // The engine forgets an arrival once told; until then a snapshot may still carry one the UI has consumed.
        consumedArrivals.formIntersection(snapshot.arrivals.map(\.id))
        let fresh = snapshot.arrivals.filter { !consumedArrivals.contains($0.id) }
        if arrivals != fresh { arrivals = fresh }
        if libraryRevision != snapshot.revision { libraryRevision = snapshot.revision }
    }
}
