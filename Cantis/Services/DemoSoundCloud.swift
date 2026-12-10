#if DEBUG
import Foundation

/// A Debug-only, in-memory stand-in for the musician's private iCloud database, so the Sounds page's iCloud states
/// can be seen in an isolated home without an iCloud account. The real `SoundSync` and `SoundSyncEngine` run against
/// it through the ordinary `SoundSyncTransport` seam; nothing about the states is faked. It never exists in Release.
///
/// It keeps what the engine relies on, as `CantisTests/Helpers/FakeSoundCloud.swift` does for the tests: change tags
/// (a stale save is a conflict carrying the server's record), a change feed of the library zone, assets fetched one
/// at a time, an account that can switch, a storage quota and a delay before each send lands.
actor DemoSoundCloud {
    private struct Stored {
        var record: SoundSyncRecord
        var tag: Int
        var asset: Data?
    }

    private struct Database {
        var stored: [String: Stored] = [:]
        var feed: [String: (sequence: Int, deleted: Bool)] = [:]
        var sequence = 0
    }

    private var databases: [String: Database] = [:]
    private var nextTag = 0
    private(set) var account: String?
    private var quota: Int64
    /// The largest file iCloud takes; larger ones are refused as too large.
    private let assetLimit: Int
    /// How long each send takes to land, so "sending" can be seen.
    private var sendDelay: Duration

    init(account: String? = "demo-account", quota: Int64 = .max, assetLimit: Int = .max, sendDelay: Duration = .seconds(1.5)) {
        self.account = account
        self.quota = quota
        self.assetLimit = assetLimit
        self.sendDelay = sendDelay
    }

    func signIn(_ user: String?) { account = user }
    func setSendDelay(_ delay: Duration) { sendDelay = delay }
    func setQuota(_ bytes: Int64) { quota = bytes }
    /// What the signed-in account's files take.
    var usedBytes: Int64 { database.stored.values.reduce(0) { $0 + Int64($1.asset?.count ?? 0) } }
    var delay: Duration { sendDelay }

    private var database: Database {
        get { databases[account ?? "", default: Database()] }
        set { databases[account ?? ""] = newValue }
    }

    private func present(_ value: Stored) -> SoundSyncRecord {
        var record = value.record
        record.systemFields = Data("tag:\(value.tag)".utf8)
        record.changeTag = String(value.tag)
        return record
    }

    private static func tag(of record: SoundSyncRecord) -> Int? {
        guard let data = record.systemFields, let text = String(data: data, encoding: .utf8), text.hasPrefix("tag:") else { return nil }
        return Int(text.dropFirst(4))
    }

    struct Outcome {
        var saved: [SoundSyncRecord] = []
        var deleted: [SoundSyncRecordID] = []
        var failedSaves: [SoundSyncSendFailure] = []
    }

    func apply(_ batch: SoundSyncBatch) -> Outcome {
        var outcome = Outcome()
        var db = database
        defer { database = db }
        for record in batch.saves {
            let name = record.id.name
            var asset: Data?
            if let url = record.asset {
                guard let data = try? Data(contentsOf: url) else {
                    outcome.failedSaves.append(.init(recordID: record.id, failure: .retryLater))
                    continue
                }
                asset = data
            }
            let incoming = Self.tag(of: record)
            if let existing = db.stored[name] {
                guard incoming == existing.tag else {
                    outcome.failedSaves.append(.init(recordID: record.id, failure: .conflict, serverRecord: present(existing)))
                    continue
                }
            } else if incoming != nil {
                outcome.failedSaves.append(.init(recordID: record.id, failure: .missingOnServer))
                continue
            }
            if let asset, asset.count > assetLimit {
                outcome.failedSaves.append(.init(recordID: record.id, failure: .tooLarge))
                continue
            }
            let used = db.stored.values.reduce(Int64(0)) { $0 + Int64($1.asset?.count ?? 0) }
            let previous = Int64(db.stored[name]?.asset?.count ?? 0)
            if let asset, used - previous + Int64(asset.count) > quota {
                outcome.failedSaves.append(.init(recordID: record.id, failure: .quotaExceeded))
                continue
            }
            var value = record
            value.asset = nil
            value.systemFields = nil
            value.changeTag = nil
            nextTag += 1
            db.sequence += 1
            db.stored[name] = Stored(record: value, tag: nextTag, asset: asset ?? db.stored[name]?.asset)
            db.feed[name] = (db.sequence, false)
            outcome.saved.append(present(db.stored[name]!))
        }
        for id in batch.deletes {
            if db.stored.removeValue(forKey: id.name) != nil {
                db.sequence += 1
                db.feed[id.name] = (db.sequence, true)
            }
            outcome.deleted.append(id)
        }
        return outcome
    }

    func changes(since token: Int) -> (modified: [SoundSyncRecord], deleted: [SoundSyncRecordID], token: Int) {
        var modified: [SoundSyncRecord] = []
        var deleted: [SoundSyncRecordID] = []
        let db = database
        for (name, change) in db.feed.sorted(by: { $0.value.sequence < $1.value.sequence }) where change.sequence > token {
            guard let id = SoundSyncRecordID(name: name), id.zone == .library else { continue }
            if change.deleted { deleted.append(id) } else if let value = db.stored[name] { modified.append(present(value)) }
        }
        return (modified, deleted, db.sequence)
    }

    func record(_ id: SoundSyncRecordID) -> SoundSyncRecord? { database.stored[id.name].map(present) }

    func file(_ id: SoundSyncRecordID) -> (record: SoundSyncRecord, data: Data)? {
        guard let value = database.stored[id.name], let data = value.asset else { return nil }
        return (present(value), data)
    }
}

/// One device's connection to `DemoSoundCloud`, with the `CKSyncEngine` behaviour the engine relies on: it keeps the
/// pending list in its state, asks for each batch, drops changes that failed for good, and reports account changes
/// when it next talks to the cloud.
actor DemoSoundTransport: SoundSyncTransport {
    private struct SavedState: Codable {
        var pending: [SoundSyncPendingChange]
        var token: Int
        var user: String?
    }

    let cloud: DemoSoundCloud
    private var pending: [SoundSyncPendingChange] = []
    private var token = 0
    private var user: String?
    private weak var delegate: (any SoundSyncTransportDelegate)?
    private var started = false
    private var stateChanged = false

    init(cloud: DemoSoundCloud) { self.cloud = cloud }

    func account() async -> SoundSyncAccount {
        guard let user = await cloud.account else { return .unavailable(.notSignedIn) }
        return .available(user: user)
    }

    func start(state: Data?, delegate: any SoundSyncTransportDelegate) async {
        if let state, let saved = try? JSONDecoder().decode(SavedState.self, from: state) {
            pending = saved.pending
            token = saved.token
            user = saved.user
        } else {
            pending = []
            token = 0
            user = await cloud.account
        }
        self.delegate = delegate
        started = true
    }

    func stop() async { started = false }

    func add(_ changes: [SoundSyncPendingChange]) async {
        for change in changes where !pending.contains(change) { pending.append(change) }
        stateChanged = true
        scheduleSend()
    }

    private var sending = false
    private var sendAgain = false
    private var scheduled: Task<Void, Never>?

    /// `CKSyncEngine` sends new changes on its own shortly after they're added; so does the stand-in.
    private func scheduleSend() {
        guard started, scheduled == nil else { return }
        scheduled = Task {
            try? await Task.sleep(for: .seconds(1))
            scheduled = nil
            try? await sendChanges()
        }
    }

    func remove(_ changes: [SoundSyncPendingChange]) async {
        pending.removeAll { changes.contains($0) }
        stateChanged = true
    }

    func pendingChanges() async -> [SoundSyncPendingChange] { pending }

    private func emitState() async {
        guard stateChanged, let delegate else { return }
        stateChanged = false
        let state = SavedState(pending: pending, token: token, user: user)
        if let data = try? JSONEncoder().encode(state) { await delegate.handle(.state(data)) }
    }

    private func checkAccount() async throws {
        let current = await cloud.account
        guard current != user, let delegate else {
            if current == nil { throw SoundSyncFailure.notSignedIn }
            return
        }
        let previous = user
        user = current
        token = 0
        stateChanged = true
        switch (previous, current) {
        case (_, nil): await delegate.handle(.account(.signedOut))
        case (nil, let now?): await delegate.handle(.account(.signedIn(user: now)))
        case (_?, let now?): await delegate.handle(.account(.switched(to: now)))
        }
        if current == nil { throw SoundSyncFailure.notSignedIn }
    }

    func sendChanges() async throws {
        // One send at a time; a request during a send goes again when it ends.
        guard !sending else { sendAgain = true; return }
        sending = true
        defer {
            sending = false
            if sendAgain, started { sendAgain = false; scheduleSend() }
        }
        await emitState()
        guard started else { return }
        try await checkAccount()
        guard started, let delegate else { return }
        await delegate.handle(.activity(.willSend))
        for _ in 0..<40 {
            guard started, !pending.isEmpty else { break }
            let before = pending
            let batch = await delegate.nextBatch(for: pending)
            guard !batch.isEmpty else { break }
            // The upload takes a while; stopping sync cuts it short and leaves the changes pending.
            let delay = await cloud.delay
            let deadline = ContinuousClock.now + delay
            while ContinuousClock.now < deadline, started { try? await Task.sleep(for: .milliseconds(100)) }
            guard started else { break }
            let outcome = await cloud.apply(batch)
            var done = Set(outcome.saved.map { SoundSyncPendingChange.save($0.id) })
            done.formUnion(outcome.deleted.map { SoundSyncPendingChange.delete($0) })
            for failure in outcome.failedSaves where !Self.isTransient(failure.failure) { done.insert(.save(failure.recordID)) }
            pending.removeAll { done.contains($0) }
            stateChanged = true
            await delegate.handle(.sent(saved: outcome.saved, deleted: outcome.deleted,
                                        failedSaves: outcome.failedSaves, failedDeletes: []))
            if pending == before && outcome.saved.isEmpty && outcome.deleted.isEmpty { break }
        }
        await delegate.handle(.activity(.didSend))
        await emitState()
    }

    private static func isTransient(_ failure: SoundSyncFailure) -> Bool {
        switch failure {
        case .network, .retryLater, .notSignedIn: true
        default: false
        }
    }

    func fetchChanges() async throws {
        await emitState()
        guard started else { return }
        try await checkAccount()
        guard started, let delegate else { return }
        await delegate.handle(.activity(.willFetch))
        let changes = await cloud.changes(since: token)
        token = changes.token
        stateChanged = true
        if !changes.modified.isEmpty || !changes.deleted.isEmpty {
            await delegate.handle(.fetched(modified: changes.modified, deleted: changes.deleted))
        }
        await delegate.handle(.activity(.didFetch))
        await emitState()
    }

    /// Every change already arrives through `fetchChanges`.
    func libraryChanges(since token: Data?) async throws -> SoundSyncLibraryChanges? { nil }

    func records(for ids: [SoundSyncRecordID]) async throws -> [SoundSyncRecord] {
        var found: [SoundSyncRecord] = []
        for id in ids { if let record = await cloud.record(id) { found.append(record) } }
        return found
    }

    func download(_ id: SoundSyncRecordID, into folder: URL, discretionary: Bool,
                  progress: @escaping @Sendable (Double) -> Void) async throws -> SoundSyncRecord {
        guard let file = await cloud.file(id) else { throw SoundSyncFailure.missingOnServer }
        // A short, visible transfer, as long as one send when a delay is set.
        let pause = max(Duration.milliseconds(150), await cloud.delay / 6)
        for step in 1...6 {
            try await Task.sleep(for: pause)
            progress(Double(step) / 6)
        }
        let url = folder.appendingPathComponent(id.name)
        try file.data.write(to: url)
        var record = file.record
        record.asset = url
        return record
    }
}

/// `--ui-demo-sync <state>` with `--ui-demo-sounds` (Debug only): the seeded Sounds page syncs with `DemoSoundCloud`
/// instead of iCloud, so each state can be looked at in an isolated home.
///
/// - `off`: sync off, as it first is, with the explanation of what turning it on does.
/// - `on`: on, sends the library and settles to up to date. Add `--ui-demo-train` to see a new version start sending.
/// - `sending`: on, with each send taking 40 seconds, so the shelf and list show files on their way.
/// - `arrival`: on; once up to date, another Mac adds "Version 4" (Detailed) to Tape keys and this Mac receives it.
/// - `full`: on, with no iCloud storage left: files stay on this Mac and the page offers storage settings.
/// - `account`: on; once up to date, another iCloud account signs in, and sync waits for the musician.
/// - `held`: as `account`, then the musician uses the new account: the seeded sounds stay on this Mac as the previous
///   account's, each offering to join this one.
/// - `deleted`: on; once up to date, this Mac presses a version with sync off while another Mac deletes Tape keys.
///   Sync on again, this Mac keeps Tape keys with that version, on this Mac only, and offers to send it again.
/// - `toolarge`: on, with iCloud refusing files over 1 MB: Tape keys' six-second take stays on this Mac.
/// - `signedout`: on, with no iCloud account signed in.
/// - `evicted`: on; once up to date, Tape keys' Detailed version leaves this Mac and stays in iCloud. With
///   `--ui-demo-draft-sound sft`, Compose's card offers to download it.
///
/// `--ui-demo-sync-delay <seconds>` sets how long each send takes (1.5 s, or 40 s for `sending`).
///
/// `--ui-demo-draft-sound <turbo|sft|base>` puts Tape keys in Compose's draft and chooses that model (Exploratory,
/// `base`, shows the not-tuned state); add `--ui-demo-tune` to then press its "Tune for" action. Without
/// `--ui-demo-sync` the demo's sync reports that iCloud isn't available in this build, as a `swift build` binary does.
@MainActor
enum DemoSync {
    enum Scenario: String {
        case off, on, sending, arrival, full, account, held, deleted, toolarge, signedout, evicted
    }

    private nonisolated static let otherSuite = "Cantis-Demo-Sounds-Other"

    static var scenario: Scenario? {
        guard DemoSounds.isEnabled else { return nil }
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--ui-demo-sync"), arguments.indices.contains(index + 1) else { return nil }
        return Scenario(rawValue: arguments[index + 1])
    }

    private static var cloud: DemoSoundCloud?

    /// The demo's sync with the stand-in cloud, or nil when no scenario was asked for.
    static func makeSync(store: SoundLibraryStore, folder: URL, defaults: UserDefaults) -> SoundSync? {
        guard let scenario else { return nil }
        let arguments = ProcessInfo.processInfo.arguments
        let delay = arguments.firstIndex(of: "--ui-demo-sync-delay").flatMap { arguments.indices.contains($0 + 1) ? Double(arguments[$0 + 1]) : nil }
        let send = Duration.seconds(delay ?? (scenario == .sending ? 40 : 1.5))
        let cloud: DemoSoundCloud
        switch scenario {
        case .full: cloud = DemoSoundCloud(quota: 0, sendDelay: send)
        case .signedout: cloud = DemoSoundCloud(account: nil, sendDelay: send)
        case .toolarge: cloud = DemoSoundCloud(assetLimit: 1_000_000, sendDelay: send)
        default: cloud = DemoSoundCloud(sendDelay: send)
        }
        self.cloud = cloud
        defaults.set(scenario != .off, forKey: SoundSync.enabledKey)
        return SoundSync(store: store, folder: folder, policy: .everything, defaults: defaults,
                         makeTransport: { DemoSoundTransport(cloud: cloud) })
    }

    /// What happens after launch: another device's version, or another account, once this Mac is up to date.
    static func drive(_ sync: SoundSync, store: SoundLibraryStore, engine: NativeInferenceEngine, settings: SettingsViewModel,
                      sidebar: SidebarViewModel) async {
        guard DemoSounds.isEnabled else { return }
        await putSoundInDraft(store: store, engine: engine, settings: settings, sidebar: sidebar)
        guard let scenario, let cloud else { return }
        report("scenario \(scenario.rawValue)")
        switch scenario {
        case .arrival:
            await sync.settle()
            report("this Mac settled: \(sync.status)")
            try? await Task.sleep(for: .seconds(2))
            await sendVersionFromAnotherMac(cloud: cloud, model: .sft)
            sync.refresh()
            await sync.settle()
            report("arrivals: \(sync.arrivals.map(\.name))")
        case .evicted:
            // A version in iCloud and not on this Mac: Tape keys' Detailed version, as if removed from this Mac.
            await sync.settle()
            if let project = try? await store.list().projects.first(where: { $0.name == "Tape keys" }),
               let version = project.activeVersion(for: .sft) {
                do {
                    try await sync.evict(version.id, in: project.id)
                    report("removed \(version.name) from this Mac")
                } catch { report("couldn't remove \(version.name) from this Mac: \(error.localizedDescription)") }
                // `--ui-demo-fetch`: then what the card's Download does.
                if ProcessInfo.processInfo.arguments.contains("--ui-demo-fetch") {
                    try? await Task.sleep(for: .seconds(3))
                    try? await sync.download(version.id, in: project.id)
                }
            }
            await sync.settle()
            report("evicted, item state \(sync.items.values.filter { if case .inCloudOnly = $0 { true } else { false } }.count) in iCloud only")
        case .account, .held:
            await sync.settle()
            try? await Task.sleep(for: .seconds(2))
            await cloud.signIn("another-account")
            sync.refresh()
            await sync.settle()
            report("status: \(sync.status)")
            if scenario == .held {
                try? await Task.sleep(for: .seconds(2))
                await sync.useCurrentAccount()
                await sync.settle()
                report("held: \(sync.sounds.values.filter(\.fromAnotherAccount).count) sounds, status \(sync.status)")
            }
        case .deleted:
            // This Mac presses a version with sync off, so iCloud never gets it, while another Mac deletes the sound.
            await sync.settle()
            sync.setEnabled(false)
            await sync.settle()
            await pressUnsentVersion(store: store)
            await deleteFromAnotherMac("Tape keys", cloud: cloud)
            try? await Task.sleep(for: .seconds(1))
            sync.setEnabled(true)
            await sync.settle()
            report("kept after delete elsewhere: \(sync.sounds.values.filter(\.keptAfterDeleteElsewhere).count), status \(sync.status)")
        default:
            break
        }
    }

    private static func putSoundInDraft(store: SoundLibraryStore, engine: NativeInferenceEngine, settings: SettingsViewModel,
                                        sidebar: SidebarViewModel) async {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--ui-demo-draft-sound"), arguments.indices.contains(index + 1),
              let model = DiTVariant(rawValue: arguments[index + 1]),
              let project = try? await store.list().projects.first(where: { $0.name == "Tape keys" }) else { return }
        _ = settings.selectModel(model, engine: engine)
        try? engine.selectSound(SoundSelection(project: project, chosen: project.activeVersionID) { store.versionURL($0, in: project.id) })
        sidebar.selectedSection = .generate
        // `--ui-demo-tune`: then what the draft card's "Tune for" does, once.
        if arguments.contains("--ui-demo-tune") {
            try? await Task.sleep(for: .seconds(2.5))
            sidebar.tune(project.id, for: model)
        }
    }

    /// A new Fast version of Tape keys, pressed on this Mac.
    private static func pressUnsentVersion(store: SoundLibraryStore) async {
        guard let project = try? await store.list().projects.first(where: { $0.name == "Tape keys" }) else { return }
        let id = UUID()
        do {
            try DemoSounds.writeVersionFile(to: store.versionURL(id, in: project.id), name: "", model: .turbo, steps: 120)
            try await store.commitVersion(SoundVersion(id: id, name: "", createdAt: .now, steps: 120, learningRate: 1e-4, rank: 8,
                                                       alpha: 16, clips: [], origin: .trained, model: .turbo), to: project.id)
        } catch { report("couldn't press a version on this Mac: \(error.localizedDescription)") }
    }

    /// Another Mac with the same iCloud receives the library and deletes `name`.
    private static func deleteFromAnotherMac(_ name: String, cloud: DemoSoundCloud) async {
        let (store, other) = await anotherMac(cloud: cloud)
        defer { other.shutdown() }
        guard let project = try? await store.list().projects.first(where: { $0.name == name }) else {
            report("the other Mac didn't receive \(name)")
            return
        }
        do { try await store.delete(project.id) } catch { report("the other Mac couldn't delete \(name)"); return }
        other.refresh()
        await other.syncNow()
        await other.settle()
        report("the other Mac deleted \(name), status \(other.status)")
    }

    /// Another Mac with the same iCloud, synced. Its library lives beside the demo's, and goes with it.
    private static func anotherMac(cloud: DemoSoundCloud) async -> (SoundLibraryStore, SoundSync) {
        let root = DemoSounds.root.deletingLastPathComponent()
            .appending(path: DemoSounds.root.lastPathComponent + "-other-mac", directoryHint: .isDirectory)
        let store = SoundLibraryStore(root: root.appending(path: "Sounds", directoryHint: .isDirectory))
        let defaults = UserDefaults(suiteName: otherSuite) ?? .standard
        defaults.removePersistentDomain(forName: otherSuite)
        defaults.set(true, forKey: SoundSync.enabledKey)
        await cloud.setSendDelay(.milliseconds(300))
        let other = SoundSync(store: store, folder: root.appending(path: "Sync", directoryHint: .isDirectory), policy: .everything,
                              defaults: defaults, makeTransport: { DemoSoundTransport(cloud: cloud) })
        other.start()
        await other.settle()
        return (store, other)
    }

    /// Another Mac with the same iCloud: it receives the library, tunes a new version of Tape keys for `model` and
    /// sends it.
    private static func sendVersionFromAnotherMac(cloud: DemoSoundCloud, model: DiTVariant) async {
        let (store, other) = await anotherMac(cloud: cloud)
        let received = (try? await store.list().projects) ?? []
        report("the other Mac received \(received.map(\.name)), status \(other.status)")
        guard let project = received.first(where: { $0.name == "Tape keys" }) else { return }
        let id = UUID()
        do {
            try FileManager.default.createDirectory(at: store.versionsDirectory(project.id), withIntermediateDirectories: true)
            try DemoSounds.writeVersionFile(to: store.versionURL(id, in: project.id), name: "", model: model, steps: 90)
            let version = SoundVersion(id: id, name: "", createdAt: .now, steps: 90, learningRate: 1e-4, rank: 8, alpha: 16,
                                       clips: [], origin: .trained, model: model)
            try await store.commitVersion(version, to: project.id)
        } catch {
            report("the other Mac couldn't press its version: \(error.localizedDescription)")
            return
        }
        // CKSyncEngine sends a local change on its own schedule; the stand-in sends when asked.
        await other.syncNow()
        await other.settle()
        report("the other Mac sent its version, status \(other.status)")
        other.shutdown()
    }

    /// One line on standard output per step, for whoever launched the demo.
    private static func report(_ line: String) {
        FileHandle.standardOutput.write(Data("DEMO SYNC \(line)\n".utf8))
    }

    /// The other Mac's settings.
    nonisolated static func cleanUp() {
        UserDefaults(suiteName: otherSuite)?.removePersistentDomain(forName: otherSuite)
        if let library = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask).first {
            try? FileManager.default.removeItem(at: library.appending(path: "Preferences/\(otherSuite).plist"))
        }
    }
}
#endif
