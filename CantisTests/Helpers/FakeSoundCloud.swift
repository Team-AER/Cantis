import Foundation
@testable import Cantis

/// An in-memory stand-in for the musician's private CloudKit database, shared by simulated devices.
///
/// It keeps what matters to the engine, and is deliberately strict where CloudKit is: per-record change tags (a save
/// must carry the tag the server has, or it is a conflict that returns the server's record; a save carrying a tag for
/// a record that's gone is "unknown item"), a change feed of the library zone, assets in the files zone fetched one
/// at a time, a request size limit (`limitExceeded`), accounts that can sign out or switch on each device, a storage
/// quota, and the musician deleting the app's data.
actor FakeSoundCloud {
    struct Stored {
        var record: SoundSyncRecord
        var tag: Int
        var asset: Data?
        var sequence: Int
    }

    /// One account's private database.
    struct Database {
        var stored: [String: Stored] = [:]
        /// The change feed: each record name with the sequence of its last change, and whether that was a delete.
        var feed: [String: (sequence: Int, deleted: Bool)] = [:]
        var sequence = 0
        var zonesExist = true
        /// Bumps each time the musician deletes the app's data, so each device hears of it once.
        var purges = 0
    }

    private var databases: [String: Database] = [:]
    private var nextTag = 0
    /// The account every device is signed in to, unless `signIn(_:device:)` set one for it alone.
    private(set) var account: String? = "account-A"
    private var deviceAccounts: [String: String?] = [:]
    var quotaBytes: Int64 = .max
    /// The most asset bytes one request may carry. A larger request fails with `limitExceeded` for every record in it.
    var requestLimitBytes: Int64 = .max
    /// Every record save and delete the server accepted, by device, for asserting who sent what.
    private(set) var accepted: [(device: String, change: SoundSyncPendingChange)] = []
    /// Every request a device made.
    private(set) var requests: [String] = []
    /// Requests refused whole as over `requestLimitBytes`.
    private(set) var refusedRequests = 0
    /// The device a transport call is made for. Calls are synchronous inside the actor, so this never interleaves.
    private var caller: String?

    func account(for device: String?) -> String? {
        if let device, let own = deviceAccounts[device] { return own }
        return account
    }

    private var database: Database {
        get { databases[account(for: caller) ?? "", default: Database()] }
        set { databases[account(for: caller) ?? ""] = newValue }
    }

    private func calling<T>(_ device: String?, _ body: () -> T) -> T {
        caller = device
        defer { caller = nil }
        return body()
    }

    /// The default account's database, for assertions. Pass `account` to look at another one.
    func stored(in account: String? = nil) -> [String: Stored] {
        databases[account ?? self.account ?? "", default: Database()].stored
    }
    var stored: [String: Stored] { stored() }
    var usedBytes: Int64 { database.stored.values.reduce(0) { $0 + Int64($1.asset?.count ?? 0) } }

    /// Sign every device in to `user` (nil signs out), or just `device`.
    func signIn(_ user: String?, device: String? = nil) {
        if let device { deviceAccounts[device] = .some(user) } else { account = user }
    }
    func setQuota(_ bytes: Int64) { quotaBytes = bytes }
    func setRequestLimit(_ bytes: Int64) { requestLimitBytes = bytes }
    func noteRequest(_ device: String, _ what: String) { requests.append("\(device):\(what)") }
    func requestCount(_ device: String) -> Int { requests.filter { $0.hasPrefix(device + ":") }.count }
    func requestCount(_ device: String, _ what: String) -> Int { requests.filter { $0 == "\(device):\(what)" }.count }
    func zonesExist(for device: String) -> Bool { calling(device) { database.zonesExist } }
    func purges(for device: String) -> Int { calling(device) { database.purges } }
    func recreateZones(for device: String) { calling(device) { database.zonesExist = true } }

    func record(_ id: SoundSyncRecordID, in account: String? = nil) -> SoundSyncRecord? {
        databases[account ?? self.account ?? "", default: Database()].stored[id.name].map(present)
    }
    func record(_ id: SoundSyncRecordID, for device: String) -> SoundSyncRecord? {
        calling(device) { database.stored[id.name].map(present) }
    }
    func names(of kind: SoundSyncRecordKind) -> [String] { stored.keys.filter { $0.hasPrefix(kind.prefix + "-") }.sorted() }
    func saves(by device: String, of id: SoundSyncRecordID) -> Int {
        accepted.filter { $0.device == device && $0.change == .save(id) }.count
    }
    func deletes(by device: String) -> [SoundSyncRecordID] {
        accepted.compactMap { $0.device == device ? ($0.change.isDelete ? $0.change.recordID : nil) : nil }
    }

    /// The musician deletes Cantis' data in iCloud settings.
    func purge() {
        var db = databases[account ?? "", default: Database()]
        db.stored = [:]
        db.feed = [:]
        db.zonesExist = false
        db.purges += 1
        databases[account ?? ""] = db
    }

    /// Lose a record without a delete in the feed, as a server-side reset might: the next save carrying its tag is
    /// answered "unknown item".
    func forget(_ id: SoundSyncRecordID) {
        databases[account ?? "", default: Database()].stored[id.name] = nil
    }

    /// Put a record on the server as another, unseen device would.
    func inject(_ record: SoundSyncRecord, asset: Data? = nil) {
        var value = record
        value.asset = nil
        nextTag += 1
        var db = databases[account ?? "", default: Database()]
        db.sequence += 1
        db.stored[record.id.name] = Stored(record: value, tag: nextTag, asset: asset, sequence: db.sequence)
        db.feed[record.id.name] = (db.sequence, false)
        databases[account ?? ""] = db
    }

    /// Damage a stored asset, as a malicious or broken client might.
    func corrupt(_ id: SoundSyncRecordID) {
        var db = databases[account ?? "", default: Database()]
        guard var value = db.stored[id.name], var data = value.asset, !data.isEmpty else { return }
        data[data.count / 2] ^= 0xFF
        value.asset = data
        db.stored[id.name] = value
        databases[account ?? ""] = db
    }

    private func present(_ value: Stored) -> SoundSyncRecord {
        var record = value.record
        record.systemFields = Self.systemFields(tag: value.tag)
        record.changeTag = String(value.tag)
        return record
    }

    static func systemFields(tag: Int) -> Data { Data("tag:\(tag)".utf8) }

    static func tag(of record: SoundSyncRecord) -> Int? {
        guard let data = record.systemFields, let text = String(data: data, encoding: .utf8), text.hasPrefix("tag:") else { return nil }
        return Int(text.dropFirst(4))
    }

    struct Outcome {
        var saved: [SoundSyncRecord] = []
        var deleted: [SoundSyncRecordID] = []
        var failedSaves: [SoundSyncSendFailure] = []
        var failedDeletes: [SoundSyncSendFailure] = []
    }

    func apply(_ batch: SoundSyncBatch, from device: String) -> Outcome {
        calling(device) { applyCalled(batch, from: device) }
    }

    private func applyCalled(_ batch: SoundSyncBatch, from device: String) -> Outcome {
        var outcome = Outcome()
        // A request over the limit is refused whole, as CloudKit does.
        let requestBytes = batch.saves.reduce(Int64(0)) { total, record in
            total + Int64((record.asset.flatMap { try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize }) ?? 0)
        }
        if requestBytes > requestLimitBytes {
            refusedRequests += 1
            outcome.failedSaves = batch.saves.map { .init(recordID: $0.id, failure: .limitExceeded) }
            outcome.failedDeletes = batch.deletes.map { .init(recordID: $0, failure: .limitExceeded) }
            return outcome
        }
        var db = database
        defer { database = db }
        for record in batch.saves {
            let name = record.id.name
            guard db.zonesExist else {
                outcome.failedSaves.append(.init(recordID: record.id, failure: .zoneMissing))
                continue
            }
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
            let used = db.stored.values.reduce(Int64(0)) { $0 + Int64($1.asset?.count ?? 0) }
            let previous = Int64(db.stored[name]?.asset?.count ?? 0)
            if let asset, used - previous + Int64(asset.count) > quotaBytes {
                outcome.failedSaves.append(.init(recordID: record.id, failure: .quotaExceeded))
                continue
            }
            var value = record
            value.asset = nil
            value.systemFields = nil
            value.changeTag = nil
            nextTag += 1
            db.sequence += 1
            db.stored[name] = Stored(record: value, tag: nextTag, asset: asset ?? db.stored[name]?.asset, sequence: db.sequence)
            db.feed[name] = (db.sequence, false)
            accepted.append((device, .save(record.id)))
            outcome.saved.append(present(db.stored[name]!))
        }
        for id in batch.deletes {
            if db.stored.removeValue(forKey: id.name) != nil {
                db.sequence += 1
                db.feed[id.name] = (db.sequence, true)
                accepted.append((device, .delete(id)))
            }
            outcome.deleted.append(id)
        }
        return outcome
    }

    /// Library-zone changes after `token` for `device`'s account, as their latest state, each with its sequence.
    func changes(since token: Int, for device: String) -> (changes: [(sequence: Int, record: SoundSyncRecord?, deleted: SoundSyncRecordID?)], token: Int) {
        calling(device) {
            let db = database
            var changes: [(sequence: Int, record: SoundSyncRecord?, deleted: SoundSyncRecordID?)] = []
            for (name, change) in db.feed.sorted(by: { $0.value.sequence < $1.value.sequence }) where change.sequence > token {
                guard let id = SoundSyncRecordID(name: name), id.zone == .library else { continue }
                if change.deleted { changes.append((change.sequence, nil, id)) }
                else if let value = db.stored[name] { changes.append((change.sequence, present(value), nil)) }
            }
            return (changes, db.sequence)
        }
    }

    func file(_ id: SoundSyncRecordID, for device: String) -> (record: SoundSyncRecord, data: Data)? {
        calling(device) {
            guard let value = database.stored[id.name], let data = value.asset else { return nil }
            return (present(value), data)
        }
    }
}

/// One simulated device's CloudKit connection, with the semantics of `CKSyncEngine` that the engine relies on:
/// it owns the pending list (persisted in its state), asks the delegate for each batch, drops changes that failed
/// for good and keeps those that failed for a moment, and recreates a missing zone. Like the real engine, work in
/// flight when it is stopped still reports its events, late.
actor FakeSoundTransport: SoundSyncTransport {
    struct SavedState: Codable {
        var pending: [SoundSyncPendingChange]
        var token: Int
        var user: String?
        var purges: Int
    }

    let cloud: FakeSoundCloud
    let device: String
    var online = true
    /// Fail the next download after reporting this fraction.
    var interruptNextDownload: Double?
    /// Apply the next batch on the server but lose the reply, as a dropped connection would.
    var loseNextReply = false
    /// Fetch nothing, as `CKSyncEngine` does when no push said the zone changed. Catch-up reads still see everything.
    var missesUnpushedChanges = false
    /// Deliver a fetch in events of at most this many changes, each followed by a state update.
    var fetchChunkSize = Int.max
    /// Run after the first chunk of the next fetch is delivered (and its state saved), before the rest.
    private var afterFirstChunk: (@Sendable () async -> Void)?
    /// Run after the next batch is built and before the server sees it.
    private var beforeNextApply: (@Sendable () async -> Void)?

    private var pending: [SoundSyncPendingChange] = []
    private var token = 0
    private var user: String?
    private var purgesSeen = 0
    private weak var delegate: (any SoundSyncTransportDelegate)?
    private var started = false
    private var stateChanged = false

    init(cloud: FakeSoundCloud, device: String) {
        self.cloud = cloud
        self.device = device
    }

    func setOnline(_ value: Bool) { online = value }
    func setMissesUnpushedChanges(_ value: Bool) { missesUnpushedChanges = value }
    func interruptDownload(at fraction: Double) { interruptNextDownload = fraction }
    func loseReply() { loseNextReply = true }
    func setFetchChunkSize(_ size: Int) { fetchChunkSize = size }
    func afterFirstFetchChunk(_ work: @escaping @Sendable () async -> Void) { afterFirstChunk = work }
    func beforeNextBatchReachesServer(_ work: @escaping @Sendable () async -> Void) { beforeNextApply = work }
    var isStarted: Bool { started }

    func account() async -> SoundSyncAccount {
        await cloud.noteRequest(device, "account")
        guard let user = await cloud.account(for: device) else { return .unavailable(.notSignedIn) }
        return .available(user: user)
    }

    func start(state: Data?, delegate: any SoundSyncTransportDelegate) async {
        if let state, let saved = try? JSONDecoder().decode(SavedState.self, from: state) {
            pending = saved.pending
            token = saved.token
            user = saved.user
            purgesSeen = saved.purges
        } else {
            pending = []
            token = 0
            user = await cloud.account(for: device)
            purgesSeen = await cloud.purges(for: device)
        }
        self.delegate = delegate
        started = true
    }

    func stop() async {
        started = false
    }

    func add(_ changes: [SoundSyncPendingChange]) async {
        for change in changes where !pending.contains(change) { pending.append(change) }
        stateChanged = true
    }

    func remove(_ changes: [SoundSyncPendingChange]) async {
        pending.removeAll { changes.contains($0) }
        stateChanged = true
    }

    func pendingChanges() async -> [SoundSyncPendingChange] { pending }

    /// Report the state, even after a stop: a stopped `CKSyncEngine` can still deliver a last state update.
    private func emitState(force: Bool = false) async {
        guard stateChanged || force, let delegate else { return }
        stateChanged = false
        let state = SavedState(pending: pending, token: token, user: user, purges: purgesSeen)
        if let data = try? JSONEncoder().encode(state) { await delegate.handle(.state(data)) }
    }

    /// Account changes are noticed when the device next talks to iCloud, as `CKSyncEngine` reports them.
    private func checkAccount() async throws {
        let current = await cloud.account(for: device)
        guard current != user, let delegate else {
            if current == nil { throw SoundSyncFailure.notSignedIn }
            return
        }
        let previous = user
        user = current
        token = 0
        purgesSeen = await cloud.purges(for: device)
        stateChanged = true
        switch (previous, current) {
        case (_, nil): await delegate.handle(.account(.signedOut))
        case (nil, let now?): await delegate.handle(.account(.signedIn(user: now)))
        case (_?, let now?): await delegate.handle(.account(.switched(to: now)))
        }
        if current == nil { throw SoundSyncFailure.notSignedIn }
    }

    func sendChanges() async throws {
        await emitState()
        guard started else { return }
        await cloud.noteRequest(device, "send")
        guard online else { throw SoundSyncFailure.network }
        try await checkAccount()
        guard started, let delegate else { return }
        await delegate.handle(.activity(.willSend))
        var lastFailed: Set<String>?
        for _ in 0..<60 {
            guard started, !pending.isEmpty else { break }
            let batch = await delegate.nextBatch(for: pending)
            guard !batch.isEmpty else { break }
            if let hook = beforeNextApply {
                beforeNextApply = nil
                await hook()
            }
            var outcome = await cloud.apply(batch, from: device)
            if loseNextReply {
                loseNextReply = false
                outcome = FakeSoundCloud.Outcome(
                    failedSaves: batch.saves.map { .init(recordID: $0.id, failure: .retryLater) },
                    failedDeletes: batch.deletes.map { .init(recordID: $0, failure: .retryLater) })
            }
            var done = Set(outcome.saved.map { SoundSyncPendingChange.save($0.id) })
            done.formUnion(outcome.deleted.map { SoundSyncPendingChange.delete($0) })
            for failure in outcome.failedSaves where !Self.isTransient(failure.failure) { done.insert(.save(failure.recordID)) }
            for failure in outcome.failedDeletes where !Self.isTransient(failure.failure) { done.insert(.delete(failure.recordID)) }
            pending.removeAll { done.contains($0) }
            if outcome.failedSaves.contains(where: { $0.failure == .zoneMissing }) { await cloud.recreateZones(for: device) }
            stateChanged = true
            await delegate.handle(.sent(saved: outcome.saved, deleted: outcome.deleted,
                                        failedSaves: outcome.failedSaves, failedDeletes: outcome.failedDeletes))
            // Like CKSyncEngine, stop for now when the same batch fails again with nothing done.
            if outcome.saved.isEmpty && outcome.deleted.isEmpty {
                let key = Set(batch.saves.map(\.id.name) + batch.deletes.map(\.name))
                if key == lastFailed { break }
                lastFailed = key
            } else {
                lastFailed = nil
            }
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
        await cloud.noteRequest(device, "fetch")
        guard online else { throw SoundSyncFailure.network }
        try await checkAccount()
        guard started, let delegate else { return }
        let purges = await cloud.purges(for: device)
        if purges > purgesSeen {
            purgesSeen = purges
            token = 0
            stateChanged = true
            await delegate.handle(.zoneRemoved(.library, .deleted))
            await delegate.handle(.zoneRemoved(.files, .deleted))
            guard started else { return }
        }
        await delegate.handle(.activity(.willFetch))
        if missesUnpushedChanges {
            await delegate.handle(.activity(.didFetch))
            return
        }
        let feed = await cloud.changes(since: token, for: device)
        // Once a fetch is in flight its events keep coming, even if the engine stops the transport meanwhile.
        var remaining = feed.changes[...]
        var first = true
        while !remaining.isEmpty {
            let chunk = remaining.prefix(fetchChunkSize)
            remaining = remaining.dropFirst(chunk.count)
            await delegate.handle(.fetched(modified: chunk.compactMap(\.record), deleted: chunk.compactMap(\.deleted)))
            token = chunk.last?.sequence ?? token
            stateChanged = true
            await emitState(force: true)
            if first, let hook = afterFirstChunk {
                first = false
                afterFirstChunk = nil
                await hook()
            }
            first = false
        }
        token = max(token, feed.token)
        stateChanged = true
        await delegate.handle(.activity(.didFetch))
        await emitState()
    }

    func libraryChanges(since token: Data?) async throws -> SoundSyncLibraryChanges? {
        guard online else { throw SoundSyncFailure.network }
        let since = token.flatMap { Int(String(decoding: $0, as: UTF8.self)) }
        let feed = await cloud.changes(since: since ?? 0, for: device)
        // Like CloudKit, a read without a token lists what is there and no deletions.
        return SoundSyncLibraryChanges(modified: feed.changes.compactMap(\.record),
                                       deleted: since == nil ? [] : feed.changes.compactMap(\.deleted),
                                       token: Data(String(feed.token).utf8))
    }

    func records(for ids: [SoundSyncRecordID]) async throws -> [SoundSyncRecord] {
        await cloud.noteRequest(device, "records")
        guard online else { throw SoundSyncFailure.network }
        var found: [SoundSyncRecord] = []
        for id in ids { if let record = await cloud.record(id, for: device) { found.append(record) } }
        return found
    }

    func download(_ id: SoundSyncRecordID, into folder: URL, discretionary: Bool,
                  progress: @escaping @Sendable (Double) -> Void) async throws -> SoundSyncRecord {
        await cloud.noteRequest(device, discretionary ? "download-auto" : "download")
        guard online else { throw SoundSyncFailure.network }
        guard let file = await cloud.file(id, for: device) else { throw SoundSyncFailure.missingOnServer }
        progress(0.25)
        if let fraction = interruptNextDownload {
            interruptNextDownload = nil
            progress(fraction)
            // A partial file left in staging, as an interrupted transfer would.
            try file.data.prefix(file.data.count / 2).write(to: folder.appendingPathComponent(id.name))
            throw SoundSyncFailure.network
        }
        let url = folder.appendingPathComponent(id.name)
        try file.data.write(to: url)
        progress(1)
        var record = file.record
        record.asset = url
        return record
    }
}
