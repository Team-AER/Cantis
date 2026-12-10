import Foundation

/// Keeps the sound library in step with the musician's private iCloud database.
///
/// The library store stays the source of truth on each device. The engine compares each sound with what it last saw
/// on the server (`SoundSyncLedger`), queues saves and deletes on the transport, builds records when the transport
/// asks for them, and applies what other devices changed through the store's own staged commits.
///
/// Rules, in brief (docs/ARCHITECTURE.md has the full account):
/// - One record per sound, clip and version in the library zone; one record per file, holding it as an asset, in the
///   files zone. Files are immutable by UUID; the training workspace and caches are never synced.
/// - A record changed on only one side takes that side. When both changed it, the server's change tag says so (a
///   conflict on save, or a fetched change over a local edit not yet sent) and the two are merged field by field:
///   a field changed on one side takes it, a field changed on both takes the newer edit. A delete beats any
///   concurrent edit.
/// - Macs download every file. iPhone and iPad download each sound's active versions, and anything asked for.
/// - Work is serialized: local changes, events from the transport and the musician's requests run one at a time.
///   Calls to the transport that make it call back (send, fetch, download) are made outside that queue.
actor SoundSyncEngine: SoundSyncTransportDelegate {
    enum DownloadPolicy: Sendable {
        /// Every recording and version (Mac).
        case everything
        /// Each sound's active versions, plus whatever is asked for (iPhone and iPad).
        case activeVersions
    }

    struct Configuration: Sendable {
        /// The engine's own folder: the ledger, and staging for uploads and downloads.
        var folder: URL
        var policy: DownloadPolicy
        var now: @Sendable () -> Date = { Date() }
        var batchRecordLimit = 100
        /// Uploads per batch, in bytes. The first file of a batch always goes, whatever its size.
        var batchAssetBytes: Int64 = 48 * 1024 * 1024
        /// The largest recording or version file sync uploads. Larger ones stay on this device and say so.
        var maximumUploadBytes: Int64 = 250 * 1024 * 1024
        var maximumConcurrentDownloads = 2
        var tombstoneLifetime: TimeInterval = 60 * 24 * 60 * 60
        var deferredLifetime: TimeInterval = 30 * 24 * 60 * 60

        init(folder: URL, policy: DownloadPolicy) {
            self.folder = folder
            self.policy = policy
        }
    }

    let store: SoundLibraryStore
    let configuration: Configuration
    private let makeTransport: (@Sendable () -> any SoundSyncTransport)?
    private var transport: (any SoundSyncTransport)?
    private var ledger: SoundSyncLedger
    private var ledgerChanged = false

    private var enabled = false
    private var connected = false
    private var unavailable: SoundSyncUnavailable?
    private var fetching = false
    private var sending = false
    private var pendingCount = 0
    /// The batch size in use. iCloud answering "limit exceeded" halves it until the next connection.
    private var batchRecords: Int
    private var batchBytes: Int64
    /// A push woke the app: fetch, but leave downloads for when the musician brings it forward.
    private var downloadsHeld = false

    private struct Flight { var hash: String?; var editedAt: Date?; var bytes: Int64; var payload: Data? = nil; var edits: [String: Date]? = nil }
    private var inflight: [String: Flight] = [:]
    private var cache: [UUID: SoundSyncLocalSound] = [:]
    private var recoveries: Set<UUID> = []

    private struct Download { let sound: UUID; let kind: SoundSyncRecordKind; let task: Task<Void, Never> }
    private var downloads: [UUID: Download] = [:]
    private var downloadProgress: [UUID: (received: Int64, total: Int64)] = [:]
    private var downloadFailures: [UUID: SoundSyncItemFailure] = [:]
    private var sendFailures: [UUID: SoundSyncItemFailure] = [:]

    private var arrivals: [SoundSyncArrival] = []
    private var counters = SoundSyncDiagnostics()
    private var revision = 0
    private var lastPublished: SoundSyncSnapshot?
    private var lastProgressPublish = Date.distantPast

    private var tail: Task<Void, Never>?
    private var changeTask: Task<Void, Never>?
    private var changesSeen = 0
    private var changesHandled = 0

    nonisolated let snapshots: AsyncStream<SoundSyncSnapshot>
    private let snapshotContinuation: AsyncStream<SoundSyncSnapshot>.Continuation

    /// `makeTransport` is nil in a build without the iCloud entitlement: the engine then reports
    /// `.notInThisBuild` and never touches CloudKit.
    init(store: SoundLibraryStore, configuration: Configuration,
         makeTransport: (@Sendable () -> any SoundSyncTransport)?) {
        self.store = store
        self.configuration = configuration
        self.makeTransport = makeTransport
        batchRecords = configuration.batchRecordLimit
        batchBytes = configuration.batchAssetBytes
        ledger = SoundSyncLedger.load(from: configuration.folder)
        (snapshots, snapshotContinuation) = AsyncStream.makeStream(of: SoundSyncSnapshot.self, bufferingPolicy: .bufferingNewest(1))
    }

    // MARK: - Entry points

    /// Start following the library, and sync if `enabled`. Call once, at launch.
    func activate(enabled: Bool) async {
        if changeTask == nil {
            let stream = await store.changes()
            changeTask = Task { [weak self] in
                for await change in stream {
                    guard let self else { return }
                    await self.noteChangeSeen()
                    await self.serial { await $0.localChange(change) }
                }
            }
        }
        await serial { engine in
            engine.enabled = enabled
            // Item states are known while sync is off too: everything is on this device only.
            if let all = try? await engine.store.syncLookupAll() {
                for local in all.sounds { engine.cache[local.id] = local }
            }
        }
        if enabled { await syncNow() }
    }

    /// Turn sync on or off on this device. Off stops syncing and keeps every local file and what the ledger knows,
    /// so turning it on again carries on from there.
    func setEnabled(_ on: Bool) async {
        await serial { engine in
            engine.enabled = on
            if on {
                // Turning sync on again is the musician's answer to their iCloud data having been removed.
                if engine.ledger.hold == .iCloudDataRemoved { engine.ledger.hold = nil; engine.ledgerChanged = true }
            } else {
                await engine.disconnect()
                engine.unavailable = nil
            }
        }
        if on { await syncNow() }
    }

    /// Fetch and send now: at launch, when the app comes to the foreground and after a push.
    func syncNow() async {
        await quiesceLocalChanges()
        guard let transport = await serial({ engine -> (any SoundSyncTransport)? in
            engine.downloadsHeld = false
            return await engine.prepare()
        }) else { return }
        for round in 0..<2 {
            await serial { $0.fetching = true }
            do { try await transport.fetchChanges() } catch { await serial { $0.note(error) } }
            await serial { $0.fetching = false }
            if round == 0 {
                await catchUp(using: transport)
                await recover(using: transport)
            }
            await serial { $0.sending = true }
            do { try await transport.sendChanges() } catch { await serial { $0.note(error) } }
            await serial { $0.sending = false }
            // A save that found its record gone waits for a fetch to tell another device's delete from a lost record.
            guard await serial({ $0.connected && !$0.ledger.unconfirmed.isEmpty }) else { break }
        }
        await serial { engine in
            guard engine.connected else { return }
            engine.ledger.lastSync = engine.configuration.now()
            engine.ledgerChanged = true
            await engine.refreshPendingCount()
            engine.scheduleDownloads()
        }
    }

    /// Fetch only, for a push: apply what other devices changed and send nothing now. With `holdDownloads` (iPhone
    /// and iPad, woken in the background) files wait until the app comes forward. Returns whether anything landed.
    @discardableResult
    func fetchNow(holdDownloads: Bool) async -> Bool {
        await quiesceLocalChanges()
        let before = await serial { $0.revision }
        guard let transport = await serial({ engine -> (any SoundSyncTransport)? in
            if holdDownloads { engine.downloadsHeld = true }
            return await engine.prepare()
        }) else { return false }
        await serial { $0.fetching = true }
        do { try await transport.fetchChanges() } catch { await serial { $0.note(error) } }
        return await serial { engine in
            engine.fetching = false
            return engine.revision != before
        }
    }

    /// Keep a sound only on this device, or let it sync again. Keeping it removes it from iCloud, and other devices
    /// drop their copy; if this device lacks some of its files, they are downloaded first. Letting a sound sync also
    /// lets a sound from a previous account, or one kept after a delete elsewhere, go up to the current account.
    func setKeepOnThisDevice(_ keep: Bool, sound: UUID) async throws {
        try await serialThrowing { engine in
            if !keep, await engine.store.deviceState(sound).deletedElsewhere != nil {
                // Another device deleted this sound and remembers that: tell it this is a deliberate new upload.
                engine.ledger.recreated[sound] = engine.configuration.now()
            }
            try await engine.store.updateDeviceState(sound) { state in
                state.keepOnThisDevice = keep
                if !keep {
                    // Letting it sync is also the musician's answer for a sound from another account, or one kept
                    // here after another device deleted it (with every item kept with it).
                    state.heldForAccount = nil
                    if state.deletedElsewhere != nil { state.localOnlyItems = [] }
                    state.deletedElsewhere = nil
                }
            }
            if !keep {
                // Let the sound go up again as new records.
                engine.ledger.tombstones = engine.ledger.tombstones.filter { $0.value.sound != sound }
                for (name, _) in engine.ledger.entries(of: sound) { engine.ledger.records[name] = nil }
                engine.ledgerChanged = true
            }
            await engine.reconcile(engine.store.syncLookup(sound), id: sound)
        }.get()
    }

    /// Download a recording's or version's file to this device, now.
    func requestDownload(_ item: UUID, in sound: UUID) async throws {
        try await serialThrowing { engine in
            try await engine.store.requestFile(item, in: sound)
            engine.downloadFailures[item] = nil
            await engine.refresh(sound)
            engine.scheduleDownloads()
        }.get()
    }

    /// Remove a file from this device, keeping it in iCloud. Refused unless iCloud has it.
    func evict(_ item: UUID, in sound: UUID) async throws {
        try await serialThrowing { engine in
            // The store refuses unless the file is known to be in iCloud; with sync off it couldn't come back.
            guard engine.enabled else { throw SoundSyncFailure.permanent("Turn on iCloud sync to remove a file from this device.") }
            engine.downloads.removeValue(forKey: item)?.task.cancel()
            engine.downloadProgress[item] = nil
            try await engine.store.evictFile(item, in: sound)
            await engine.refresh(sound)
            engine.revision += 1
        }.get()
    }

    /// Sync with the iCloud account now signed in, after a switch. Sounds from the previous account stay on this
    /// device, held out of the new account (never deleted from either) until the musician lets each one sync. When
    /// the previous account signs in again later, its sounds rejoin it by themselves.
    func useCurrentAccount() async {
        await serial { engine in
            guard engine.ledger.hold == .accountChanged else { return }
            let previous = engine.ledger.account
            await engine.disconnect()
            if let all = try? await engine.store.syncLookupAll() {
                for local in all.sounds {
                    // Not "keep on this device": that would take the sound out of its own account when it came back.
                    _ = try? await engine.store.updateDeviceState(local.id) { state in
                        if state.heldForAccount == nil { state.heldForAccount = previous ?? "" }
                    }
                    _ = try? await engine.store.forgetCloudCopies(of: local.id)
                }
            }
            engine.ledger.resetServerKnowledge()
            engine.ledger.account = nil
            engine.ledger.hold = nil
            engine.ledgerChanged = true
            engine.unavailable = nil
            engine.cache = [:]
            engine.revision += 1
        }
        await syncNow()
    }

    func consumeArrival(_ id: UUID) async {
        await serial { $0.arrivals.removeAll { $0.id == id } }
    }

    func snapshot() async -> SoundSyncSnapshot { await serial { $0.makeSnapshot() } }

    /// What this launch has done and what the ledger knows, for diagnosing sync (the Debug sync check prints it).
    func diagnostics() async -> SoundSyncDiagnostics {
        await serial { engine in
            var value = engine.counters
            await engine.refreshPendingCount()
            value.pendingChanges = engine.pendingCount
            value.connected = engine.connected
            value.unavailable = engine.unavailable
            value.dirtyRecords = engine.ledger.records.values.filter(\.isDirty).count
            value.parked = engine.ledger.parked.count
            value.refused = engine.ledger.refused.count
            value.unconfirmed = engine.ledger.unconfirmed.count
            value.awaitingDelete = engine.ledger.tombstones.keys.filter { engine.ledger.records[$0] != nil }.count
            for entry in engine.ledger.records.values where entry.isOnServer { value.onServer[entry.sound, default: 0] += 1 }
            return value
        }
    }

    /// Wait until local changes, queued work and downloads have finished. For tests and the quit path.
    func settle() async {
        for _ in 0..<500 {
            await quiesceLocalChanges()
            await serial { _ in }
            let running = downloads.values.map(\.task)
            if running.isEmpty { return }
            for task in running { await task.value }
        }
    }

    func shutdown() async {
        changeTask?.cancel()
        changeTask = nil
        await serial { await $0.disconnect() }
    }

    // MARK: - Transport delegate

    func nextBatch(for pending: [SoundSyncPendingChange]) async -> SoundSyncBatch {
        await serial { await $0.buildBatch(pending) }
    }

    func handle(_ event: SoundSyncTransportEvent) async {
        await serial { await $0.process(event) }
    }

    // MARK: - Serial work

    private func serialThrowing<T: Sendable>(_ work: @escaping @Sendable (isolated SoundSyncEngine) async throws -> T) async -> Result<T, Error> {
        let previous = tail
        let task = Task<Result<T, Error>, Never> {
            await previous?.value
            let result: Result<T, Error>
            do { result = .success(try await work(self)) } catch { result = .failure(error) }
            self.finishJob()
            return result
        }
        tail = Task { _ = await task.value }
        return await task.value
    }

    @discardableResult
    private func serial<T: Sendable>(_ work: @escaping @Sendable (isolated SoundSyncEngine) async -> T) async -> T {
        let previous = tail
        let task = Task<T, Never> {
            await previous?.value
            let result = await work(self)
            self.finishJob()
            return result
        }
        tail = Task { _ = await task.value }
        return await task.value
    }

    private func finishJob() {
        if ledgerChanged {
            ledgerChanged = false
            pruneLedger()
            do { try ledger.save(to: configuration.folder) }
            catch { SoundSyncLog.error("Couldn’t save the sync ledger: \(error.localizedDescription)") }
        }
        publish()
    }

    private func noteChangeSeen() { changesSeen += 1 }

    private func quiesceLocalChanges() async {
        for _ in 0..<2_000 {
            let announced = await store.announcedChanges
            if changesSeen >= announced && changesHandled >= changesSeen { return }
            try? await Task.sleep(for: .milliseconds(2))
        }
    }

    // MARK: - Connecting

    /// Connect if sync is on and possible, and line up everything local that iCloud doesn't have yet.
    private func prepare() async -> (any SoundSyncTransport)? {
        guard enabled else { return nil }
        if let hold = ledger.hold {
            unavailable = hold == .accountChanged ? .accountChanged : .iCloudDataRemoved
            return nil
        }
        guard let makeTransport else {
            unavailable = .notInThisBuild
            return nil
        }
        let transport = self.transport ?? makeTransport()
        self.transport = transport
        switch await transport.account() {
        case .unavailable(let reason):
            unavailable = reason
            if connected { await disconnect() }
            return nil
        case .available(let user):
            if let known = ledger.account, known != user {
                ledger.hold = .accountChanged
                ledgerChanged = true
                unavailable = .accountChanged
                await disconnect()
                SoundSyncLog.info("A different iCloud account is signed in. Waiting for the musician.")
                return nil
            }
            if ledger.account == nil { ledger.account = user; ledgerChanged = true }
        }
        if !connected {
            clearStaging()
            batchRecords = configuration.batchRecordLimit
            batchBytes = configuration.batchAssetBytes
            await transport.start(state: ledger.transportState, delegate: self)
            connected = true
        }
        if unavailable != .storageFull { unavailable = nil }
        // Changes held back by a full iCloud get another chance on each sync.
        if !ledger.parked.isEmpty {
            await transport.add(Array(ledger.parked))
            ledger.parked = []
            ledgerChanged = true
        }
        // Deletions made while sync was off or unavailable.
        let deletions = ledger.tombstones.keys.compactMap { name -> SoundSyncPendingChange? in
            guard ledger.records[name]?.isOnServer == true, let id = SoundSyncRecordID(name: name) else { return nil }
            return .delete(id)
        }
        if !deletions.isEmpty { await transport.add(deletions) }
        await reconcileAll()
        await retryDeferred(for: nil)
        // Downloads that failed for want of a connection get another go; damaged files wait to be asked for.
        downloadFailures = downloadFailures.filter { if case .damaged = $0.value { true } else { false } }
        await refreshPendingCount()
        return transport
    }

    private func disconnect() async {
        for download in downloads.values { download.task.cancel() }
        downloads = [:]
        downloadProgress = [:]
        inflight = [:]
        fetching = false
        sending = false
        if connected { await transport?.stop() }
        connected = false
        pendingCount = 0
    }

    private func note(_ error: Error) {
        counters.lastError = String(describing: error)
        switch error as? SoundSyncFailure {
        case .network: unavailable = .network
        case .notSignedIn: unavailable = .notSignedIn
        case .quotaExceeded: unavailable = .storageFull
        default: SoundSyncLog.error("Sync stopped early: \(error.localizedDescription)")
        }
    }

    private func enqueue(_ changes: [SoundSyncPendingChange]) async {
        guard connected, let transport, !changes.isEmpty else { return }
        await transport.add(changes)
    }

    private func unqueue(_ changes: [SoundSyncPendingChange]) async {
        guard let transport, !changes.isEmpty else { return }
        await transport.remove(changes)
    }

    private func refreshPendingCount() async {
        pendingCount = connected ? await transport?.pendingChanges().count ?? 0 : 0
    }

    // MARK: - Local changes

    private func localChange(_ change: SoundLibraryStore.Change) async {
        defer { changesHandled += 1 }
        switch change {
        case .sound(let id):
            await reconcile(store.syncLookup(id), id: id)
        case .deleted(let id):
            await reconcile(.missing, id: id, deletedHere: true)
        }
        await refreshPendingCount()
    }

    private func reconcileAll() async {
        guard let all = try? await store.syncLookupAll() else { return }
        var seen = Set<UUID>()
        for local in all.sounds {
            seen.insert(local.id)
            await reconcile(.present(local), id: local.id)
        }
        let known = Set(ledger.records.values.map(\.sound))
        for id in known.subtracting(seen).subtracting(all.unreadable) {
            await reconcile(.missing, id: id)
        }
    }

    private func refresh(_ sound: UUID) async {
        cache[sound] = present(await store.syncLookup(sound))
    }

    private nonisolated func present(_ lookup: SoundSyncLookup) -> SoundSyncLocalSound? {
        if case .present(let local) = lookup { return local }
        return nil
    }

    /// Compare one sound with the ledger and queue what iCloud needs. While sync is off this only notes local edit
    /// times and deletions of records iCloud already has, so turning sync on later sends exactly those.
    private func reconcile(_ lookup: SoundSyncLookup, id: UUID, deletedHere: Bool = false) async {
        switch lookup {
        case .unreadable:
            return
        case .missing:
            cache[id] = nil
            cancelDownloads(of: id)
            let soundName = SoundSyncRecordID(.sound, id).name
            if deletedHere || ledger.tombstones[soundName] != nil {
                await deleteRemotely(sound: id, names: ledger.entries(of: id).map(\.name) + [soundName])
            } else if ledger.records[soundName]?.isOnServer == true {
                // The folder went without a delete in Cantis: it isn't on this device, but it is still in iCloud.
                recoveries.insert(id)
            } else {
                // Never reached iCloud: nothing to fetch back or delete.
                let names = ledger.entries(of: id).map(\.name)
                for name in names { ledger.records[name] = nil }
                if !names.isEmpty { ledgerChanged = true }
            }
        case .present(var local):
            local = await rejoinIfHome(local)
            cache[id] = local
            // A sound from another account is left alone: nothing of it goes up, and nothing of it is deleted.
            if isHeldElsewhere(local.device) { return }
            if local.device.keepOnThisDevice {
                await withdraw(local)
            } else {
                await diff(local)
            }
        }
    }

    /// True for a sound held for an account other than the one sync is using (or before that account is known).
    private func isHeldElsewhere(_ device: SoundDeviceState) -> Bool {
        guard let held = device.heldForAccount else { return false }
        return held != ledger.account
    }

    /// A sound held for the account that is now signed in again rejoins it: it syncs as before the switch.
    private func rejoinIfHome(_ local: SoundSyncLocalSound) async -> SoundSyncLocalSound {
        guard let held = local.device.heldForAccount, let account = ledger.account, held == account,
              let device = try? await store.updateDeviceState(local.id, { $0.heldForAccount = nil }) else { return local }
        SoundSyncLog.info("Sound \(local.id) rejoins the iCloud account it came from.")
        var value = local
        value.device = device
        return value
    }

    private func diff(_ local: SoundSyncLocalSound) async {
        let project = local.project
        let now = configuration.now()
        var saves: [SoundSyncPendingChange] = []
        var desired: [SoundSyncRecordID: Data] = [:]
        if let payload = try? SoundSyncPayload.soundPayload(project) {
            desired[SoundSyncRecordID(.sound, project.id)] = payload
        }
        // Items kept here after another device deleted them never go up again.
        let localOnly = local.device.localOnlyItems
        for clip in project.clips where !localOnly.contains(clip.id) {
            if let payload = try? SoundSyncPayload.encode(clip) { desired[SoundSyncRecordID(.clip, clip.id)] = payload }
        }
        for version in project.versions where !localOnly.contains(version.id) {
            if let payload = try? SoundSyncPayload.encode(version) { desired[SoundSyncRecordID(.version, version.id)] = payload }
        }
        let items = Set(project.clips.map(\.id) + project.versions.map(\.id)).subtracting(localOnly)

        for (record, payload) in desired {
            let name = record.name
            let hash = SoundSyncPayload.hash(payload)
            guard ledger.tombstones[name] == nil else { continue }
            guard var entry = ledger.records[name] ?? (connected ? SoundSyncLedger.Entry(sound: project.id) : nil) else { continue }
            if entry.localHash != hash {
                // An edit here: note when each field changed, for a merge with a concurrent edit elsewhere.
                var edits = entry.fieldEdits ?? [:]
                for field in SoundSyncPayload.changedFields(from: entry.localPayload, to: payload) { edits[field] = now }
                entry.fieldEdits = edits
                entry.localHash = hash
                entry.localPayload = payload
                entry.localEditedAt = now
            }
            if record.kind != .sound, let size = local.files[record.id] { entry.size = size }
            if entry != ledger.records[name] { ledger.records[name] = entry; ledgerChanged = true }
            if entry.isDirty, isSendable(.save(record)) { saves.append(.save(record)) }
        }
        // A file goes up once; after that it never changes under its UUID.
        for clip in project.clips where !localOnly.contains(clip.id) {
            if let size = local.files[clip.id] { fileSave(SoundSyncRecordID(.clipFile, clip.id), sound: project.id, size: size, into: &saves) }
        }
        for version in project.versions where !localOnly.contains(version.id) {
            if let size = local.files[version.id] { fileSave(SoundSyncRecordID(.versionFile, version.id), sound: project.id, size: size, into: &saves) }
        }

        // Records the ledger knows that the manifest no longer has were deleted here.
        var gone: [String] = []
        for (name, _) in ledger.entries(of: project.id) {
            guard ledger.tombstones[name] == nil, let record = SoundSyncRecordID(name: name) else { continue }
            if record.kind.isFile ? !items.contains(record.id) : desired[record] == nil { gone.append(name) }
        }
        if !gone.isEmpty { await deleteRemotely(sound: project.id, names: gone) }
        await enqueue(saves)
    }

    /// Whether a save may be queued now. Changes parked by a full iCloud wait for the next sync, refused ones for good,
    /// and records a save found missing wait for the next fetch.
    private func isSendable(_ change: SoundSyncPendingChange) -> Bool {
        let name = change.recordID.name
        return !ledger.parked.contains(change) && !ledger.refused.contains(name) && !ledger.unconfirmed.contains(name)
    }

    private func fileSave(_ record: SoundSyncRecordID, sound: UUID, size: Int64, into saves: inout [SoundSyncPendingChange]) {
        let name = record.name
        guard ledger.tombstones[name] == nil, ledger.records[name]?.isOnServer != true else { return }
        guard ledger.records[name] != nil || connected else { return }
        guard isSendable(.save(record)) else { return }
        if size > configuration.maximumUploadBytes {
            ledger.refused.insert(name)
            ledgerChanged = true
            SoundSyncLog.info("\(name) is over the upload limit and stays on this device.")
            return
        }
        if ledger.records[name] == nil {
            ledger.records[name] = SoundSyncLedger.Entry(sound: sound, localHash: SoundSyncLedger.fileHash, localEditedAt: configuration.now())
            ledgerChanged = true
        }
        saves.append(.save(record))
    }

    /// Delete records from iCloud: tombstone them so a stale copy fetched meanwhile can't bring them back, and queue
    /// deletes for those the server has. A deleted clip or version takes its file record with it, even when this
    /// device never downloaded the file.
    private func deleteRemotely(sound: UUID, names: [String]) async {
        let before = ledger.records
        var all = Set(names)
        for name in names {
            if let record = SoundSyncRecordID(name: name), let file = record.fileRecord { all.insert(file.name) }
        }
        var deletes: [SoundSyncPendingChange] = []
        var unsent: [SoundSyncPendingChange] = []
        let now = configuration.now()
        for name in all {
            guard let record = SoundSyncRecordID(name: name) else { continue }
            let entry = before[name]
            var onServer = entry?.isOnServer == true
            if record.kind.isFile, let item = record.kind.item, before[SoundSyncRecordID(item, record.id).name]?.isOnServer == true {
                onServer = true
            }
            guard entry != nil || onServer else { continue }
            ledger.tombstones[name] = SoundSyncLedger.Tombstone(sound: sound, at: now)
            unsent.append(.save(record))
            if onServer {
                if entry == nil { ledger.records[name] = SoundSyncLedger.Entry(sound: sound, systemFields: Data()) }
                deletes.append(.delete(record))
            } else {
                ledger.records[name] = nil
            }
            ledgerChanged = true
        }
        await unqueue(unsent)
        await enqueue(deletes)
    }

    /// "Keep only on this device": take the sound out of iCloud, once every file is here.
    private func withdraw(_ local: SoundSyncLocalSound) async {
        let names = ledger.entries(of: local.id).map(\.name).filter { ledger.tombstones[$0] == nil }
        guard !names.isEmpty else { return }
        let missing = (local.project.clips.map(\.id) + local.project.versions.map(\.id))
            .filter { local.files[$0] == nil && local.device.cloudFiles.contains($0) }
            // A file the device that made it never uploaded can't be lost by withdrawing: that device still has it.
            .filter { downloadFailures[$0] != .notUploadedYet }
        if !missing.isEmpty {
            // Removing the iCloud copy must never lose a file only iCloud has.
            for item in missing where downloads[item] == nil { startDownload(item, in: local) }
            return
        }
        await deleteRemotely(sound: local.id, names: names + [SoundSyncRecordID(.sound, local.id).name])
        _ = try? await store.forgetCloudCopies(of: local.id)
        await refresh(local.id)
    }

    // MARK: - Sending

    private func buildBatch(_ pending: [SoundSyncPendingChange]) async -> SoundSyncBatch {
        guard connected else { return SoundSyncBatch() }
        var batch = SoundSyncBatch()
        var bytes: Int64 = 0
        var dropped: [SoundSyncPendingChange] = []
        var lookups: [UUID: SoundSyncLocalSound?] = [:]
        let ordered = pending.sorted { a, b in
            if a.isDelete != b.isDelete { return a.isDelete }
            return a.recordID.kind.order < b.recordID.kind.order
        }
        for change in ordered {
            guard batch.saves.count + batch.deletes.count < batchRecords else { break }
            let record = change.recordID
            switch change {
            case .delete:
                batch.deletes.append(record)
                inflight[record.name] = Flight(hash: nil, editedAt: nil, bytes: 0)
            case .save:
                guard ledger.tombstones[record.name] == nil, isSendable(change), let entry = ledger.records[record.name] else {
                    dropped.append(change)
                    continue
                }
                if lookups[entry.sound] == nil { lookups[entry.sound] = present(await store.syncLookup(entry.sound)) }
                guard let local = lookups[entry.sound] ?? nil, !local.device.keepOnThisDevice, !isHeldElsewhere(local.device),
                      record.kind == .sound || !local.device.localOnlyItems.contains(record.id),
                      let built = buildRecord(record, local: local, entry: entry) else {
                    dropped.append(change)
                    continue
                }
                if built.bytes > 0, bytes > 0, bytes + built.bytes > batchBytes { continue }
                bytes += built.bytes
                batch.saves.append(built.record)
                inflight[record.name] = Flight(hash: built.hash, editedAt: built.editedAt, bytes: built.bytes,
                                               payload: built.payload, edits: built.edits)
            }
        }
        await unqueue(dropped)
        return batch
    }

    private struct Built {
        var record: SoundSyncRecord
        var hash: String?
        var editedAt: Date?
        var bytes: Int64
        var payload: Data? = nil
        var edits: [String: Date]? = nil
    }

    /// The record to send for `id` as the sound is now, or nil when there's nothing to send.
    private func buildRecord(_ id: SoundSyncRecordID, local: SoundSyncLocalSound, entry: SoundSyncLedger.Entry) -> Built? {
        let project = local.project
        var record = SoundSyncRecord(id: id, systemFields: entry.systemFields)
        record[.schema] = .int(SoundSyncPayload.schema)
        func payload(_ data: Data) -> Built? {
            let hash = SoundSyncPayload.hash(data)
            guard hash != entry.serverHash || !entry.isOnServer else { return nil }
            // Each field keeps the time of its latest edit, here or on the server.
            let edits = (entry.serverFieldEdits ?? [:]).merging(entry.fieldEdits ?? [:]) { max($0, $1) }
            let editedAt = edits.values.max() ?? entry.localEditedAt ?? configuration.now()
            record[.payload] = .data(data)
            record[.editedAt] = .date(editedAt)
            if let encoded = SoundSyncPayload.encodeFieldEdits(edits) { record[.fieldEdits] = .data(encoded) }
            if id.kind != .sound { record[.sound] = .string(project.id.uuidString) }
            return Built(record: record, hash: hash, editedAt: editedAt, bytes: 0, payload: data, edits: edits)
        }
        switch id.kind {
        case .sound:
            record[.updatedAt] = .date(project.updatedAt)
            if let recreated = ledger.recreated[project.id] { record[.recreatedAt] = .date(recreated) }
            return (try? SoundSyncPayload.soundPayload(project)).flatMap(payload)
        case .clip:
            guard let clip = project.clips.first(where: { $0.id == id.id }) else { return nil }
            if let size = local.files[clip.id] ?? entry.size { record[.size] = .int(size) }
            return (try? SoundSyncPayload.encode(clip)).flatMap(payload)
        case .version:
            guard let version = project.version(id.id) else { return nil }
            if let size = local.files[version.id] ?? entry.size { record[.size] = .int(size) }
            return (try? SoundSyncPayload.encode(version)).flatMap(payload)
        case .clipFile, .versionFile:
            guard !entry.isOnServer, local.files[id.id] != nil else { return nil }
            let source: URL
            if id.kind == .clipFile {
                guard let clip = project.clips.first(where: { $0.id == id.id }) else { return nil }
                source = store.clipURL(clip, in: project.id)
            } else {
                guard project.version(id.id) != nil else { return nil }
                source = store.versionURL(id.id, in: project.id)
            }
            // Upload a clone, so renaming a version (which rewrites its header) can't change the bytes mid-upload.
            let staged = configuration.folder.appendingPathComponent("Uploads").appendingPathComponent(id.name)
            do {
                try FileManager.default.createDirectory(at: staged.deletingLastPathComponent(), withIntermediateDirectories: true)
                try? FileManager.default.removeItem(at: staged)
                try FileManager.default.copyItem(at: source, to: staged)
                let size = Int64(try staged.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? 0)
                record[.sha256] = .string(try SoundLibraryStore.sha256(of: staged))
                record[.size] = .int(size)
                record[.sound] = .string(project.id.uuidString)
                record.asset = staged
                return Built(record: record, hash: SoundSyncLedger.fileHash, editedAt: nil, bytes: size)
            } catch {
                SoundSyncLog.error("Couldn’t stage \(id.name) for upload: \(error.localizedDescription)")
                return nil
            }
        }
    }

    private func clearStaging() {
        for name in ["Uploads", "Downloads"] {
            try? FileManager.default.removeItem(at: configuration.folder.appendingPathComponent(name))
        }
    }

    private func unstage(_ id: SoundSyncRecordID) {
        guard id.kind.isFile else { return }
        try? FileManager.default.removeItem(at: configuration.folder.appendingPathComponent("Uploads").appendingPathComponent(id.name))
    }

    // MARK: - Events

    private func process(_ event: SoundSyncTransportEvent) async {
        // Late events from a transport that has been stopped are dropped: what they reported is fetched again. That
        // includes its state: saving a state whose fetch token moved past changes that were dropped would skip them
        // for good, and would undo a reset after an account switch.
        guard connected else { return }
        if case .state(let data) = event {
            ledger.transportState = data
            ledgerChanged = true
            return
        }
        switch event {
        case .state:
            break
        case .account(let change):
            await accountChanged(change)
        case .fetched(let modified, let deleted):
            await apply(modified: modified, deleted: deleted)
            scheduleDownloads()
        case .zoneRemoved(_, let removal):
            await zoneRemoved(removal)
        case .sent(let saved, let deleted, let failedSaves, let failedDeletes):
            await sent(saved: saved, deleted: deleted, failedSaves: failedSaves, failedDeletes: failedDeletes)
        case .activity(let activity):
            switch activity {
            case .willFetch: fetching = true
            case .didFetch:
                fetching = false
                await resolveUnconfirmed()
            case .willSend: sending = true
            case .didSend: sending = false
            }
        }
        await refreshPendingCount()
    }

    private func accountChanged(_ change: SoundSyncAccountChange) async {
        switch change {
        case .signedOut:
            // Local sounds stay. Signing in again with the same account carries on where sync left off.
            unavailable = .notSignedIn
            await disconnect()
        case .signedIn(let user), .switched(let user):
            if let known = ledger.account, known != user {
                ledger.hold = .accountChanged
                ledgerChanged = true
                unavailable = .accountChanged
                await disconnect()
            } else {
                if ledger.account == nil { ledger.account = user; ledgerChanged = true }
                unavailable = nil
            }
        }
    }

    private func zoneRemoved(_ removal: SoundSyncZoneRemoval) async {
        switch removal {
        case .deleted:
            guard ledger.hold != .iCloudDataRemoved else { return }
            // The musician removed Cantis' data from iCloud. Uploading it all again would undo that, so sync turns
            // off on this device. Every local sound stays; versions that were only in iCloud are gone with it.
            SoundSyncLog.info("Sound data was removed from iCloud. Sync is paused on this device.")
            await disconnect()
            await forgetCloudCopiesOfAllSounds()
            let account = ledger.account
            ledger.resetServerKnowledge()
            ledger.account = account
            ledger.hold = .iCloudDataRemoved
            ledgerChanged = true
            unavailable = .iCloudDataRemoved
            enabled = false
        case .encryptedDataReset:
            // The records are gone but this device still has the sounds: they go up again as new records.
            SoundSyncLog.info("iCloud encrypted data was reset. Uploading sounds again.")
            await forgetCloudCopiesOfAllSounds()
            ledger.records = [:]
            ledger.deferred = [:]
            ledgerChanged = true
            await reconcileAll()
        }
    }

    private func forgetCloudCopiesOfAllSounds() async {
        guard let all = try? await store.syncLookupAll() else { return }
        for local in all.sounds { try? await store.forgetCloudCopies(of: local.id) }
        cache = [:]
        revision += 1
    }

    private func sent(saved: [SoundSyncRecord], deleted: [SoundSyncRecordID],
                      failedSaves: [SoundSyncSendFailure], failedDeletes: [SoundSyncSendFailure]) async {
        var again: [SoundSyncPendingChange] = []
        var touched = Set<UUID>()
        for record in saved {
            let name = record.id.name
            let flight = inflight.removeValue(forKey: name)
            unstage(record.id)
            counters.recordsSaved += 1
            if record.id.kind.isFile {
                counters.filesUploaded += 1
                counters.bytesUploaded += flight?.bytes ?? 0
            }
            guard var entry = ledger.records[name] else {
                // Deleted here while it was on its way up: take it down again.
                if let tombstone = ledger.tombstones[name] {
                    ledger.records[name] = SoundSyncLedger.Entry(sound: tombstone.sound, systemFields: record.systemFields ?? Data())
                    again.append(.delete(record.id))
                }
                continue
            }
            entry.systemFields = record.systemFields ?? Data()
            entry.serverTag = record.changeTag
            if record.id.kind.isFile {
                entry.serverHash = SoundSyncLedger.fileHash
                entry.localHash = SoundSyncLedger.fileHash
                sendFailures[record.id.id] = nil
                _ = try? await store.updateDeviceState(entry.sound) { $0.cloudFiles.insert(record.id.id) }
                touched.insert(entry.sound)
            } else {
                entry.serverHash = flight?.hash ?? entry.localHash
                entry.serverEditedAt = flight?.editedAt
                entry.serverPayload = flight?.payload ?? entry.localPayload
                entry.serverFieldEdits = flight?.edits
                if !entry.isDirty { entry.fieldEdits = nil }
            }
            ledger.records[name] = entry
            if entry.isDirty { again.append(.save(record.id)) }
        }
        for id in deleted {
            inflight[id.name] = nil
            ledger.records[id.name] = nil
            counters.recordsDeleted += 1
        }
        for failure in failedSaves + failedDeletes {
            counters.lastError = "\(failure.recordID.name): \(failure.failure)"
        }
        if !saved.isEmpty, ledger.parked.isEmpty, unavailable == .storageFull { unavailable = nil }
        ledgerChanged = true

        // iCloud refused the request as too large. A batch of several goes again in halves; a single record that
        // fails alone is too large for iCloud and stays on this device instead of going up again forever.
        let limited = failedSaves.filter { $0.failure == .limitExceeded }.map { SoundSyncPendingChange.save($0.recordID) }
            + failedDeletes.filter { $0.failure == .limitExceeded }.map { SoundSyncPendingChange.delete($0.recordID) }
        if !limited.isEmpty {
            let size = saved.count + deleted.count + failedSaves.count + failedDeletes.count
            if size == 1, let only = limited.first {
                if case .save(let id) = only { refuse(id) }
                else { again.append(only) }
            } else {
                batchRecords = max(1, min(batchRecords, size) / 2)
                batchBytes = max(1, batchBytes / 2)
                SoundSyncLog.info("iCloud refused a batch of \(size) as too large; sending \(batchRecords) at a time.")
                again += limited
            }
        }

        for failure in failedSaves {
            let record = failure.recordID
            let name = record.name
            inflight[name] = nil
            unstage(record)
            guard var entry = ledger.records[name] else { continue }
            switch failure.failure {
            case .conflict:
                guard let server = failure.serverRecord else { again.append(.save(record)); continue }
                if record.kind.isFile {
                    // Files never change under their UUID: the server's copy is this one.
                    entry.systemFields = server.systemFields ?? Data()
                    entry.serverTag = server.changeTag
                    entry.serverHash = SoundSyncLedger.fileHash
                    entry.localHash = SoundSyncLedger.fileHash
                    ledger.records[name] = entry
                    _ = try? await store.updateDeviceState(entry.sound) { $0.cloudFiles.insert(record.id) }
                    touched.insert(entry.sound)
                    continue
                }
                // The server's copy moved on: merge it with the edit here (or adopt it, if it's the same change made
                // twice, or a save whose reply was lost), and send again if the edit here still adds something.
                await applyModification(server)
            case .missingOnServer:
                if record.kind.isFile {
                    ledger.records[name] = nil
                } else if entry.isOnServer {
                    // Never a reason to delete anything here. If another device deleted it, the delete arrives in the
                    // next fetch and wins over this edit; if the server lost it, it is saved again as new after that.
                    entry.systemFields = nil
                    entry.serverTag = nil
                    entry.serverHash = nil
                    entry.serverPayload = nil
                    entry.serverFieldEdits = nil
                    ledger.records[name] = entry
                    ledger.unconfirmed.insert(name)
                } else {
                    entry.systemFields = nil
                    ledger.records[name] = entry
                    again.append(.save(record))
                }
            case .zoneMissing:
                entry.systemFields = nil
                entry.serverHash = nil
                ledger.records[name] = entry
                again.append(.save(record))
            case .quotaExceeded:
                ledger.parked.insert(.save(record))
                unavailable = .storageFull
            case .network, .retryLater, .notSignedIn:
                again.append(.save(record))
            case .tooLarge:
                refuse(record)
            case .limitExceeded:
                break
            case .permanent(let reason):
                SoundSyncLog.error("iCloud refused \(name): \(reason)")
            }
        }
        for failure in failedDeletes {
            let record = failure.recordID
            inflight[record.name] = nil
            switch failure.failure {
            case .missingOnServer:
                ledger.records[record.name] = nil
            case .quotaExceeded:
                ledger.parked.insert(.delete(record))
            case .tooLarge, .permanent:
                ledger.records[record.name] = nil
            case .limitExceeded:
                break
            default:
                again.append(.delete(record))
            }
        }
        await enqueue(again)
        for sound in touched { await refresh(sound) }
    }

    /// iCloud won't take this record: it stays on this device, says so, and isn't sent again.
    private func refuse(_ record: SoundSyncRecordID) {
        ledger.refused.insert(record.name)
        ledgerChanged = true
        sendFailures[record.id] = .tooLarge
        SoundSyncLog.error("\(record.name) is too large for iCloud; it stays on this device.")
    }

    /// After a fetch: records a save found missing that no delete arrived for were lost, not deleted. Save them again.
    private func resolveUnconfirmed() async {
        guard !ledger.unconfirmed.isEmpty else { return }
        let names = ledger.unconfirmed
        ledger.unconfirmed = []
        ledgerChanged = true
        let saves = names.compactMap { name -> SoundSyncPendingChange? in
            guard ledger.records[name] != nil, ledger.tombstones[name] == nil, let id = SoundSyncRecordID(name: name) else { return nil }
            return .save(id)
        }
        guard !saves.isEmpty else { return }
        SoundSyncLog.info("Saving \(saves.count) record(s) again that iCloud had lost.")
        await enqueue(saves)
    }


    // MARK: - Applying changes from iCloud

    private func apply(modified: [SoundSyncRecord], deleted: [SoundSyncRecordID]) async {
        for record in modified.sorted(by: { $0.id.kind.order < $1.id.kind.order }) {
            await applyModification(record)
        }
        for id in deleted.sorted(by: { $0.kind.order > $1.kind.order }) {
            await applyDeletion(id)
        }
    }

    private func applyModification(_ record: SoundSyncRecord) async {
        let id = record.id
        let name = id.name
        guard id.zone == .library, let sound = SoundSyncPayload.soundID(of: record) else { return }
        let soundRecord = SoundSyncRecordID(.sound, sound)
        // Deleted here: a copy fetched before the delete reached the server. The delete wins.
        var local: SoundSyncLocalSound?
        if let cached = cache[sound] { local = cached } else { local = present(await store.syncLookup(sound)) }
        if let found = local { local = await rejoinIfHome(found) }
        // A sound deleted here that another device deliberately uploaded again afterwards comes back.
        if id.kind == .sound, let recreated = record[.recreatedAt]?.date, let tombstone = ledger.tombstones[name],
           recreated > tombstone.at {
            ledger.tombstones = ledger.tombstones.filter { $0.value.sound != sound }
            for (child, _) in ledger.entries(of: sound) { ledger.records[child] = nil }
            ledgerChanged = true
        }
        // Only this device's own decisions take anything out of iCloud: a delete made here (a tombstone), or "keep
        // only on this device" for a sound this device has synced with this account. A sound kept here for any other
        // reason (from another account, or kept after a delete elsewhere) never deletes what iCloud has.
        let withdrawing = local.map { $0.device.keepOnThisDevice && !isHeldElsewhere($0.device) && $0.device.deletedElsewhere == nil
            && ledger.records[soundRecord.name]?.isOnServer == true } ?? false
        if ledger.tombstones[name] != nil || ledger.tombstones[soundRecord.name] != nil || withdrawing {
            if ledger.records[name]?.isOnServer != true {
                ledger.records[name] = SoundSyncLedger.Entry(sound: sound, systemFields: record.systemFields ?? Data())
            }
            ledger.deferred[name] = nil
            ledgerChanged = true
            await deleteRemotely(sound: sound, names: [name])
            return
        }
        if let local, local.device.keepOnThisDevice || isHeldElsewhere(local.device) {
            ledger.deferred[name] = nil
            return
        }
        var entry = ledger.records[name] ?? SoundSyncLedger.Entry(sound: sound)
        // The server copy this device already has, such as its own save coming back in a fetch.
        if let tag = record.changeTag, tag == entry.serverTag {
            ledger.deferred[name] = nil
            return
        }
        let editedAt = record[.editedAt]?.date ?? .distantPast
        guard let remotePayload = SoundSyncPayload.canonical(record) else {
            SoundSyncLog.error("Ignored \(name) from iCloud: it didn’t pass its checks.")
            return
        }
        guard id.kind == .sound || local != nil else { return deferChange(record, sound: sound) }
        let remoteHash = SoundSyncPayload.hash(remotePayload)
        let remoteEdits = SoundSyncPayload.fieldEdits(of: record)
        // Both sides changed it since this device last saw the server's copy: merge field by field.
        var result = remotePayload
        if entry.isDirty, entry.localHash != remoteHash, let localPayload = entry.localPayload,
           let merged = SoundSyncPayload.merge(base: entry.serverPayload, local: localPayload, remote: remotePayload,
                                               localEdits: entry.fieldEdits ?? [:], remoteEdits: remoteEdits,
                                               localFallback: entry.localEditedAt ?? .distantPast, remoteFallback: editedAt),
           let checked = SoundSyncPayload.canonical(merged, for: id) {
            result = checked
        }
        let resultHash = SoundSyncPayload.hash(result)
        var arrival: SoundSyncArrival?
        if resultHash != entry.localHash {
            var applied = record
            applied[.payload] = .data(result)
            do {
                switch id.kind {
                case .sound:
                    let header = try SoundSyncPayload.sound(from: applied)
                    try await store.applyRemoteSound(header, updatedAt: record[.updatedAt]?.date ?? editedAt)
                case .clip:
                    try await store.applyRemoteClip(SoundSyncPayload.clip(from: applied), to: sound)
                case .version:
                    let version = try SoundSyncPayload.version(from: applied)
                    if try await store.applyRemoteVersion(version, to: sound) {
                        arrival = SoundSyncArrival(id: version.id, sound: sound, name: version.name)
                    }
                case .clipFile, .versionFile:
                    return
                }
            } catch {
                SoundSyncLog.error("Couldn’t apply \(name) from iCloud: \(error.localizedDescription)")
                if id.kind != .sound { deferChange(record, sound: sound) }
                return
            }
        }
        entry.systemFields = record.systemFields ?? Data()
        entry.serverTag = record.changeTag
        entry.serverHash = remoteHash
        entry.serverEditedAt = editedAt
        entry.serverPayload = remotePayload
        entry.serverFieldEdits = remoteEdits
        entry.localHash = resultHash
        entry.localPayload = result
        if resultHash == remoteHash {
            entry.fieldEdits = nil
            entry.localEditedAt = editedAt
        } else {
            // The edit here still adds fields the server lacks: they keep their times and go up next.
            let ahead = SoundSyncPayload.changedFields(from: remotePayload, to: result)
            entry.fieldEdits = (entry.fieldEdits ?? [:]).filter { ahead.contains($0.key) }
        }
        if let size = SoundSyncPayload.fileSize(of: record) { entry.size = size }
        ledger.records[name] = entry
        ledger.deferred[name] = nil
        ledger.unconfirmed.remove(name)
        ledgerChanged = true
        revision += 1
        if resultHash == remoteHash { await unqueue([.save(id)]) } else { await enqueue([.save(id)]) }
        await refresh(sound)
        if let arrival {
            arrivals.removeAll { $0.id == arrival.id }
            arrivals.append(arrival)
            if arrivals.count > 50 { arrivals.removeFirst(arrivals.count - 50) }
        }
        if id.kind == .sound { await retryDeferred(for: sound) }
    }

    private func deferChange(_ record: SoundSyncRecord, sound: UUID) {
        ledger.deferred[record.id.name] = .init(record: record, deletion: nil, since: configuration.now())
        ledgerChanged = true
        if ledger.records[SoundSyncRecordID(.sound, sound).name] == nil { recoveries.insert(sound) }
    }

    private func applyDeletion(_ id: SoundSyncRecordID) async {
        let name = id.name
        ledger.deferred[name] = nil
        await unqueue([.save(id)])
        // This device deleted it (or took its sound out of iCloud): the server only confirms it.
        if ledger.tombstones[name] != nil {
            ledger.records[name] = nil
            ledgerChanged = true
            return
        }
        let sound = ledger.records[name]?.sound ?? (id.kind == .sound ? id.id : cache.values.first { local in
            local.project.clips.contains { $0.id == id.id } || local.project.version(id.id) != nil
        }?.id)
        guard let sound else {
            ledger.records[name] = nil
            ledgerChanged = true
            return
        }
        ledger.unconfirmed.remove(name)
        do {
            switch id.kind {
            case .sound:
                cancelDownloads(of: sound)
                if let local = present(await store.syncLookup(sound)), try await keepUnsentWork(local) { break }
                try await store.removeRemoteSound(sound)
                for (child, _) in ledger.entries(of: sound) { ledger.records[child] = nil }
                ledger.deferred = ledger.deferred.filter { _, value in
                    value.record.flatMap(SoundSyncPayload.soundID) != sound
                }
                cache[sound] = nil
            case .clip:
                downloads.removeValue(forKey: id.id)?.task.cancel()
                if let local = present(await store.syncLookup(sound)), isUnsent(id.id, .clipFile, in: local) {
                    try await keepItem(id, in: local)
                    break
                }
                try await store.removeRemoteClip(id.id, from: sound)
                ledger.records[SoundSyncRecordID(.clipFile, id.id).name] = nil
                await refresh(sound)
            case .version:
                downloads.removeValue(forKey: id.id)?.task.cancel()
                if let local = present(await store.syncLookup(sound)), isUnsent(id.id, .versionFile, in: local) {
                    try await keepItem(id, in: local)
                    break
                }
                try await store.removeRemoteVersion(id.id, from: sound)
                ledger.records[SoundSyncRecordID(.versionFile, id.id).name] = nil
                await refresh(sound)
            case .clipFile, .versionFile:
                break
            }
            ledger.records[name] = nil
            downloadProgress[id.id] = nil
            downloadFailures[id.id] = nil
            revision += 1
        } catch {
            // A training run holds the sound: try again on the next sync.
            SoundSyncLog.info("Deleting \(name) waits: \(error.localizedDescription)")
            ledger.deferred[name] = .init(record: nil, deletion: id, since: configuration.now())
        }
        ledgerChanged = true
    }

    /// Another device deleted this sound. If this device has recordings or versions iCloud never got, deleting the
    /// sound would destroy them: keep it with that work, on this device only, and say why. What iCloud had goes, as
    /// the delete asked. Returns false when there was no such work and the sound can go.
    private func keepUnsentWork(_ local: SoundSyncLocalSound) async throws -> Bool {
        let project = local.project
        let clips = Set(project.clips.map(\.id).filter { isUnsent($0, .clipFile, in: local) })
        let versions = Set(project.versions.map(\.id).filter { isUnsent($0, .versionFile, in: local) })
        guard !clips.isEmpty || !versions.isEmpty else { return false }
        for clip in project.clips where !clips.contains(clip.id) { try await store.removeRemoteClip(clip.id, from: project.id) }
        for version in project.versions where !versions.contains(version.id) { try await store.removeRemoteVersion(version.id, from: project.id) }
        let now = configuration.now()
        try await store.updateDeviceState(project.id) { state in
            state.keepOnThisDevice = true
            state.deletedElsewhere = now
            state.cloudFiles = []
            state.evicted = []
            state.requested = []
        }
        let names = ledger.entries(of: project.id).map(\.name)
        for name in names { ledger.records[name] = nil }
        ledger.parked = ledger.parked.filter { !names.contains($0.recordID.name) }
        ledger.deferred = ledger.deferred.filter { _, value in value.record.flatMap(SoundSyncPayload.soundID) != project.id }
        await unqueue(names.compactMap { SoundSyncRecordID(name: $0) }.map { .save($0) })
        ledgerChanged = true
        SoundSyncLog.info("Sound \(project.id) was deleted on another device; kept here with \(clips.count + versions.count) item(s) iCloud never had.")
        await refresh(project.id)
        return true
    }

    /// Whether an item's file is on this device and never reached iCloud. Decided by the file, never by the item's
    /// record: a version whose record went up while its file waited (iCloud full, too large, not sent yet) exists
    /// only here, and no delete from elsewhere may take it.
    private func isUnsent(_ item: UUID, _ fileKind: SoundSyncRecordKind, in local: SoundSyncLocalSound) -> Bool {
        local.files[item] != nil && !local.device.cloudFiles.contains(item)
            && ledger.records[SoundSyncRecordID(fileKind, item).name]?.isOnServer != true
    }

    /// Another device deleted a recording or version whose file never left this one: keep it here, on this device
    /// only. Its records are gone from iCloud, and it isn't sent again.
    private func keepItem(_ id: SoundSyncRecordID, in local: SoundSyncLocalSound) async throws {
        let names = [id.name] + (id.fileRecord.map { [$0.name] } ?? [])
        for name in names {
            ledger.records[name] = nil
            ledger.unconfirmed.remove(name)
            ledger.refused.remove(name)
        }
        let saves = names.compactMap(SoundSyncRecordID.init(name:)).map { SoundSyncPendingChange.save($0) }
        for save in saves { ledger.parked.remove(save) }
        await unqueue(saves)
        sendFailures[id.id] = nil
        if !local.device.keepOnThisDevice {
            try await store.updateDeviceState(local.id) { $0.localOnlyItems.insert(id.id) }
        }
        ledgerChanged = true
        SoundSyncLog.info("\(id.name) was deleted on another device; kept here because its file never reached iCloud.")
        await refresh(local.id)
    }

    private func retryDeferred(for sound: UUID?) async {
        let waiting = ledger.deferred.filter { _, value in
            sound == nil || value.record.flatMap(SoundSyncPayload.soundID) == sound
        }
        for (name, value) in waiting.sorted(by: { ($0.value.record?.id.kind.order ?? 9) < ($1.value.record?.id.kind.order ?? 9) }) {
            ledger.deferred[name] = nil
            if let record = value.record {
                await applyModification(record)
                if ledger.deferred[name] != nil { ledger.deferred[name]?.since = value.since }
            } else if let deletion = value.deletion {
                await applyDeletion(deletion)
            }
        }
        ledgerChanged = true
    }

    /// Read what changed in the library zone since the last catch-up and apply it like a fetch. Records this device
    /// already has are skipped by their change tag, so a change the engine also delivers later applies once.
    private func catchUp(using transport: any SoundSyncTransport) async {
        let token = await serial { $0.ledger.catchUpToken }
        do {
            guard let changes = try await transport.libraryChanges(since: token) else { return }
            await serial { engine in
                guard engine.connected else { return }
                if !changes.modified.isEmpty || !changes.deleted.isEmpty {
                    await engine.apply(modified: changes.modified, deleted: changes.deleted)
                    await engine.retryDeferred(for: nil)
                    engine.scheduleDownloads()
                }
                engine.ledger.catchUpToken = changes.token
                engine.ledgerChanged = true
            }
        } catch {
            await serial { $0.note(error) }
        }
    }

    /// Fetch the records of sounds this device lost track of: a folder that went without a delete in Cantis, or a
    /// clip or version whose sound never arrived.
    private func recover(using transport: any SoundSyncTransport) async {
        let ids: [SoundSyncRecordID] = await serial { engine in
            let sounds = engine.recoveries
            engine.recoveries = []
            var ids: [SoundSyncRecordID] = []
            for sound in sounds {
                let known = engine.ledger.entries(of: sound).compactMap { SoundSyncRecordID(name: $0.name) }.filter { $0.zone == .library }
                for record in known {
                    // Forget what this device knew, so the records apply as new.
                    engine.ledger.records[record.name] = nil
                }
                ids += known.isEmpty ? [SoundSyncRecordID(.sound, sound)] : known
                engine.ledgerChanged = true
            }
            return ids
        }
        guard !ids.isEmpty else { return }
        do {
            let records = try await transport.records(for: ids)
            await serial { engine in
                await engine.apply(modified: records, deleted: [])
                await engine.retryDeferred(for: nil)
                engine.scheduleDownloads()
            }
        } catch {
            await serial { engine in
                for id in ids where id.kind == .sound { engine.recoveries.insert(id.id) }
                engine.note(error)
            }
        }
    }

    // MARK: - Downloads

    /// The files this device should have and doesn't, by policy and by request.
    private func wanted(_ local: SoundSyncLocalSound) -> [UUID] {
        let state = local.device
        let project = local.project
        // Another account's iCloud has these files, not this one.
        if isHeldElsewhere(state) { return [] }
        let candidates = (project.clips.map(\.id) + project.versions.map(\.id)).filter {
            local.files[$0] == nil && state.cloudFiles.contains($0)
        }
        if state.keepOnThisDevice { return candidates }
        let active = activeVersionIDs(project)
        return candidates.filter { item in
            if state.requested.contains(item) { return true }
            if state.evicted.contains(item) { return false }
            switch configuration.policy {
            case .everything: return true
            case .activeVersions: return active.contains(item)
            }
        }
    }

    /// The versions a render on any model would use first.
    private func activeVersionIDs(_ project: SoundProject) -> Set<UUID> {
        var ids = Set(DiTVariant.allCases.compactMap { project.activeVersion(for: $0)?.id })
        if let chosen = project.version(project.activeVersionID) { ids.insert(chosen.id) }
        if ids.isEmpty, let newest = project.versions.first { ids.insert(newest.id) }
        return ids
    }

    private func scheduleDownloads() {
        guard connected, transport != nil, !downloadsHeld else { return }
        for local in cache.values.sorted(by: { $0.project.updatedAt > $1.project.updatedAt }) {
            for item in wanted(local) {
                guard downloads.count < configuration.maximumConcurrentDownloads else { return }
                guard downloads[item] == nil, downloadFailures[item] == nil else { continue }
                startDownload(item, in: local)
            }
        }
    }

    private func startDownload(_ item: UUID, in local: SoundSyncLocalSound) {
        guard connected, let transport, downloads[item] == nil else { return }
        let project = local.project
        let expectation: SoundSyncFileCheck.Expectation
        let kind: SoundSyncRecordKind
        if let clip = project.clips.first(where: { $0.id == item }) {
            kind = .clipFile
            expectation = .clip(checksum: clip.checksum, duration: clip.duration)
        } else if let version = project.version(item) {
            kind = .versionFile
            expectation = .version(model: version.modelName)
        } else { return }
        let discretionary = !local.device.requested.contains(item)
        let sound = project.id
        let record = SoundSyncRecordID(kind, item)
        let total = ledger.records[SoundSyncRecordID(kind.item ?? .version, item).name]?.size ?? 0
        let staging = configuration.folder.appendingPathComponent("Downloads").appendingPathComponent(UUID().uuidString)
        downloadProgress[item] = (0, total)
        downloadFailures[item] = nil
        let task = Task {
            defer { try? FileManager.default.removeItem(at: staging) }
            do {
                try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
                let fetched = try await transport.download(record, into: staging, discretionary: discretionary) { fraction in
                    Task { await self.noteProgress(item, fraction: fraction) }
                }
                try Task.checkCancellation()
                let file = try SoundSyncFileCheck.check(fetched, expecting: expectation)
                await self.serial { await $0.install(file, record: fetched, item: item, kind: kind, sound: sound) }
            } catch is CancellationError {
                await self.serial { $0.downloadEnded(item) }
            } catch {
                await self.serial { await $0.downloadFailed(item, error: error) }
            }
        }
        downloads[item] = Download(sound: sound, kind: kind, task: task)
    }

    private func noteProgress(_ item: UUID, fraction: Double) {
        guard let current = downloadProgress[item] else { return }
        counters.progressReports[item, default: 0] += 1
        let received = Int64(Double(current.total) * min(1, max(0, fraction)))
        downloadProgress[item] = (received, current.total)
        let now = Date()
        if now.timeIntervalSince(lastProgressPublish) > 0.2 {
            lastProgressPublish = now
            publish()
        }
    }

    private func install(_ file: URL, record: SoundSyncRecord, item: UUID, kind: SoundSyncRecordKind, sound: UUID) async {
        downloadEnded(item)
        do {
            let installed = kind == .versionFile
                ? try await store.installVersionFile(file, version: item, in: sound)
                : try await store.installClipFile(file, clip: item, in: sound)
            guard installed else { return }
            counters.downloadsCompleted += 1
            counters.bytesDownloaded += SoundSyncPayload.fileSize(of: record) ?? 0
            var entry = ledger.records[record.id.name] ?? SoundSyncLedger.Entry(sound: sound)
            entry.systemFields = record.systemFields ?? Data()
            entry.serverTag = record.changeTag
            entry.serverHash = SoundSyncLedger.fileHash
            entry.localHash = SoundSyncLedger.fileHash
            ledger.records[record.id.name] = entry
            ledgerChanged = true
            revision += 1
            await refresh(sound)
        } catch {
            downloadFailures[item] = .damaged(error.localizedDescription)
        }
        scheduleDownloads()
    }

    private func downloadEnded(_ item: UUID) {
        downloads[item] = nil
        downloadProgress[item] = nil
    }

    private func downloadFailed(_ item: UUID, error: Error) async {
        let sound = downloads[item]?.sound
        counters.lastError = "download \(item): \(error)"
        downloadEnded(item)
        switch error {
        case let failure as SoundSyncFailure:
            switch failure {
            case .missingOnServer: downloadFailures[item] = .notUploadedYet
            case .tooLarge: downloadFailures[item] = .tooLarge
            case .permanent(let reason): downloadFailures[item] = .damaged(reason)
            default: downloadFailures[item] = .network
            }
        case let rejected as SoundSyncFileCheck.Rejected:
            SoundSyncLog.error("Discarded a file from iCloud: \(rejected.errorDescription ?? "")")
            downloadFailures[item] = .damaged(rejected.errorDescription ?? "The file from iCloud was damaged.")
        default:
            downloadFailures[item] = .damaged(error.localizedDescription)
        }
        // A sound waiting to leave iCloud stops waiting for a file its maker never uploaded.
        if downloadFailures[item] == .notUploadedYet, let sound, cache[sound]?.device.keepOnThisDevice == true {
            await reconcile(store.syncLookup(sound), id: sound)
        }
        scheduleDownloads()
    }

    private func cancelDownloads(of sound: UUID) {
        for (item, download) in downloads where download.sound == sound {
            download.task.cancel()
            downloads[item] = nil
            downloadProgress[item] = nil
        }
    }

    // MARK: - Ledger housekeeping

    private func pruneLedger() {
        let now = configuration.now()
        ledger.tombstones = ledger.tombstones.filter { name, tombstone in
            ledger.records[name] != nil || now.timeIntervalSince(tombstone.at) < configuration.tombstoneLifetime
        }
        ledger.deferred = ledger.deferred.filter { now.timeIntervalSince($0.value.since) < configuration.deferredLifetime }
    }

    // MARK: - Snapshot

    private func publish() {
        let snapshot = makeSnapshot()
        guard snapshot != lastPublished else { return }
        lastPublished = snapshot
        snapshotContinuation.yield(snapshot)
    }

    private func makeSnapshot() -> SoundSyncSnapshot {
        var snapshot = SoundSyncSnapshot()
        snapshot.revision = revision
        snapshot.arrivals = arrivals
        var cloud = SoundSyncCloudSummary()
        for (name, entry) in ledger.records where entry.isOnServer && ledger.tombstones[name] == nil {
            switch SoundSyncRecordID(name: name)?.kind {
            case .sound: cloud.sounds += 1
            case .clip: cloud.recordings += 1; cloud.bytes += entry.size ?? 0
            case .version: cloud.versions += 1; cloud.bytes += entry.size ?? 0
            default: break
            }
        }
        snapshot.cloud = cloud

        var progress = SoundSyncProgress()
        progress.changesToSend = pendingCount
        progress.downloads = downloads.count
        for value in downloadProgress.values {
            progress.bytesToReceive += value.total
            progress.bytesReceived += value.received
        }
        // Files wait to go up while sync is on and only briefly held back; otherwise they are on this device only.
        let transient: Set<SoundSyncUnavailable> = [.network, .temporarilyUnavailable, .storageFull]
        let queued = enabled && ledger.hold == nil && (unavailable.map(transient.contains) ?? true) && makeTransport != nil
        for local in cache.values {
            let held = isHeldElsewhere(local.device)
            let out = local.device.keepOnThisDevice || held
            snapshot.sounds[local.id] = SoundSyncSoundState(
                keepOnThisDevice: local.device.keepOnThisDevice,
                inCloud: !held && ledger.records[SoundSyncRecordID(.sound, local.id).name]?.isOnServer == true,
                fromAnotherAccount: held,
                keptAfterDeleteElsewhere: local.device.deletedElsewhere != nil,
                itemsKeptAfterDeleteElsewhere: local.device.localOnlyItems)
            let items = local.project.clips.map { ($0.id, SoundSyncRecordKind.clipFile) }
                + local.project.versions.map { ($0.id, SoundSyncRecordKind.versionFile) }
            for (item, kind) in items {
                let file = SoundSyncRecordID(kind, item)
                let size = local.files[item] ?? ledger.records[SoundSyncRecordID(kind.item ?? .version, item).name]?.size
                let inCloud = ledger.records[file.name]?.isOnServer == true || local.device.cloudFiles.contains(item)
                let state: SoundSyncItemState
                if let value = downloadProgress[item] {
                    state = .downloading(received: value.received, total: value.total)
                } else if let failure = downloadFailures[item] ?? sendFailures[item] {
                    state = .failed(failure)
                } else if local.files[item] != nil {
                    if inCloud && !out { state = .inCloudAndHere }
                    else if out || !queued || local.device.localOnlyItems.contains(item) { state = .onThisDeviceOnly }
                    else if ledger.refused.contains(file.name) { state = .failed(.tooLarge) }
                    else if ledger.parked.contains(.save(file)) { state = .failed(.storageFull) }
                    else {
                        state = .sending(sent: 0, total: size ?? 0)
                        progress.bytesToSend += size ?? 0
                    }
                } else if inCloud {
                    state = .inCloudOnly(size: size)
                } else {
                    state = .failed(.missing)
                }
                snapshot.items[item] = state
            }
        }

        if !enabled {
            snapshot.status = ledger.hold == .iCloudDataRemoved ? .unavailable(.iCloudDataRemoved) : .off
        } else if let unavailable {
            snapshot.status = .unavailable(unavailable)
        } else if !ledger.parked.isEmpty {
            snapshot.status = .unavailable(.storageFull)
        } else if !connected {
            snapshot.status = .syncing(progress)
        } else if fetching || sending || pendingCount > 0 || !inflight.isEmpty || !downloads.isEmpty {
            snapshot.status = .syncing(progress)
        } else {
            snapshot.status = .upToDate(ledger.lastSync)
        }
        return snapshot
    }
}

