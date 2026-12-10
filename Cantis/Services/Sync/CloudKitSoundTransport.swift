import CloudKit
import CryptoKit
import Foundation
import Synchronization

/// Sound sync over CloudKit: the musician's private database, two custom zones and `CKSyncEngine`.
///
/// `CKSyncEngine` keeps the pending changes, sends them when the network allows, fetches on push, retries transient
/// errors and serializes its state, which the engine persists through `.state` events. Automatic and requested
/// fetches cover the library zone only: the files zone is read one record at a time by `download`, which is how a
/// device knows a file without downloading it. Every field is stored encrypted; files are assets, which CloudKit
/// encrypts too.
///
/// Create this only in a build that has the iCloud entitlement (`CloudEntitlement.hasCloudKit`): touching
/// `CKContainer` without it stops the app.
final class CloudKitSoundTransport: SoundSyncTransport, CKSyncEngineDelegate {
    /// One container shared by the Mac, iPhone and iPad apps, named after the bundle identifier they share.
    static let containerIdentifier = "iCloud.app.aer.cantis"
    static let assetKey = "asset"

    private let container: CKContainer
    private var database: CKDatabase { container.privateCloudDatabase }

    private struct State {
        var engine: CKSyncEngine?
        weak var delegate: (any SoundSyncTransportDelegate)?
    }

    private let state = Mutex(State())

    init(containerIdentifier: String = CloudKitSoundTransport.containerIdentifier) {
        container = CKContainer(identifier: containerIdentifier)
    }

    static func zoneID(_ zone: SoundSyncZone) -> CKRecordZone.ID {
        CKRecordZone.ID(zoneName: zone.rawValue, ownerName: CKCurrentUserDefaultName)
    }

    static func recordID(_ id: SoundSyncRecordID) -> CKRecord.ID {
        CKRecord.ID(recordName: id.name, zoneID: zoneID(id.zone))
    }

    private var engine: CKSyncEngine? { state.withLock { $0.engine } }
    private var delegate: (any SoundSyncTransportDelegate)? { state.withLock { $0.delegate } }
    private func isCurrent(_ engine: CKSyncEngine) -> Bool { state.withLock { $0.engine === engine } }

    // MARK: SoundSyncTransport

    func account() async -> SoundSyncAccount {
        do {
            switch try await container.accountStatus() {
            case .available:
                let user = try await container.userRecordID()
                return .available(user: Self.hash(user.recordName))
            case .noAccount: return .unavailable(.notSignedIn)
            case .restricted: return .unavailable(.restricted)
            case .couldNotDetermine, .temporarilyUnavailable: return .unavailable(.temporarilyUnavailable)
            @unknown default: return .unavailable(.temporarilyUnavailable)
            }
        } catch {
            return .unavailable(Self.failure(error) == .network ? .network : .temporarilyUnavailable)
        }
    }

    func start(state saved: Data?, delegate: any SoundSyncTransportDelegate) async {
        let serialization = saved.flatMap { try? JSONDecoder().decode(CKSyncEngine.State.Serialization.self, from: $0) }
        state.withLock { $0.delegate = delegate }
        var configuration = CKSyncEngine.Configuration(database: database, stateSerialization: serialization, delegate: self)
        configuration.automaticallySync = true
        let engine = CKSyncEngine(configuration)
        if serialization == nil {
            // Saving a zone that exists is harmless; a fresh state can't know whether it does.
            engine.state.add(pendingDatabaseChanges: SoundSyncZone.allCases.map { .saveZone(CKRecordZone(zoneID: Self.zoneID($0))) })
        }
        state.withLock { $0.engine = engine }
    }

    func stop() async {
        let engine = state.withLock { current -> CKSyncEngine? in
            defer { current.engine = nil }
            return current.engine
        }
        // Not awaited: the engine may be waiting on a delegate call that waits on the caller.
        if let engine { Task { await engine.cancelOperations() } }
    }

    func add(_ changes: [SoundSyncPendingChange]) async {
        engine?.state.add(pendingRecordZoneChanges: changes.map(Self.pending))
    }

    func remove(_ changes: [SoundSyncPendingChange]) async {
        engine?.state.remove(pendingRecordZoneChanges: changes.map(Self.pending))
    }

    func pendingChanges() async -> [SoundSyncPendingChange] {
        engine?.state.pendingRecordZoneChanges.compactMap(Self.pending) ?? []
    }

    func sendChanges() async throws {
        guard let engine else { return }
        do { try await engine.sendChanges() } catch { throw Self.failure(error) }
    }

    func fetchChanges() async throws {
        guard let engine else { return }
        do { try await engine.fetchChanges(CKSyncEngine.FetchChangesOptions(scope: .zoneIDs([Self.zoneID(.library)]))) }
        catch { throw Self.failure(error) }
    }

    func records(for ids: [SoundSyncRecordID]) async throws -> [SoundSyncRecord] {
        guard !ids.isEmpty else { return [] }
        do {
            let results = try await database.records(for: ids.map(Self.recordID))
            return results.values.compactMap { try? $0.get() }.compactMap(Self.record(from:))
        } catch {
            throw Self.failure(error)
        }
    }

    func download(_ id: SoundSyncRecordID, into folder: URL, discretionary: Bool,
                  progress: @escaping @Sendable (Double) -> Void) async throws -> SoundSyncRecord {
        let operation = CKFetchRecordsOperation(recordIDs: [Self.recordID(id)])
        // Downloads sync starts by itself run at utility priority; one the musician asked for runs now. Both may use
        // cellular data: on iPhone and iPad sync fetches only each sound's active versions by itself.
        operation.qualityOfService = discretionary ? .utility : .userInitiated
        operation.perRecordProgressBlock = { _, fraction in progress(fraction) }
        let gate = Mutex<CheckedContinuation<SoundSyncRecord, Error>?>(nil)
        @Sendable func finish(_ result: Result<SoundSyncRecord, Error>) {
            gate.withLock { continuation in
                continuation?.resume(with: result)
                continuation = nil
            }
        }
        let destination = folder.appendingPathComponent(id.name)
        // The asset's file lives in CloudKit's cache only until the operation completes: copy it here, inside the
        // per-record callback, and hand on only the copy.
        operation.perRecordResultBlock = { _, result in
            finish(result.mapError { $0 as Error }.flatMap { fetched in
                Result { try Self.keepAsset(of: fetched, at: destination) }
            })
        }
        operation.fetchRecordsResultBlock = { result in
            if case .failure(let error) = result { finish(.failure(error)) } else { finish(.failure(SoundSyncFailure.missingOnServer)) }
        }
        let database = self.database
        do {
            return try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    gate.withLock { $0 = continuation }
                    database.add(operation)
                }
            } onCancel: {
                operation.cancel()
            }
        } catch let failure as SoundSyncFailure {
            throw failure
        } catch {
            if Task.isCancelled { throw CancellationError() }
            throw Self.failure(error)
        }
    }

    private static func keepAsset(of fetched: CKRecord, at destination: URL) throws -> SoundSyncRecord {
        guard var record = record(from: fetched) else { throw SoundSyncFailure.permanent("The file record isn’t a Cantis file.") }
        guard let asset = fetched[assetKey] as? CKAsset, let source = asset.fileURL else {
            throw SoundSyncFailure.permanent("The file record has no file.")
        }
        try? FileManager.default.removeItem(at: destination)
        try FileManager.default.copyItem(at: source, to: destination)
        record.asset = destination
        return record
    }

    // MARK: CKSyncEngineDelegate

    func handleEvent(_ event: CKSyncEngine.Event, syncEngine: CKSyncEngine) async {
        // A stopped engine can still report events, its last state update among them. Forwarding that state would
        // save a fetch position past changes that were dropped, or undo a reset after an account switch.
        guard isCurrent(syncEngine), let delegate else { return }
        if case .stateUpdate(let update) = event {
            if let data = try? JSONEncoder().encode(update.stateSerialization) { await delegate.handle(.state(data)) }
            return
        }
        switch event {
        case .accountChange(let change):
            switch change.changeType {
            case .signIn(let user): await delegate.handle(.account(.signedIn(user: Self.hash(user.recordName))))
            case .signOut: await delegate.handle(.account(.signedOut))
            case .switchAccounts(_, let user): await delegate.handle(.account(.switched(to: Self.hash(user.recordName))))
            @unknown default: break
            }
        case .fetchedDatabaseChanges(let changes):
            for deletion in changes.deletions {
                guard let zone = SoundSyncZone(rawValue: deletion.zoneID.zoneName) else { continue }
                let removal: SoundSyncZoneRemoval = deletion.reason == .encryptedDataReset ? .encryptedDataReset : .deleted
                await delegate.handle(.zoneRemoved(zone, removal))
            }
        case .fetchedRecordZoneChanges(let changes):
            let modified = changes.modifications.compactMap { Self.record(from: $0.record) }
            let deleted = changes.deletions.compactMap { SoundSyncRecordID(name: $0.recordID.recordName) }
            if !modified.isEmpty || !deleted.isEmpty { await delegate.handle(.fetched(modified: modified, deleted: deleted)) }
        case .sentDatabaseChanges(let changes):
            for failure in changes.failedZoneSaves {
                SoundSyncLog.error("Couldn’t create the \(failure.zone.zoneID.zoneName) zone: \(failure.error.localizedDescription)")
            }
        case .sentRecordZoneChanges(let changes):
            var failedSaves: [SoundSyncSendFailure] = []
            for failed in changes.failedRecordSaves {
                guard let id = SoundSyncRecordID(name: failed.record.recordID.recordName) else { continue }
                let failure = Self.failure(failed.error)
                if failure == .zoneMissing {
                    syncEngine.state.add(pendingDatabaseChanges: [.saveZone(CKRecordZone(zoneID: failed.record.recordID.zoneID))])
                }
                failedSaves.append(SoundSyncSendFailure(recordID: id, failure: failure,
                                                        serverRecord: failed.error.serverRecord.flatMap(Self.record(from:))))
            }
            let failedDeletes = changes.failedRecordDeletes.compactMap { recordID, error -> SoundSyncSendFailure? in
                SoundSyncRecordID(name: recordID.recordName).map { SoundSyncSendFailure(recordID: $0, failure: Self.failure(error)) }
            }
            await delegate.handle(.sent(saved: changes.savedRecords.compactMap(Self.record(from:)),
                                        deleted: changes.deletedRecordIDs.compactMap { SoundSyncRecordID(name: $0.recordName) },
                                        failedSaves: failedSaves, failedDeletes: failedDeletes))
        case .willFetchChanges: await delegate.handle(.activity(.willFetch))
        case .didFetchChanges: await delegate.handle(.activity(.didFetch))
        case .willSendChanges: await delegate.handle(.activity(.willSend))
        case .didSendChanges: await delegate.handle(.activity(.didSend))
        default: break
        }
    }

    func nextRecordZoneChangeBatch(_ context: CKSyncEngine.SendChangesContext,
                                   syncEngine: CKSyncEngine) async -> CKSyncEngine.RecordZoneChangeBatch? {
        guard isCurrent(syncEngine), let delegate else { return nil }
        let scope = context.options.scope
        var unknown: [CKSyncEngine.PendingRecordZoneChange] = []
        var pending: [SoundSyncPendingChange] = []
        for change in syncEngine.state.pendingRecordZoneChanges where scope.contains(change) {
            if let mapped = Self.pending(change) { pending.append(mapped) } else { unknown.append(change) }
        }
        if !unknown.isEmpty { syncEngine.state.remove(pendingRecordZoneChanges: unknown) }
        guard !pending.isEmpty else { return nil }
        let batch = await delegate.nextBatch(for: pending)
        guard !batch.isEmpty else { return nil }
        return CKSyncEngine.RecordZoneChangeBatch(recordsToSave: batch.saves.map(Self.ckRecord),
                                                  recordIDsToDelete: batch.deletes.map(Self.recordID),
                                                  atomicByZone: false)
    }

    func nextFetchChangesOptions(_ context: CKSyncEngine.FetchChangesContext,
                                 syncEngine: CKSyncEngine) async -> CKSyncEngine.FetchChangesOptions {
        var options = context.options
        options.scope = .zoneIDs([Self.zoneID(.library)])
        return options
    }

    // MARK: Conversion

    private static func pending(_ change: SoundSyncPendingChange) -> CKSyncEngine.PendingRecordZoneChange {
        switch change {
        case .save(let id): .saveRecord(recordID(id))
        case .delete(let id): .deleteRecord(recordID(id))
        }
    }

    private static func pending(_ change: CKSyncEngine.PendingRecordZoneChange) -> SoundSyncPendingChange? {
        switch change {
        case .saveRecord(let id): SoundSyncRecordID(name: id.recordName).map { .save($0) }
        case .deleteRecord(let id): SoundSyncRecordID(name: id.recordName).map { .delete($0) }
        @unknown default: nil
        }
    }

    static func record(from record: CKRecord) -> SoundSyncRecord? {
        guard let id = SoundSyncRecordID(name: record.recordID.recordName),
              record.recordID.zoneID.zoneName == id.zone.rawValue,
              record.recordType == id.kind.recordType else { return nil }
        var value = SoundSyncRecord(id: id, systemFields: systemFields(of: record), changeTag: record.recordChangeTag)
        let fields = record.encryptedValues
        for field in SoundSyncField.allCases {
            switch fields[field.rawValue] {
            case let text as String: value[field] = .string(text)
            case let data as Data: value[field] = .data(data)
            case let date as Date: value[field] = .date(date)
            case let number as Int64: value[field] = .int(number)
            case let number as NSNumber: value[field] = .int(number.int64Value)
            default: break
            }
        }
        return value
    }

    static func ckRecord(_ record: SoundSyncRecord) -> CKRecord {
        let id = recordID(record.id)
        let value = record.systemFields.flatMap(decodeSystemFields).flatMap { $0.recordID == id ? $0 : nil }
            ?? CKRecord(recordType: record.id.kind.recordType, recordID: id)
        for (key, field) in record.fields {
            switch field {
            case .string(let text): value.encryptedValues[key] = text
            case .int(let number): value.encryptedValues[key] = number
            case .date(let date): value.encryptedValues[key] = date
            case .data(let data): value.encryptedValues[key] = data
            }
        }
        if let asset = record.asset { value[assetKey] = CKAsset(fileURL: asset) }
        return value
    }

    static func systemFields(of record: CKRecord) -> Data {
        let coder = NSKeyedArchiver(requiringSecureCoding: true)
        record.encodeSystemFields(with: coder)
        coder.finishEncoding()
        return coder.encodedData
    }

    static func decodeSystemFields(_ data: Data) -> CKRecord? {
        guard !data.isEmpty, let coder = try? NSKeyedUnarchiver(forReadingFrom: data) else { return nil }
        coder.requiresSecureCoding = true
        defer { coder.finishDecoding() }
        return CKRecord(coder: coder)
    }

    static func hash(_ recordName: String) -> String {
        String(SHA256.hash(data: Data(recordName.utf8)).map { String(format: "%02x", $0) }.joined().prefix(32))
    }

    static func failure(_ error: Error) -> SoundSyncFailure {
        if let failure = error as? SoundSyncFailure { return failure }
        guard let error = error as? CKError else { return .permanent(error.localizedDescription) }
        switch error.code {
        case .serverRecordChanged: return .conflict
        case .unknownItem: return .missingOnServer
        case .zoneNotFound, .userDeletedZone: return .zoneMissing
        case .quotaExceeded: return .quotaExceeded
        case .networkFailure, .networkUnavailable: return .network
        case .notAuthenticated: return .notSignedIn
        // Too much in one request: the engine halves its batches, and a record that fails alone is too large.
        case .limitExceeded: return .limitExceeded
        case .zoneBusy, .serviceUnavailable, .requestRateLimited, .operationCancelled,
             .batchRequestFailed, .assetFileModified, .assetFileNotFound, .serverResponseLost:
            return .retryLater
        case .assetNotAvailable: return .missingOnServer
        default: return .permanent(error.localizedDescription)
        }
    }
}
