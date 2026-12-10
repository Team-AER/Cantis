import Foundation

/// The seam between the sync engine and CloudKit. `CloudKitSoundTransport` wraps `CKSyncEngine`; the tests use an
/// in-memory server shared by several simulated devices. The shape follows `CKSyncEngine`: the transport keeps the
/// list of pending changes and persists it in its state, asks the delegate for the records when it sends, and
/// reports what happened as events. The delegate decides everything else.
protocol SoundSyncTransport: AnyObject, Sendable {
    /// The iCloud account this transport would sync with, or why it can't.
    func account() async -> SoundSyncAccount
    /// Begin syncing from a state the delegate saved from an earlier `.state` event, or from scratch.
    func start(state: Data?, delegate: any SoundSyncTransportDelegate) async
    /// Stop syncing and cancel work in flight. Pending changes stay in the state.
    func stop() async
    func add(_ changes: [SoundSyncPendingChange]) async
    func remove(_ changes: [SoundSyncPendingChange]) async
    func pendingChanges() async -> [SoundSyncPendingChange]
    /// Send pending changes now. `CKSyncEngine` also sends on its own schedule.
    func sendChanges() async throws
    /// Fetch changes to the library zone now. The files zone is never fetched as a zone.
    func fetchChanges() async throws
    /// The library zone's changes since `token` (an earlier result's), read from the server directly. Nil when the
    /// zone isn't there yet. `CKSyncEngine` asks the server what changed only after a push or on the system's own
    /// schedule, so without this, what other devices did while the app was closed or sync was off could stay unseen.
    func libraryChanges(since token: Data?) async throws -> SoundSyncLibraryChanges?
    /// Fetch records of the library zone by ID, for a sound this device lost track of. Missing records are left out.
    func records(for ids: [SoundSyncRecordID]) async throws -> [SoundSyncRecord]
    /// Fetch one file record with its asset, copied into `folder` before the fetch completes (CloudKit may purge its
    /// own copy once it does). `discretionary` is true for downloads sync starts by itself, false for one the
    /// musician asked for. `progress` reports the fraction received.
    func download(_ id: SoundSyncRecordID, into folder: URL, discretionary: Bool,
                  progress: @escaping @Sendable (Double) -> Void) async throws -> SoundSyncRecord
}

protocol SoundSyncTransportDelegate: AnyObject, Sendable {
    /// The records for some of `pending`, in one batch. Changes the delegate can't build any more it removes itself.
    func nextBatch(for pending: [SoundSyncPendingChange]) async -> SoundSyncBatch
    func handle(_ event: SoundSyncTransportEvent) async
}

enum SoundSyncPendingChange: Hashable, Sendable, Codable {
    case save(SoundSyncRecordID)
    case delete(SoundSyncRecordID)

    var recordID: SoundSyncRecordID {
        switch self {
        case .save(let id), .delete(let id): id
        }
    }

    var isDelete: Bool { if case .delete = self { true } else { false } }
}

/// What changed in the library zone since a token. Without a token, every record and no deletions.
struct SoundSyncLibraryChanges: Sendable {
    var modified: [SoundSyncRecord]
    var deleted: [SoundSyncRecordID]
    var token: Data?
}

struct SoundSyncBatch: Sendable {
    var saves: [SoundSyncRecord] = []
    var deletes: [SoundSyncRecordID] = []
    var isEmpty: Bool { saves.isEmpty && deletes.isEmpty }
}

/// Why a save or delete failed, in the terms the engine acts on.
enum SoundSyncFailure: Error, Sendable, Equatable {
    /// The server has a newer copy (its change tag moved on). The server's record comes with the failure.
    case conflict
    /// The record is no longer on the server: another device deleted it.
    case missingOnServer
    /// The zone is gone: the transport recreates it.
    case zoneMissing
    case quotaExceeded
    case network
    case notSignedIn
    /// Busy, rate limited or cancelled: try again later.
    case retryLater
    /// The record or its asset is larger than iCloud accepts.
    case tooLarge
    /// The request as a whole was larger than iCloud accepts (`CKError.limitExceeded`). The engine sends smaller
    /// batches; a single record that still fails is `tooLarge`.
    case limitExceeded
    case permanent(String)
}

extension SoundSyncFailure: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .conflict: "iCloud has a newer copy."
        case .missingOnServer: "It’s no longer in iCloud."
        case .zoneMissing: "Cantis’ iCloud data is missing."
        case .quotaExceeded: "iCloud storage is full."
        case .network: "Waiting for a connection."
        case .notSignedIn: "Sign in to iCloud to sync sounds."
        case .retryLater: "iCloud is busy. Cantis will try again."
        case .tooLarge: "Too large for iCloud."
        case .limitExceeded: "Too much to send to iCloud at once."
        case .permanent(let reason): reason
        }
    }
}

struct SoundSyncSendFailure: Sendable {
    var recordID: SoundSyncRecordID
    var failure: SoundSyncFailure
    /// The server's copy, for a conflict.
    var serverRecord: SoundSyncRecord?
}

/// Why sync can't run. Shown to the musician in plain words by the UI.
enum SoundSyncUnavailable: String, Sendable, Codable, Equatable {
    case notSignedIn
    /// Parental controls or device management don't allow iCloud for this app.
    case restricted
    /// This build has no iCloud entitlement (a `swift build` binary, or a build signed without the capability).
    case notInThisBuild
    case storageFull
    case network
    /// iCloud couldn't say: often right after sign-in. Sync tries again.
    case temporarilyUnavailable
    /// Another iCloud account signed in on this device. Sync waits for the musician to choose.
    case accountChanged
    /// The musician removed Cantis' data from iCloud. Sync stays off here until turned on again.
    case iCloudDataRemoved
}

enum SoundSyncAccount: Sendable, Equatable {
    /// `user` is a hash of the iCloud user record name: enough to tell accounts apart, nothing more.
    case available(user: String)
    case unavailable(SoundSyncUnavailable)
}

enum SoundSyncAccountChange: Sendable, Equatable {
    case signedIn(user: String)
    case signedOut
    case switched(to: String)
}

enum SoundSyncZoneRemoval: Sendable, Equatable {
    /// The zone was deleted, or the musician deleted the app's data in iCloud settings.
    case deleted
    /// The musician reset their end-to-end encrypted data: the records are gone and can be uploaded again.
    case encryptedDataReset
}

enum SoundSyncActivity: Sendable, Equatable {
    case willFetch, didFetch, willSend, didSend
}

enum SoundSyncTransportEvent: Sendable {
    /// Persist this and pass it to the next `start`.
    case state(Data)
    case account(SoundSyncAccountChange)
    case fetched(modified: [SoundSyncRecord], deleted: [SoundSyncRecordID])
    case zoneRemoved(SoundSyncZone, SoundSyncZoneRemoval)
    case sent(saved: [SoundSyncRecord], deleted: [SoundSyncRecordID],
              failedSaves: [SoundSyncSendFailure], failedDeletes: [SoundSyncSendFailure])
    case activity(SoundSyncActivity)
}
