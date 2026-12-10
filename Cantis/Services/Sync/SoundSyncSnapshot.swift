import Foundation
import os

/// Where one recording's or version's file is, for the UI to show beside it.
enum SoundSyncItemState: Sendable, Equatable {
    /// Not in iCloud: sync is off, the sound is kept on this device, or the file hasn't been queued yet.
    case onThisDeviceOnly
    /// Waiting to upload or uploading. iCloud reports an upload only when it finishes, so `sent` stays 0 until then.
    case sending(sent: Int64, total: Int64)
    case inCloudAndHere
    /// Known from iCloud, not downloaded to this device. `size` is the file's size when known.
    case inCloudOnly(size: Int64?)
    case downloading(received: Int64, total: Int64)
    case failed(SoundSyncItemFailure)
}

enum SoundSyncItemFailure: Sendable, Equatable {
    case network
    case storageFull
    /// The device that made it hasn't finished uploading it.
    case notUploadedYet
    case tooLarge
    /// The file from iCloud failed a check and was discarded. Asking for it again retries.
    case damaged(String)
    /// The file is neither on this device nor in iCloud.
    case missing

    var message: String {
        switch self {
        case .network: "Waiting for a connection."
        case .storageFull: "iCloud storage is full."
        case .notUploadedYet: "Still uploading from another device."
        case .tooLarge: "Too large for iCloud, so it stays on this device."
        case .damaged(let reason): reason
        case .missing: "Not on this device or in iCloud."
        }
    }
}

struct SoundSyncSoundState: Sendable, Equatable {
    /// The musician chose "Keep only on this device" for this sound.
    var keepOnThisDevice = false
    /// The sound's record is in iCloud.
    var inCloud = false
    /// The sound came from the iCloud account that was signed in before this one. It stays on this device and out of
    /// this account until the musician lets it sync (`setKeepOnThisDevice(false, …)`).
    var fromAnotherAccount = false
    /// Another device deleted the sound, but this one had recordings or versions that never reached iCloud, so it
    /// kept the sound with that work, on this device only. Letting it sync again uploads it as it is here.
    var keptAfterDeleteElsewhere = false
    /// Recordings and versions another device deleted that this one kept, because their file never reached iCloud.
    /// Each shows as `.onThisDeviceOnly`.
    var itemsKeptAfterDeleteElsewhere: Set<UUID> = []
}

enum SoundSyncStatus: Sendable, Equatable {
    case off
    case unavailable(SoundSyncUnavailable)
    case syncing(SoundSyncProgress)
    case upToDate(Date?)
}

struct SoundSyncProgress: Sendable, Equatable {
    var changesToSend = 0
    var bytesToSend: Int64 = 0
    var downloads = 0
    var bytesToReceive: Int64 = 0
    var bytesReceived: Int64 = 0
}

/// What this device's sounds take in iCloud, as far as this device knows.
struct SoundSyncCloudSummary: Sendable, Equatable {
    var sounds = 0
    var recordings = 0
    var versions = 0
    var bytes: Int64 = 0
}

/// A version that came from another device. The UI animates it once and then calls `SoundSync.consumeArrival`.
struct SoundSyncArrival: Sendable, Equatable, Identifiable {
    let id: UUID
    let sound: UUID
    let name: String
}

struct SoundSyncSnapshot: Sendable, Equatable {
    var status: SoundSyncStatus = .off
    var items: [UUID: SoundSyncItemState] = [:]
    var sounds: [UUID: SoundSyncSoundState] = [:]
    var cloud = SoundSyncCloudSummary()
    var arrivals: [SoundSyncArrival] = []
    /// Bumps whenever a change from iCloud lands in the library, so views that list sounds reload.
    var revision = 0
}

/// Counters and ledger facts for diagnosing sync: what this launch sent and received, and what is still waiting.
struct SoundSyncDiagnostics: Sendable {
    /// Records iCloud accepted from this device this launch, and how many of them were files, with their bytes.
    var recordsSaved = 0
    var filesUploaded = 0
    var bytesUploaded: Int64 = 0
    var recordsDeleted = 0
    var downloadsCompleted = 0
    var bytesDownloaded: Int64 = 0
    /// Progress callbacks seen for each download.
    var progressReports: [UUID: Int] = [:]
    var lastError: String?
    var pendingChanges = 0
    var connected = false
    var unavailable: SoundSyncUnavailable?
    var dirtyRecords = 0
    var parked = 0
    var refused = 0
    var unconfirmed = 0
    /// Deletes made here that iCloud hasn't confirmed yet.
    var awaitingDelete = 0
    /// Records the ledger knows are in iCloud, by sound.
    var onServer: [UUID: Int] = [:]
}

/// Sync's log lines. Never the names of sounds, only IDs and outcomes.
enum SoundSyncLog {
    private static let logger = Logger(subsystem: "app.aer.cantis", category: "Sync")

    static func info(_ message: String) {
        logger.info("\(message, privacy: .public)")
        mirror(message, error: false)
    }

    static func error(_ message: String) {
        logger.error("\(message, privacy: .public)")
        mirror(message, error: true)
    }

    private static func mirror(_ message: String, error: Bool) {
        #if os(macOS)
        Task { @MainActor in
            if error { AppLogger.shared.error("Sync: \(message)", category: .network) }
            else { AppLogger.shared.info("Sync: \(message)", category: .network) }
        }
        #endif
    }
}
