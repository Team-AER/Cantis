import Foundation

/// What the sync engine remembers between launches, in `ledger.json` beside the transport's state. It holds no music:
/// record names, change tags, hashes of what the server has, and the decisions still to carry out.
struct SoundSyncLedger: Codable, Sendable {
    /// What a record looked like on the server, and locally, the last time this device knew.
    struct Entry: Codable, Sendable, Equatable {
        var sound: UUID
        /// The server's system fields from the last save or fetch. Nil until the record has been on the server.
        var systemFields: Data?
        /// The change tag of the server copy this device last saw or saved.
        var serverTag: String?
        /// Hash of the payload the server has, as this device last saw it. A file record uses `SoundSyncLedger.fileHash`.
        var serverHash: String?
        var serverEditedAt: Date?
        /// Hash of the local value the last time the engine looked, and when it changed to that.
        var localHash: String?
        var localEditedAt: Date?
        /// The size of the file a clip or version record describes.
        var size: Int64?
        /// The payloads behind those hashes, for a field-by-field merge when both sides changed a record.
        var serverPayload: Data?
        var localPayload: Data?
        /// When each top-level payload field last changed: on the server's copy, and in edits here not yet sent.
        var serverFieldEdits: [String: Date]?
        var fieldEdits: [String: Date]?

        var isOnServer: Bool { systemFields != nil }
        var isDirty: Bool { localHash != nil && localHash != serverHash }
    }

    /// Why sync is paused until the musician decides.
    enum Hold: String, Codable, Sendable {
        case accountChanged, iCloudDataRemoved
    }

    static let fileHash = "file"
    static let fileName = "ledger.json"

    var account: String?
    var transportState: Data?
    var records: [String: Entry] = [:]
    /// Records deleted on this device, by name. A fetched change to one of them is stale: the delete wins.
    var tombstones: [String: Tombstone] = [:]
    /// Changes from iCloud that can't be applied yet: a clip or version whose sound hasn't arrived, or a delete that
    /// waits for a training run to let go of its sound.
    var deferred: [String: Deferred] = [:]
    /// Changes held back after iCloud said it was full, sent again on the next sync instead of in a tight loop.
    var parked: Set<SoundSyncPendingChange> = []
    /// File records iCloud refused as too large, or that are over `maximumUploadBytes`. They stay on this device.
    var refused: Set<String> = []
    /// Records a save found missing on the server. Not deleted here: the next fetch says whether another device
    /// deleted them (a real delete arrives in the change feed); if it doesn't, they are saved again as new.
    var unconfirmed: Set<String> = []
    /// Sounds the musician let sync again after another device had deleted them, and when: sent as `recreatedAt`.
    var recreated: [UUID: Date] = [:]
    var lastSync: Date?
    /// Where the last catch-up read of the library zone ended (an archived `CKServerChangeToken`).
    var catchUpToken: Data?
    var hold: Hold?

    struct Tombstone: Codable, Sendable, Equatable {
        var sound: UUID
        var at: Date
    }

    struct Deferred: Codable, Sendable {
        var record: SoundSyncRecord?
        var deletion: SoundSyncRecordID?
        var since: Date
    }

    func entries(of sound: UUID) -> [(name: String, entry: Entry)] {
        records.filter { $0.value.sound == sound }.map { ($0.key, $0.value) }
    }

    /// Forget everything about the server, keeping nothing that ties this device to an account's records.
    mutating func resetServerKnowledge() {
        transportState = nil
        catchUpToken = nil
        records = [:]
        tombstones = [:]
        deferred = [:]
        parked = []
        refused = []
        unconfirmed = []
        lastSync = nil
    }

    static func load(from folder: URL) -> SoundSyncLedger {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent(fileName)),
              let value = try? JSONDecoder().decode(SoundSyncLedger.self, from: data) else { return SoundSyncLedger() }
        return value
    }

    func save(to folder: URL) throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try JSONEncoder().encode(self).write(to: folder.appendingPathComponent(Self.fileName), options: .atomic)
    }
}
