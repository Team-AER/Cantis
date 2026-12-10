import CryptoKit
import Foundation

/// The two record zones sound sync keeps in the musician's private iCloud database.
enum SoundSyncZone: String, Sendable, Codable, CaseIterable {
    /// Sounds, recordings and versions as small records. Every device fetches this zone whole.
    case library = "Sounds"
    /// One record per file, holding a recording or a version file as an asset. Never fetched as a zone: a device
    /// asks for one file at a time, which is how iPhone and iPad download on demand.
    case files = "SoundFiles"
}

enum SoundSyncRecordKind: String, Sendable, Codable, CaseIterable {
    case sound, clip, version, clipFile, versionFile

    var recordType: String {
        switch self {
        case .sound: "Sound"
        case .clip: "SoundClip"
        case .version: "SoundVersion"
        case .clipFile, .versionFile: "SoundFile"
        }
    }

    var zone: SoundSyncZone { isFile ? .files : .library }
    var isFile: Bool { self == .clipFile || self == .versionFile }
    /// The record name's prefix: lower case, no dashes, so the name splits at its first dash.
    var prefix: String { rawValue.lowercased() }

    /// Applied in this order, so a parent arrives before its children.
    var order: Int {
        switch self {
        case .sound: 0
        case .clip: 1
        case .version: 2
        case .clipFile: 3
        case .versionFile: 4
        }
    }

    /// The file record of a clip or version, and the item record of a file.
    var file: SoundSyncRecordKind? { self == .clip ? .clipFile : self == .version ? .versionFile : nil }
    var item: SoundSyncRecordKind? { self == .clipFile ? .clip : self == .versionFile ? .version : nil }
}

/// A record's identity: its kind and the UUID of the sound, clip or version it describes. The record name is derived
/// from both, so a record from iCloud can never name a path or another kind of thing.
struct SoundSyncRecordID: Hashable, Codable, Sendable, CustomStringConvertible {
    let kind: SoundSyncRecordKind
    let id: UUID

    init(_ kind: SoundSyncRecordKind, _ id: UUID) {
        self.kind = kind
        self.id = id
    }

    init?(name: String) {
        guard let dash = name.firstIndex(of: "-"),
              let kind = SoundSyncRecordKind.allCases.first(where: { $0.prefix == name[..<dash] }),
              let id = UUID(uuidString: String(name[name.index(after: dash)...])),
              "\(kind.prefix)-\(id.uuidString)" == name else { return nil }
        self.init(kind, id)
    }

    var name: String { "\(kind.prefix)-\(id.uuidString)" }
    var zone: SoundSyncZone { kind.zone }
    var description: String { name }

    var fileRecord: SoundSyncRecordID? { kind.file.map { SoundSyncRecordID($0, id) } }
}

enum SoundSyncValue: Sendable, Equatable, Codable {
    case string(String)
    case int(Int64)
    case date(Date)
    case data(Data)

    var string: String? { if case .string(let value) = self { value } else { nil } }
    var int: Int64? { if case .int(let value) = self { value } else { nil } }
    var date: Date? { if case .date(let value) = self { value } else { nil } }
    var data: Data? { if case .data(let value) = self { value } else { nil } }
}

/// A record as the engine sees it, apart from CloudKit. The transport turns it into a `CKRecord` and back.
struct SoundSyncRecord: Sendable, Codable {
    var id: SoundSyncRecordID
    var fields: [String: SoundSyncValue] = [:]
    /// The file to upload with a file record, or the downloaded copy of one. Never persisted.
    var asset: URL?
    /// The server's system fields the record was last seen with, which carry its change tag. Opaque to the engine:
    /// it keeps the latest and hands them back with the next save, so the server can spot a concurrent change.
    var systemFields: Data?
    /// The server's change tag for this version of the record, when it came from the server. Lets the engine tell a
    /// fetched record it already knows (such as its own save coming back) from a new change.
    var changeTag: String?

    init(id: SoundSyncRecordID, fields: [String: SoundSyncValue] = [:], asset: URL? = nil, systemFields: Data? = nil,
         changeTag: String? = nil) {
        self.id = id
        self.fields = fields
        self.asset = asset
        self.systemFields = systemFields
        self.changeTag = changeTag
    }

    private enum CodingKeys: String, CodingKey { case id, fields, systemFields, changeTag }

    subscript(_ field: SoundSyncField) -> SoundSyncValue? {
        get { fields[field.rawValue] }
        set { fields[field.rawValue] = newValue }
    }
}

/// Record fields. Payloads are the app's own Codable values as JSON, so fields added to `SoundProject`,
/// `SoundSourceClip` or `SoundVersion` travel without a schema change.
enum SoundSyncField: String, CaseIterable {
    /// JSON of the sound (without clips and versions), clip or version.
    case payload
    /// The UUID of the sound a clip, version or file belongs to.
    case sound
    /// When the payload was last edited, on the device that edited it. Only breaks a tie between two edits the server
    /// saw as concurrent; the server's change tags decide everything else.
    case editedAt
    /// A sound's latest change of any kind, for the library's order.
    case updatedAt
    /// When the musician let a sound sync again on a device that had kept it after another device deleted it. A
    /// device whose delete is older than this takes the sound back instead of deleting it again.
    case recreatedAt
    /// The size in bytes of a clip's or version's file.
    case size
    /// The SHA-256 of a file record's asset, as uploaded.
    case sha256
    /// The payload schema, so a future format can be told apart.
    case schema
    /// When each top-level field of the payload last changed, as JSON of field name to seconds since 2001. Lets two
    /// devices that changed different fields of one record (a rename here, a new active version there) keep both.
    case fieldEdits
}
// CloudKit stores every one of these fields encrypted (`CKRecord.encryptedValues`). Nothing is queried: the engine
// reads zones through change feeds and records by name, so no field needs an index.

/// The canonical JSON and hash of payloads, and the checks applied to anything that arrives from iCloud.
enum SoundSyncPayload {
    static let schema: Int64 = 1
    static let maximumPayloadBytes = 512 * 1024
    static let maximumClipBytes: Int64 = 1024 * 1024 * 1024
    static let maximumClipDuration: TimeInterval = 6 * 60 * 60
    static let maximumCaptionLength = 2_000
    static let maximumSoundNameLength = 200

    static func encode<T: Encodable>(_ value: T) throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return try encoder.encode(value)
    }

    static func hash(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// A sound's own record: its name, choices and press count, without its clips and versions, which have
    /// records of their own, and without the time it was last touched, which merges separately.
    static func soundHeader(_ project: SoundProject) -> SoundProject {
        var header = project
        header.clips = []
        header.versions = []
        header.updatedAt = Date(timeIntervalSinceReferenceDate: 0)
        return header
    }

    static func soundPayload(_ project: SoundProject) throws -> Data { try encode(soundHeader(project)) }

    struct Invalid: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }

    private static func payload(of record: SoundSyncRecord) throws -> Data {
        guard let data = record[.payload]?.data, data.count <= maximumPayloadBytes else { throw Invalid("missing or oversized payload") }
        return data
    }

    static func soundID(of record: SoundSyncRecord) -> UUID? {
        if record.id.kind == .sound { return record.id.id }
        return record[.sound]?.string.flatMap(UUID.init)
    }

    /// A sound from iCloud: someone else's data until checked.
    static func sound(from record: SoundSyncRecord) throws -> SoundProject {
        var value = try JSONDecoder().decode(SoundProject.self, from: payload(of: record))
        guard value.id == record.id.id else { throw Invalid("sound record names another sound") }
        value.name = try SoundLibraryStore.cleanName(String(value.name.prefix(maximumSoundNameLength)))
        guard (0...1_000_000).contains(value.pressings) else { throw Invalid("press count out of range") }
        return soundHeader(value)
    }

    static func clip(from record: SoundSyncRecord) throws -> SoundSourceClip {
        var value = try JSONDecoder().decode(SoundSourceClip.self, from: payload(of: record))
        guard value.id == record.id.id else { throw Invalid("clip record names another clip") }
        // The extension becomes part of a file name: it must be the short alphanumeric kind this app writes.
        guard value.fileExtension == SoundLibraryStore.safeExtension(value.fileExtension) else { throw Invalid("unsafe file extension") }
        guard value.duration.isFinite, value.duration > 0, value.duration <= maximumClipDuration else { throw Invalid("duration out of range") }
        guard value.checksum.count == 64, value.checksum.allSatisfy(\.isHexDigit) else { throw Invalid("bad checksum") }
        guard value.originalName.count <= 255 else { throw Invalid("name too long") }
        if let start = value.excerptStart, !(start.isFinite && (0...value.latestExcerptStart).contains(start)) { value.excerptStart = nil }
        value.caption = String(value.caption.prefix(maximumCaptionLength))
        return value
    }

    static func version(from record: SoundSyncRecord) throws -> SoundVersion {
        let value = try JSONDecoder().decode(SoundVersion.self, from: payload(of: record))
        guard value.id == record.id.id else { throw Invalid("version record names another version") }
        let rank = (1...256).contains(value.rank) ? value.rank : SoundTrainingRecipe.rank
        let alpha = value.alpha.isFinite && value.alpha > 0 && value.alpha <= 4_096 ? value.alpha : Double(SoundTrainingRecipe.alpha)
        var bounded = value.bounded(rank: rank, alpha: alpha)
        bounded.number = (0...1_000_000).contains(value.number) ? value.number : 0
        return bounded
    }

    static func fileSize(of record: SoundSyncRecord) -> Int64? {
        record[.size]?.int.flatMap { $0 >= 0 ? $0 : nil }
    }

    /// The payload as this build writes it after decoding and checking it, or nil when it fails its checks. Hashing
    /// this rather than the bytes received means fields from a newer build never read as a local edit.
    static func canonical(_ record: SoundSyncRecord) -> Data? {
        switch record.id.kind {
        case .sound: (try? sound(from: record)).flatMap { try? encode($0) }
        case .clip: (try? clip(from: record)).flatMap { try? encode($0) }
        case .version: (try? version(from: record)).flatMap { try? encode($0) }
        case .clipFile, .versionFile: nil
        }
    }

    static func canonical(_ payload: Data, for id: SoundSyncRecordID) -> Data? {
        var record = SoundSyncRecord(id: id)
        record[.payload] = .data(payload)
        return canonical(record)
    }

    static func fieldEdits(of record: SoundSyncRecord) -> [String: Date] {
        guard let data = record[.fieldEdits]?.data, data.count <= 64 * 1024,
              let seconds = try? JSONDecoder().decode([String: Double].self, from: data) else { return [:] }
        return seconds.filter(\.value.isFinite).mapValues { Date(timeIntervalSinceReferenceDate: $0) }
    }

    static func encodeFieldEdits(_ edits: [String: Date]) -> Data? {
        try? encode(edits.mapValues(\.timeIntervalSinceReferenceDate))
    }

    private static func object(_ data: Data?) -> [String: Any]? {
        data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
    }

    private static func same(_ a: Any?, _ b: Any?) -> Bool {
        switch (a, b) {
        case (nil, nil): return true
        case (let a?, let b?):
            return (try? JSONSerialization.data(withJSONObject: [a], options: [.sortedKeys]))
                == (try? JSONSerialization.data(withJSONObject: [b], options: [.sortedKeys]))
        default: return false
        }
    }

    /// The top-level fields that differ between two payloads. Every field, when there's nothing to compare with.
    static func changedFields(from old: Data?, to new: Data) -> Set<String> {
        guard let after = object(new) else { return [] }
        guard let before = object(old) else { return Set(after.keys) }
        return Set(before.keys).union(after.keys).filter { !same(before[$0], after[$0]) }
    }

    /// A three-way merge of one record: each top-level field changed on only one side since `base` takes that side;
    /// a field changed on both takes the later edit, and the server's on a tie.
    static func merge(base: Data?, local: Data, remote: Data, localEdits: [String: Date], remoteEdits: [String: Date],
                      localFallback: Date, remoteFallback: Date) -> Data? {
        guard let mine = object(local), let theirs = object(remote) else { return nil }
        let common = object(base) ?? [:]
        var merged = theirs
        for key in Set(mine.keys).union(theirs.keys) where !same(mine[key], common[key]) {
            let theyChanged = !same(theirs[key], common[key])
            if !theyChanged || (localEdits[key] ?? localFallback) > (remoteEdits[key] ?? remoteFallback) {
                merged[key] = mine[key]
            }
        }
        return try? JSONSerialization.data(withJSONObject: merged, options: [.sortedKeys])
    }
}
