import CryptoKit
import Foundation
import Synchronization

/// How a personal sound version's adapter file names the built-in model it tunes.
///
/// Every version written now uses `format` and records its model under `modelKey`. Fast versions written before a
/// sound could tune more than one model use `legacyFormat`, have no model key, and keep loading as Fast.
enum SoundAdapter {
    static let format = "cantis-lora-v2"
    static let legacyFormat = "cantis-turbo-lora-v1"
    static let checkpointFormat = "cantis-lora-checkpoint-v2"
    static let legacyCheckpointFormat = "cantis-turbo-checkpoint-v1"
    static let formatKey = "format"
    static let modelKey = "model"
    static let baseIdentityKey = "baseIdentity"

    /// The built-in models a sound can tune. XL variants and custom models can't.
    static let tunableModels: [DiTVariant] = [.turbo, .sft, .base]
    /// The recipe's rank and the largest alpha it writes (`SoundTrainingRecipe`). A file claiming a larger alpha would
    /// scale its update beyond anything training produces, so it isn't a version.
    static let rank = 8
    static let maximumAlpha: Float = 16

    static func isValidAlpha(_ alpha: Float) -> Bool { alpha.isFinite && alpha > 0 && alpha <= maximumAlpha }

    static func canTune(_ model: DiTVariant) -> Bool { tunableModels.contains(model) }

    /// The model a version file tunes, or nil when its header isn't a version Cantis can use.
    static func model(in metadata: [String: String]) -> DiTVariant? {
        switch metadata[formatKey] {
        case legacyFormat: return .turbo
        case format: return metadata[modelKey].flatMap(DiTVariant.init(rawValue:)).flatMap { canTune($0) ? $0 : nil }
        default: return nil
        }
    }

    /// The model a training checkpoint belongs to. Checkpoints of runs paused before this were all Fast.
    static func checkpointModel(in metadata: [String: String]) -> DiTVariant? {
        switch metadata[formatKey] {
        case legacyCheckpointFormat: return .turbo
        case checkpointFormat: return metadata[modelKey].flatMap(DiTVariant.init(rawValue:)).flatMap { canTune($0) ? $0 : nil }
        default: return nil
        }
    }

    /// The model name a version file's header declares, exactly as written (`turbo` for Fast files that predate the
    /// key), whether or not this build knows it. Nil when the file has no version header. Sync compares it with the
    /// version's record (`SoundVersion.modelName`) before trusting a downloaded file.
    static func declaredModelName(at url: URL) throws -> String? {
        let metadata = try SafetensorsReader(url: url).metadata
        switch metadata[formatKey] {
        case legacyFormat: return DiTVariant.turbo.rawValue
        case format: return metadata[modelKey]
        default: return nil
        }
    }

    /// The tunable model a version file's header declares, or nil when it declares none or one this build can't tune.
    static func model(at url: URL) throws -> DiTVariant? {
        model(in: try SafetensorsReader(url: url).metadata)
    }

    /// The header keys that say what a new file is.
    static func header(for model: DiTVariant, checkpoint: Bool) -> [String: String] {
        [formatKey: checkpoint ? checkpointFormat : format, modelKey: model.rawValue]
    }
}

/// A version file whose tensors the decoder can't use: a missing, misshapen, non-FP32 or non-finite factor, or a header
/// the decoder rejects. Renderers turn it into `SoundAdapterError.damaged` with the sound's and version's names, so a
/// bad version never reads as a broken model pack.
struct SoundAdapterTensorError: Error, Sendable {
    let reason: String
}

/// Why a personal sound can't take part in a render. Every case reads as a plain sentence.
enum SoundAdapterError: LocalizedError, Equatable, Sendable {
    /// The sound has no version for the render's model.
    case notTuned(sound: String, model: DiTVariant)
    /// A custom model is selected. Sounds tune the built-in models only.
    case customModel(sound: String)
    /// The version is listed but its file isn't on this device yet, or has gone.
    case unavailable(sound: String, version: String)
    /// The file was made for another model than the render's.
    case wrongModel(sound: String, version: String, madeFor: DiTVariant?, render: DiTVariant)
    /// The file was made with a different copy of the model than the one installed here.
    case differentBase(sound: String, version: String, model: DiTVariant)
    /// The file isn't a version Cantis can read.
    case damaged(sound: String, version: String)

    var errorDescription: String? {
        switch self {
        case let .notTuned(sound, model):
            "\(sound) isn’t tuned for \(model.plainName) yet."
        case let .customModel(sound):
            "\(sound) works with Fast, Detailed and Exploratory. Choose one of them to use it."
        case let .unavailable(sound, version):
            "\(version) of \(sound) isn’t on this device yet."
        case let .wrongModel(sound, version, madeFor, render):
            "\(version) of \(sound) was made for \(madeFor?.plainName ?? "another model"), not \(render.plainName)."
        case let .differentBase(sound, version, model):
            "\(version) of \(sound) was made with a different copy of the \(model.modelName), so it can’t be used here."
        case let .damaged(sound, version):
            "\(version) of \(sound) is damaged or incomplete."
        }
    }
}

/// One version file a render uses, and the model it must have been made for.
struct SoundAdapterChoice: Sendable, Hashable {
    let soundName: String
    let versionName: String
    let url: URL
    let model: DiTVariant

    /// The checks a render makes before its decoder loads: the file is on this device, is a version, was made for
    /// `model`, and was made on the checkpoint whose SHA-256 is `baseIdentity`. The decoder repeats the header checks.
    @discardableResult
    func check(baseIdentity: String, rank: Int = 8) throws -> SafetensorsReader {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw SoundAdapterError.unavailable(sound: soundName, version: versionName)
        }
        guard let reader = try? SafetensorsReader(url: url),
              reader.metadata["rank"].flatMap(Int.init) == rank,
              let alpha = reader.metadata["alpha"].flatMap(Float.init), SoundAdapter.isValidAlpha(alpha) else {
            throw SoundAdapterError.damaged(sound: soundName, version: versionName)
        }
        let format = reader.metadata[SoundAdapter.formatKey]
        guard format == SoundAdapter.format || format == SoundAdapter.legacyFormat else {
            throw SoundAdapterError.damaged(sound: soundName, version: versionName)
        }
        // A current file naming a model this build can't tune reads as made for another model.
        let madeFor = SoundAdapter.model(in: reader.metadata)
        guard madeFor == model else {
            throw SoundAdapterError.wrongModel(sound: soundName, version: versionName, madeFor: madeFor, render: model)
        }
        guard !baseIdentity.isEmpty, reader.metadata[SoundAdapter.baseIdentityKey] == baseIdentity else {
            throw SoundAdapterError.differentBase(sound: soundName, version: versionName, model: model)
        }
        return reader
    }

    /// Runs `body`, which binds this version (loading a decoder with it), and reports a version the decoder can't use
    /// as `damaged` with this sound's and version's names.
    func binding<T>(_ body: () async throws -> T) async throws -> T {
        do { return try await body() }
        catch is SoundAdapterTensorError { throw SoundAdapterError.damaged(sound: soundName, version: versionName) }
    }
}

/// A personal sound chosen for a render, with every version's file and model, so the render uses the version made
/// for its own model: the one the musician picked when it matches, otherwise the sound's active version for that model.
struct SoundSelection: Sendable, Hashable, Identifiable {
    struct Version: Sendable, Hashable, Identifiable {
        let id: UUID
        let name: String
        let model: DiTVariant
        let url: URL
    }

    let id: UUID
    let name: String
    /// Newest first.
    var versions: [Version]
    /// The version the musician picked. It's used whenever the render's model is the one it was made for.
    var chosenVersionID: UUID?
    /// The sound's active version for each model, by model raw value.
    var activeVersionIDs: [String: UUID] = [:]

    init(id: UUID, name: String, versions: [Version], chosenVersionID: UUID? = nil, activeVersionIDs: [String: UUID] = [:]) {
        self.id = id
        self.name = name
        self.versions = versions
        self.chosenVersionID = chosenVersionID
        self.activeVersionIDs = activeVersionIDs
    }

    /// A sound pinned to one version file.
    init(id: UUID, name: String, url: URL, versionID: UUID? = nil, versionName: String? = nil, model: DiTVariant = .turbo) {
        let version = Version(id: versionID ?? id, name: versionName ?? name, model: model, url: url)
        self.init(id: id, name: name, versions: [version], chosenVersionID: versionID)
    }

    /// The version the musician picked, whatever its model.
    var versionID: UUID? { chosenVersionID }
    var chosenVersion: Version? { chosenVersionID.flatMap { id in versions.first { $0.id == id } } }
    var versionName: String? { chosenVersion?.name }

    /// The models this sound has a version for.
    var tunedModels: Set<DiTVariant> { Set(versions.map(\.model)) }

    /// The version a render on `model` uses, or nil when the sound isn't tuned for it.
    func version(for model: DiTVariant) -> Version? {
        guard SoundAdapter.canTune(model) else { return nil }
        if let chosen = chosenVersion, chosen.model == model { return chosen }
        if let id = activeVersionIDs[model.rawValue], let active = versions.first(where: { $0.id == id && $0.model == model }) {
            return active
        }
        return versions.first { $0.model == model }
    }

    /// The file a render on `model` binds, or the typed reason there isn't one.
    func adapter(for model: DiTVariant) throws -> SoundAdapterChoice {
        guard let version = version(for: model) else { throw SoundAdapterError.notTuned(sound: name, model: model) }
        return SoundAdapterChoice(soundName: name, versionName: version.name, url: version.url, model: model)
    }
}

/// The SHA-256 of a checkpoint file, remembered by its size and modification date so a multi-gigabyte file is read
/// once rather than for every render. A changed file has another size or date and is read again.
///
/// Entries are keyed by the file's path relative to the home folder (the app's container on iPhone and iPad, whose
/// absolute path changes when the app is updated), so an update doesn't force a rehash. Entries whose files have gone
/// are dropped when the record is next written. One lock serialises the record's read-modify-write in this process.
enum ModelIdentity {
    private struct Entry: Codable, Equatable {
        let size: Int64
        let modified: Double
        let digest: String
    }

    private static let remembered = Mutex<[String: Entry]>([:])
    /// Held for each read-modify-write of a stored record, never while hashing.
    private static let storeLock = Mutex<Void>(())

    /// The default record lives in the app's own Caches folder. Tests keep theirs in a temporary folder.
    static var defaultStore: URL {
        if FileUtilities.isRunningTests {
            return FileManager.default.temporaryDirectory.appending(path: "CantisTests/ModelIdentities.json")
        }
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first ?? FileManager.default.temporaryDirectory
        return caches.appending(path: AppCaches.name, directoryHint: .isDirectory).appending(path: "ModelIdentities.json")
    }

    /// The record key: the resolved path under `home` as `~/…`, else the absolute path.
    static func key(for file: URL, home: URL = URL(fileURLWithPath: NSHomeDirectory())) -> String {
        let path = file.resolvingSymlinksInPath().path
        let root = home.resolvingSymlinksInPath().path
        return path.hasPrefix(root + "/") ? "~" + path.dropFirst(root.count) : path
    }

    private static func location(for key: String, home: URL) -> URL {
        key.hasPrefix("~/") ? home.resolvingSymlinksInPath().appending(path: String(key.dropFirst(2))) : URL(fileURLWithPath: key)
    }

    /// The file's SHA-256 as lower-case hex, hashed on a background executor. Use this from any actor: the first read
    /// of a 4.8 GB checkpoint takes seconds and never runs on the caller's actor. Cancelling the calling task stops it.
    @concurrent static func identity(of url: URL, store: URL? = defaultStore) async throws -> String {
        try digest(of: url, store: store)
    }

    /// The file's SHA-256 as lower-case hex. Synchronous: call it from a worker, or use `identity(of:store:)`.
    static func digest(of url: URL, store: URL? = defaultStore, home: URL = URL(fileURLWithPath: NSHomeDirectory())) throws -> String {
        let file = url.resolvingSymlinksInPath()
        let values = try file.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
        guard let size = values.fileSize, let date = values.contentModificationDate else {
            throw CocoaError(.fileReadUnknown)
        }
        let key = key(for: file, home: home)
        let stamp = (size: Int64(size), modified: date.timeIntervalSince1970)
        func matches(_ entry: Entry?) -> Entry? {
            guard let entry, entry.size == stamp.size, entry.modified == stamp.modified else { return nil }
            return entry
        }
        if let known = matches(remembered.withLock({ $0[key] })) { return known.digest }
        if let store, let known = matches(storeLock.withLock({ _ in read(store)[key] })) {
            remembered.withLock { $0[key] = known }
            return known.digest
        }
        let digest = try computeDigest(of: file)
        let entry = Entry(size: stamp.size, modified: stamp.modified, digest: digest)
        remembered.withLock { $0[key] = entry }
        if let store {
            storeLock.withLock { _ in
                // Read again under the lock: another caller may have written while this one hashed.
                var saved = read(store).filter { FileManager.default.fileExists(atPath: location(for: $0.key, home: home).path) }
                saved[key] = entry
                try? FileManager.default.createDirectory(at: store.deletingLastPathComponent(), withIntermediateDirectories: true)
                try? JSONEncoder().encode(saved).write(to: store, options: .atomic)
            }
        }
        return digest
    }

    private static func read(_ store: URL) -> [String: Entry] {
        (try? Data(contentsOf: store)).flatMap { try? JSONDecoder().decode([String: Entry].self, from: $0) } ?? [:]
    }

    /// Reads the whole file. Cancellation stops between 4 MB reads.
    static func computeDigest(of url: URL) throws -> String {
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        var hash = SHA256()
        while let bytes = try file.read(upToCount: 4 * 1024 * 1024), !bytes.isEmpty {
            try Task.checkCancellation()
            hash.update(data: bytes)
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Forgets what this process remembers, so a test can show a digest comes from the stored record.
    static func forgetRemembered() { remembered.withLock { $0.removeAll() } }
}
