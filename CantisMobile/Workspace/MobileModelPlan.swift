import CryptoKit
import Foundation

/// The published Core AI packs as listed in `CoreAIPacks.json`: each built-in model's repo, the commit its pack was
/// uploaded in, and every pack file's size and SHA-256. The Mac reads the same file through `CoreAIPackCatalog`.
struct MobileModelCatalog: Sendable, Equatable {
    struct File: Decodable, Sendable, Equatable {
        /// Relative to the repo's `coreai/` folder, e.g. `dit/CoreAIConditioner/manifest.json`.
        let path: String
        let bytes: Int64
        let sha256: String
    }

    struct Pack: Decodable, Sendable, Equatable {
        let repo: String
        let revision: String
        let files: [File]
    }

    /// Detailed's pack, in the SFT repo.
    let sft: Pack
    /// Fast's pack, in the Turbo repo, which also holds the text encoder and audio codec weights both models share.
    let turbo: Pack

    init(sft: Pack, turbo: Pack) {
        self.sft = sft
        self.turbo = turbo
    }

    init(data: Data) throws {
        struct Document: Decodable {
            let formatVersion: Int
            let packs: [String: Pack]
        }
        let document = try JSONDecoder().decode(Document.self, from: data)
        guard document.formatVersion == 1, let sft = document.packs["sft"], let turbo = document.packs["turbo"] else {
            throw MobileModelDownloadError.catalog
        }
        self.init(sft: sft, turbo: turbo)
    }

    static func bundled(in bundle: Bundle = .main) throws -> MobileModelCatalog {
        guard let url = bundle.url(forResource: "CoreAIPacks", withExtension: "json") else { throw MobileModelDownloadError.catalog }
        return try MobileModelCatalog(data: Data(contentsOf: url))
    }
}

/// One file of a mobile model folder: the repo and commit it is fetched from, where it lands in the folder and what
/// it must match before the folder is installed.
struct MobileModelFile: Sendable, Hashable {
    enum Check: Sendable, Hashable {
        /// A pack file: its SHA-256 in `CoreAIPacks.json`.
        case sha256(String)
        /// A stage's weights: the `weightsSHA256` in that stage's `manifest.json`, a path in the same folder.
        case stageWeights(manifest: String)
        /// Tokenizer files and the silence latent: their published size.
        case size
    }

    let repo: String
    let revision: String
    /// The file's path in the repo.
    let source: String
    /// The file's path in the installed folder, as `MobilePack.requiredPaths` names it.
    let path: String
    let bytes: Int64
    let check: Check

    /// Always pinned to the commit, so the pack and the weights it was built against always arrive together.
    var url: URL {
        URL(string: "https://huggingface.co")!
            .appending(path: repo)
            .appending(path: "resolve")
            .appending(path: revision)
            .appending(path: source)
    }
}

extension MobilePack {
    /// Sizes of the published weight files, the same as `ModelDownloader.manifest(for:)` on the Mac. Every
    /// checkpoint has the same geometry, so Detailed's and Fast's decoder weights are the same size.
    static let publishedBytes: [String: Int64] = [
        "dit/dit_weights.safetensors": 4_787_822_588,
        "dit/silence_latent.safetensors": 1_920_096,
        "text/text_weights.safetensors": 1_191_585_576,
        "text/text_vocab.json": 2_776_833,
        "text/text_merges.txt": 1_671_853,
        "text/text_added_tokens.json": 707,
        "vae/vae_weights.safetensors": 337_352_384,
    ]

    /// The files `prepare_mobile_model.py` would assemble for this folder, each from its published source.
    ///
    /// Detailed takes its conditioner, text encoder and audio codec programs from the SFT pack (the app bundles the
    /// decoder programs), its decoder weights and silence latent from the SFT repo, and the text encoder and codec
    /// weights and tokenizer from the Turbo repo, as the Mac's Detailed shares Fast's. Fast takes only its conditioner
    /// program, decoder weights and silence latent from the Turbo repo; it reuses Detailed's text and audio files.
    func downloadPlan(_ catalog: @autoclosure () throws -> MobileModelCatalog) throws -> [MobileModelFile] {
        if self == .flash {
            let pack = FlashCheckpoint.pack
            return pack.files.map {
                MobileModelFile(repo: pack.repo, revision: pack.revision, source: $0.path, path: $0.path,
                                bytes: $0.bytes, check: .sha256($0.sha256))
            }
        }
        let catalog = try catalog()
        let own = self == .sft ? catalog.sft : catalog.turbo
        let shared = catalog.turbo
        func weights(_ path: String, from pack: MobileModelCatalog.Pack, check: MobileModelFile.Check) throws -> MobileModelFile {
            guard let bytes = Self.publishedBytes[path] else { throw MobileModelDownloadError.catalog }
            return MobileModelFile(repo: pack.repo, revision: pack.revision, source: path, path: path, bytes: bytes, check: check)
        }
        var files: [MobileModelFile] = []
        for stage in stages {
            let folder = String(stage.directory.dropFirst("CoreAI/".count))
            let listed = own.files.filter { $0.path.hasPrefix(folder + "/") }
            let expected = Set(stage.paths.filter { $0 != stage.weights }
                + (stage.program == "Conditioner.aimodel" ? [stage.directory + "/null.f32"] : []))
            guard Set(listed.map { "CoreAI/" + $0.path }) == expected else { throw MobileModelDownloadError.catalog }
            // The manifest comes first: it names the weights' digest.
            for file in listed.sorted(by: { ($0.path.hasSuffix("/manifest.json") ? 0 : 1, $0.path) < ($1.path.hasSuffix("/manifest.json") ? 0 : 1, $1.path) }) {
                files.append(MobileModelFile(repo: own.repo, revision: own.revision, source: "coreai/" + file.path,
                                             path: "CoreAI/" + file.path, bytes: file.bytes, check: .sha256(file.sha256)))
            }
            let source = stage.weights.hasPrefix("dit/") ? own : shared
            files.append(try weights(stage.weights, from: source, check: .stageWeights(manifest: stage.directory + "/manifest.json")))
        }
        files.append(try weights("dit/silence_latent.safetensors", from: own, check: .size))
        if self == .sft {
            for path in ["text/text_vocab.json", "text/text_merges.txt", "text/text_added_tokens.json"] {
                files.append(try weights(path, from: shared, check: .size))
            }
        }
        return files
    }
}

/// Why a model download stopped, in words a musician can act on.
enum MobileModelDownloadError: LocalizedError, Equatable {
    /// `CoreAIPacks.json` is missing or doesn't list a file the folder needs.
    case catalog
    case notEnoughSpace(needed: Int64, free: Int64)
    case needsDetailed
    case incompleteFolder(MobilePack)
    /// The server answered with something other than the file.
    case server(Int)
    /// The connection failed and the system gave up on it.
    case connection(String)
    /// A file arrived but didn't match what was published.
    case damaged(String)

    var errorDescription: String? {
        switch self {
        case .catalog:
            "This version of Cantis can’t find the list of model files. Update Cantis, then try again."
        case let .notEnoughSpace(needed, free):
            "The download needs \(MobileSetupFacts.size(needed)) free and this \(MobileSetupFacts.device) has \(MobileSetupFacts.size(free)). Free up about \(MobileSetupFacts.size(needed - free)), then try again."
        case .needsDetailed:
            "Install the Detailed model first. Fast uses its text and audio files."
        case let .incompleteFolder(pack):
            "The \(pack.rawValue) folder in Files is incomplete. Finish copying it, or move it out of Cantis, then download again."
        case let .server(status):
            "Hugging Face answered with error \(status) instead of the model file. Try again later."
        case let .connection(reason):
            "The download stopped: \(reason) Tap Resume to continue from where it stopped."
        case let .damaged(path):
            "\((path as NSString).lastPathComponent) didn’t match the published file, so Cantis set it aside. Tap Resume to fetch it again."
        }
    }
}

/// Checks downloaded files against the plan, as `prepare_mobile_model.py` and the folder import do.
enum MobileModelCheck {
    struct StageManifest: Decodable {
        let formatVersion: Int
        let weightsSHA256: String
    }

    /// Checks `file`, which has arrived at `url`. A stage's weights are checked against the manifest already
    /// installed under `folder`, so the manifest must have passed first. `progress` hears bytes hashed so far.
    @concurrent static func verify(_ file: MobileModelFile, at url: URL, folder: URL,
                                   progress: @Sendable (Int64) -> Void = { _ in }) async throws {
        guard try size(of: url) == file.bytes else { throw MobileModelDownloadError.damaged(file.path) }
        switch file.check {
        case .size:
            return
        case let .sha256(expected):
            guard try sha256(of: url, progress: progress) == expected else { throw MobileModelDownloadError.damaged(file.path) }
        case let .stageWeights(manifest):
            let stage = try JSONDecoder().decode(StageManifest.self, from: Data(contentsOf: folder.appending(path: manifest)))
            guard stage.formatVersion == 1, try sha256(of: url, progress: progress) == stage.weightsSHA256 else {
                throw MobileModelDownloadError.damaged(file.path)
            }
        }
    }

    /// The whole folder, before it is installed: every planned file in place, each stage's manifest in the
    /// supported format, and each program's `main.hash` naming the program whose digest was checked. Nothing is
    /// hashed again.
    static func verifyFolder(_ folder: URL, plan: [MobileModelFile]) throws {
        for file in plan {
            guard (try? size(of: folder.appending(path: file.path))) == file.bytes else {
                throw MobileModelDownloadError.damaged(file.path)
            }
        }
        for file in plan where file.path.hasSuffix("/manifest.json") {
            let stage = try JSONDecoder().decode(StageManifest.self, from: Data(contentsOf: folder.appending(path: file.path)))
            guard stage.formatVersion == 1 else { throw MobileModelDownloadError.damaged(file.path) }
        }
        for file in plan where file.path.hasSuffix("/main.mlirb") {
            guard case let .sha256(digest) = file.check else { continue }
            let hashPath = (file.path as NSString).deletingLastPathComponent + "/main.hash"
            guard plan.contains(where: { $0.path == hashPath }) else { continue }
            let recorded = try Data(contentsOf: folder.appending(path: hashPath))
            guard hex(recorded) == digest else { throw MobileModelDownloadError.damaged(hashPath) }
        }
    }

    /// Read fresh from the file system: URL resource values are cached and go stale while a file grows.
    static func size(of url: URL) throws -> Int64 {
        let values = try FileManager.default.attributesOfItem(atPath: url.path)
        guard values[.type] as? FileAttributeType == .typeRegular else { throw MobileModelDownloadError.damaged(url.lastPathComponent) }
        return (values[.size] as? NSNumber)?.int64Value ?? -1
    }

    static func sha256(of url: URL, progress: @Sendable (Int64) -> Void = { _ in }) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var digest = SHA256()
        var read: Int64 = 0
        while try autoreleasepool(invoking: { () throws -> Bool in
            guard let data = try handle.read(upToCount: 8 * 1024 * 1024), !data.isEmpty else { return false }
            digest.update(data: data)
            read += Int64(data.count)
            return true
        }) {
            try Task.checkCancellation()
            progress(read)
        }
        return hex(Data(digest.finalize()))
    }

    static func hex(_ data: Data) -> String {
        data.map { String(format: "%02x", $0) }.joined()
    }
}
