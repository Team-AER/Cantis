import Foundation
import OSLog

/// The prebuilt Core AI packs Cantis can download for its built-in models.
///
/// Each built-in model's Hugging Face repo holds its pack under `coreai/`, in the layout the
/// folder installer reads (`coreai/dit/…`, `coreai/text/…`, `coreai/vae/…`).
/// `tools/coreai/publish_packs.py` uploads a pack and rewrites `Resources/CoreAIPacks.json`
/// with its pinned revision, file sizes and SHA-256s. The app therefore knows each download's
/// size before it touches the network, and verifies every byte it fetches. A model missing
/// from the catalog has no pack to download yet.
struct CoreAIPackCatalog: Sendable, Equatable {
    struct File: Codable, Sendable, Equatable {
        /// Relative to the repo's `coreai/` folder, e.g. `dit/CoreAIDecoder/manifest.json`.
        let path: String
        let bytes: Int64
        let sha256: String
    }

    struct Pack: Codable, Sendable, Equatable {
        let repo: String
        /// The commit the files were uploaded in, so a later upload never changes what this build fetches.
        let revision: String
        let files: [File]

        var bytes: Int64 { files.reduce(0) { $0 + $1.bytes } }

        func remoteURL(for file: File, checkpoint: Bool = false) -> URL {
            let root = URL(string: "https://huggingface.co")!
                .appending(path: repo)
                .appending(path: "resolve")
                .appending(path: revision)
            return (checkpoint ? root : root.appending(path: CoreAIPackCatalog.remoteFolder)).appending(path: file.path)
        }
    }

    static let remoteFolder = "coreai"
    static let formatVersion = 1

    let packs: [DiTVariant: Pack]

    init(packs: [DiTVariant: Pack]) {
        self.packs = packs
    }

    func pack(for variant: DiTVariant) -> Pack? { packs[variant] }

    // MARK: - Parsing

    private struct Document: Decodable {
        let formatVersion: Int
        let packs: [String: Pack]
    }

    enum CatalogError: LocalizedError, Equatable {
        case unsupportedFormat(Int)
        case invalid(String)

        var errorDescription: String? {
            switch self {
            case .unsupportedFormat(let version): "Unsupported Core AI pack catalog format \(version)."
            case .invalid(let reason): "Invalid Core AI pack catalog: \(reason)"
            }
        }
    }

    init(data: Data) throws {
        let document = try JSONDecoder().decode(Document.self, from: data)
        guard document.formatVersion == Self.formatVersion else {
            throw CatalogError.unsupportedFormat(document.formatVersion)
        }
        var packs: [DiTVariant: Pack] = [:]
        for (key, pack) in document.packs {
            guard let variant = DiTVariant(rawValue: key), variant.canDownloadInApp else {
                throw CatalogError.invalid("\(key) is not a downloadable built-in model")
            }
            try Self.validate(pack, for: variant)
            packs[variant] = pack
        }
        self.packs = packs
    }

    /// A pack must come from its model's own repo, at a pinned commit, and name every file
    /// the installer copies with a size and digest. Paths stay inside the four pack components.
    static func validate(_ pack: Pack, for variant: DiTVariant) throws {
        guard let repo = ModelDownloader.manifest(for: variant).first(where: { $0.path.hasPrefix("dit/") })?.repoID,
              pack.repo == repo else {
            throw CatalogError.invalid("the \(variant.rawValue) pack must be hosted in its model repo")
        }
        guard isHex(pack.revision, length: 40) else {
            throw CatalogError.invalid("the \(variant.rawValue) pack needs a pinned 40-character commit")
        }
        var seen = Set<String>()
        for file in pack.files {
            let parts = file.path.split(separator: "/", omittingEmptySubsequences: false)
            guard !file.path.hasPrefix("/"), !file.path.contains("\\"),
                  parts.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." }),
                  MusicRenderer.packages.contains(where: { file.path.hasPrefix($0 + "/") }) else {
                throw CatalogError.invalid("\(file.path) is outside the pack components")
            }
            guard seen.insert(file.path).inserted else { throw CatalogError.invalid("\(file.path) is listed twice") }
            guard file.bytes > 0 else { throw CatalogError.invalid("\(file.path) has no size") }
            guard isHex(file.sha256, length: 64) else { throw CatalogError.invalid("\(file.path) needs a SHA-256") }
        }
        for component in MusicRenderer.packages where !seen.contains(component + "/manifest.json") {
            throw CatalogError.invalid("the \(variant.rawValue) pack is missing \(component)")
        }
    }

    private static func isHex(_ text: String, length: Int) -> Bool {
        text.utf8.count == length && text.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }

    // MARK: - Bundled catalog

    static func loadBundled() throws -> CoreAIPackCatalog {
        #if SWIFT_PACKAGE
        let bundle = Bundle.module
        #else
        let bundle = Bundle.main
        #endif
        guard let url = bundle.url(forResource: "CoreAIPacks", withExtension: "json") else {
            throw CatalogError.invalid("CoreAIPacks.json is missing from the app")
        }
        return try CoreAIPackCatalog(data: Data(contentsOf: url))
    }

    /// A damaged catalog is a build error, caught by the catalog tests. The app then offers no
    /// pack download rather than a guessed one.
    static let bundled: CoreAIPackCatalog = {
        do { return try loadBundled() }
        catch {
            Logger(subsystem: "app.aer.cantis", category: "CoreAIPackCatalog")
                .error("Core AI pack catalog unavailable: \(error.localizedDescription, privacy: .public)")
            return CoreAIPackCatalog(packs: [:])
        }
    }()
}
