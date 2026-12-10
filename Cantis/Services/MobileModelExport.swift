import Foundation

/// Assembles an installed Detailed or Fast model and its Core AI pack into a `.cantismodel` package for iPhone and
/// iPad, in the layout `tools/coreai/prepare_mobile_model.py` makes. Files are cloned (APFS), so a 9.5 GB package
/// appears at once and takes no space until the originals change. Like the script, it checks each stage's checkpoint
/// and compiled program against the pack before anything is shared.
enum MobileModelExport {
    typealias Kind = MobileModelPackage.Kind

    /// Where an installed model's files are on this Mac. `weights` may hold symlinks (Detailed shares Fast's text and
    /// audio folders); every file is resolved before it is read or cloned.
    struct Source: Sendable, Equatable {
        let kind: Kind
        let weights: URL
        let pack: URL

        /// Each package path with the file on this Mac it comes from.
        var files: [(path: String, url: URL)] {
            let tokens = weights.appending(path: MobileModelPackage.addedTokens).resolvingSymlinksInPath()
            let addedTokens = kind == .sft && FileManager.default.fileExists(atPath: tokens.path)
            return MobileModelPackage.paths(for: kind, addedTokens: addedTokens).map { path in
                let origin = path.hasPrefix("CoreAI/")
                    ? pack.appending(path: String(path.dropFirst("CoreAI/".count)))
                    : weights.appending(path: path)
                return (path, origin.resolvingSymlinksInPath())
            }
        }

        /// What decides whether an earlier package is still current: every file's size and modification date.
        var fingerprint: String {
            files.map { file in
                let values = try? file.url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
                return "\(file.path):\(values?.fileSize ?? -1):\(values?.contentModificationDate?.timeIntervalSince1970 ?? 0)"
            }.joined(separator: "\n")
        }
    }

    /// A Detailed or Fast model whose files and Core AI pack are all here, or nil when it can't be shared yet.
    static func source(for variant: DiTVariant, weights: URL, pack: URL?) -> Source? {
        guard let kind = Kind(variant), let pack else { return nil }
        let source = Source(kind: kind, weights: weights, pack: pack)
        let complete = source.files.allSatisfy { file in
            let values = try? file.url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            return values?.isRegularFile == true && (values?.fileSize ?? 0) > 0
        }
        return complete ? source : nil
    }

    enum ExportError: LocalizedError, Equatable {
        case missing(String)
        case mismatch(String)

        var errorDescription: String? {
            switch self {
            case .missing(let name):
                "A model file is missing (\(name)). Redownload the model in Models, then share it again."
            case .mismatch(let name):
                "The model’s files don’t match its Core AI pack (\(name)). Download the pack again in Models."
            }
        }
    }

    /// Builds `<kind's package name>.cantismodel` inside `folder` and returns it. `progress` runs from 0 to 1 over the
    /// bytes read to check digests; with every digest cached the package is ready at once.
    @concurrent
    static func build(_ source: Source, in folder: URL, digests: MobileModelDigests,
                      progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws -> URL {
        let manager = FileManager.default
        let files = source.files
        var sizes: [String: Int64] = [:]
        for file in files {
            let values = try? file.url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            guard values?.isRegularFile == true, let size = values?.fileSize, size > 0 else {
                throw ExportError.missing(file.url.lastPathComponent)
            }
            sizes[file.path] = Int64(size)
        }
        let total = max(1, sizes.values.reduce(0, +))
        var done: Int64 = 0
        var sha: [String: String] = [:]
        for file in files {
            try Task.checkCancellation()
            sha[file.path] = try await digests.sha256(of: file.url)
            done += sizes[file.path] ?? 0
            progress(Double(done) / Double(total))
        }

        // The same checks as prepare_mobile_model.py: each program matches its hash, each checkpoint its manifest.
        struct Manifest: Decodable { let formatVersion: Int, weightsSHA256: String }
        for stage in MobileModelPackage.stages(for: source.kind) {
            let base = "CoreAI/" + stage.folder + "/"
            let manifestURL = source.pack.appending(path: stage.folder + "/manifest.json").resolvingSymlinksInPath()
            let programHash = source.pack.appending(path: stage.folder + "/" + stage.program + "/main.hash").resolvingSymlinksInPath()
            guard let manifest = try? JSONDecoder().decode(Manifest.self, from: Data(contentsOf: manifestURL)),
                  manifest.formatVersion == 1,
                  manifest.weightsSHA256 == sha[stage.weights],
                  let expected = try? Data(contentsOf: programHash),
                  expected.map({ String(format: "%02x", $0) }).joined() == sha[base + stage.program + "/main.mlirb"]
            else { throw ExportError.mismatch(stage.folder) }
            if stage.conditioning, sizes[base + "null.f32"] != 2048 * 4 { throw ExportError.mismatch(stage.folder) }
        }

        let package = folder.appending(path: source.kind.packageName + "." + MobileModelPackage.fileExtension,
                                       directoryHint: .isDirectory)
        let staging = folder.appending(path: ".building-" + UUID().uuidString, directoryHint: .isDirectory)
        defer { try? manager.removeItem(at: staging) }
        try manager.createDirectory(at: staging, withIntermediateDirectories: true)
        for file in files {
            try Task.checkCancellation()
            let target = staging.appending(path: file.path)
            try manager.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            // On APFS, FileManager clones the file: no bytes are copied and no space is used.
            try manager.copyItem(at: file.url, to: target)
        }
        let info = MobileModelPackage.Info(
            formatVersion: MobileModelPackage.formatVersion, pack: source.kind,
            files: files.map { MobileModelPackage.Entry(path: $0.path, bytes: sizes[$0.path] ?? 0, sha256: sha[$0.path] ?? "") })
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        try encoder.encode(info).write(to: staging.appending(path: MobileModelPackage.infoFileName), options: .atomic)
        if manager.fileExists(atPath: package.path) { try manager.removeItem(at: package) }
        try manager.moveItem(at: staging, to: package)
        return package
    }
}

/// SHA-256 digests of model files, kept in Caches by path, size and modification date, so a model is read in full
/// once rather than each time it is shared.
actor MobileModelDigests {
    private struct Record: Codable {
        let bytes: Int64
        let modified: Date
        let sha256: String
    }

    private let file: URL
    private var records: [String: Record]?

    init(file: URL) {
        self.file = file
    }

    /// `Caches/<app>/MobileModelDigests.json`, which Settings ▸ Storage counts and clears with the other caches.
    static var standard: MobileModelDigests {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first ?? FileManager.default.temporaryDirectory
        return MobileModelDigests(file: AppCaches.own(in: caches, named: AppCaches.name).appending(path: "MobileModelDigests.json"))
    }

    func sha256(of url: URL) async throws -> String {
        var url = url
        url.removeAllCachedResourceValues()   // A URL keeps the values it last read; the file may have changed since.
        let values = try url.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
        let bytes = Int64(values.fileSize ?? 0)
        let modified = values.contentModificationDate ?? .distantPast
        let key = url.standardizedFileURL.path
        if records == nil {
            records = (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode([String: Record].self, from: $0) } ?? [:]
        }
        if let record = records?[key], record.bytes == bytes, record.modified == modified { return record.sha256 }
        let digest = try await Self.hash(url)
        records?[key] = Record(bytes: bytes, modified: modified, sha256: digest)
        try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        if let data = try? JSONEncoder().encode(records) { try? data.write(to: file, options: .atomic) }
        return digest
    }

    @concurrent private static func hash(_ url: URL) async throws -> String {
        try MobileModelPackage.sha256(of: url)
    }
}
