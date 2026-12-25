import CryptoKit
import Foundation

/// Downloads ACE-Step MLX weights from HuggingFace into the app's model directory.
///
/// Files are downloaded sequentially; overall progress is weighted by file size.
/// Already-present files are skipped so interrupted downloads are resumable.
actor ModelDownloader {

    typealias Fetch = @Sendable (URL, URL, @escaping @Sendable (Double) -> Void) async throws -> Void
    static let shared = ModelDownloader()
    let fetch: Fetch
    /// Appends `url`'s bytes from `offset` to `destination`, which already holds `offset` bytes.
    /// A server that ignores the range restarts the file from zero. Progress is the file's length so far.
    typealias RangeFetch = @Sendable (_ url: URL, _ destination: URL, _ offset: Int64,
                                      _ progress: @escaping @Sendable (Int64) -> Void) async throws -> Void
    let fetchRange: RangeFetch

    init(fetch: @escaping Fetch = ModelDownloader.downloadFile,
         fetchRange: @escaping RangeFetch = ModelDownloader.downloadRange) {
        self.fetch = fetch
        self.fetchRange = fetchRange
    }

    private static let hfBase = "https://huggingface.co"

    // MARK: - Per-variant manifests

    struct ManifestEntry: Sendable {
        let path: String
        let repoID: String
        let bytes: Int64
    }

    /// Fast XL has a single ~10 GB generator file. Pin it and resume inside the file like Flash.
    static let xlCheckpoint = CoreAIPackCatalog.Pack(
        repo: "Team-AER/ace-step-v1.5-xl-turbo-mlx",
        revision: "dfdb66eebb122bfd2e710f0c4b615f3e929c3cd9",
        files: [
            .init(path: "dit/dit_weights.safetensors", bytes: 9_974_716_444,
                  sha256: "08870c3c48bec7e80eaadaca1747e84e7d5f9eb3067a2677e81f2138eb504ef9"),
            .init(path: "dit/silence_latent.safetensors", bytes: 1_920_096,
                  sha256: "ed4fb81caa3d5c43ac9741462cecfc42e4b477d7e66d7f801d70116df28ef927")
        ])

    /// Returns the download manifest for a variant. Empty means converter only.
    static func manifest(for variant: DiTVariant) -> [ManifestEntry] {
        switch variant {
        case .flash:
            return FlashCheckpoint.pack.files.map { .init(path: $0.path, repoID: FlashCheckpoint.pack.repo, bytes: $0.bytes) }
        case .turbo:
            let repo = "Team-AER/ace-step-v1.5-mlx"
            return [
                ManifestEntry(path: "dit/dit_weights.safetensors",   repoID: repo, bytes: 4_787_822_588),
                ManifestEntry(path: "dit/silence_latent.safetensors", repoID: repo, bytes: 1_920_096),
                ManifestEntry(path: "vae/vae_weights.safetensors",    repoID: repo, bytes: 337_352_384),
                ManifestEntry(path: "text/text_weights.safetensors",  repoID: repo, bytes: 1_191_585_576),
                ManifestEntry(path: "text/text_vocab.json",           repoID: repo, bytes: 2_776_833),
                ManifestEntry(path: "text/text_merges.txt",           repoID: repo, bytes: 1_671_853),
            ]
        case .sft:
            let repo = "Team-AER/ace-step-v1.5-sft-mlx"
            return [
                ManifestEntry(path: "dit/dit_weights.safetensors",   repoID: repo, bytes: 4_787_822_588),
                ManifestEntry(path: "dit/silence_latent.safetensors", repoID: repo, bytes: 1_920_096),
            ]
        case .base:
            let repo = "Team-AER/ace-step-v1.5-base-mlx"
            return [
                ManifestEntry(path: "dit/dit_weights.safetensors",   repoID: repo, bytes: 4_787_822_588),
                ManifestEntry(path: "dit/silence_latent.safetensors", repoID: repo, bytes: 1_920_096),
            ]
        case .xlTurbo:
            return xlCheckpoint.files.map { .init(path: $0.path, repoID: xlCheckpoint.repo, bytes: $0.bytes) }
        case .xlSft, .xlBase:
            return []
        }
    }

    static let sharedEntries = manifest(for: .turbo).filter { !$0.path.hasPrefix("dit/") }

    /// A built-in install always resolves one DiT checkpoint plus the shared audio and text files.
    /// Converted models can already have self-contained text/vae directories, which remain valid.
    static func installationEntries(for variant: DiTVariant, in directory: URL, turboDirectory: URL)
        -> [(entry: ManifestEntry, destination: URL)] {
        let checkpoint = manifest(for: variant)
        let files = checkpoint.map { (entry: $0, destination: directory.appending(path: $0.path)) }
        guard !checkpoint.isEmpty, variant.requiresTurboBase else { return files }
        let shared = sharedEntries.map { entry in
            let localFile = directory.appending(path: entry.path)
            let localFolder = localFile.deletingLastPathComponent()
            let canonical = turboDirectory.appending(path: entry.path)
            let canonicalFolder = canonical.deletingLastPathComponent().resolvingSymlinksInPath()
            if FileManager.default.fileExists(atPath: localFolder.path),
               localFolder.resolvingSymlinksInPath().standardizedFileURL.path != canonicalFolder.standardizedFileURL.path {
                return (entry: entry, destination: localFile)
            }
            return (entry: entry, destination: canonical)
        }
        return files + shared
    }

    /// All supported checkpoints resolve the same files, directly or through shared links.
    static let requiredWeightPaths = manifest(for: .turbo).map(\.path)

    static func weightsPresent(in directory: URL) -> Bool {
        requiredWeightPaths.allSatisfy { FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path) }
    }

    static func estimatedBytes(for variant: DiTVariant) -> Int64 {
        manifest(for: variant).reduce(0) { $0 + $1.bytes }
    }

    // MARK: - Download

    /// Downloads a variant's weights. For non-turbo variants, also creates symlinks
    /// to the turbo directory so vae/ and text/ are shared.
    func download(
        variant: DiTVariant,
        to directory: URL,
        turboDirectory: URL,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws {
        if variant == .flash {
            return try await downloadPack(FlashCheckpoint.pack, variant: .flash, into: directory, onProgress: onProgress)
        }
        let entries = Self.installationEntries(for: variant, in: directory, turboDirectory: turboDirectory)
        guard !entries.isEmpty else { throw ModelDownloadError.scriptRequired(variant) }
        if variant.requiresTurboBase {
            try createCustomSymlinks(in: directory, linkedTo: turboDirectory)
        }
        if variant == .xlTurbo {
            let shared = entries.filter { !$0.entry.path.hasPrefix("dit/") }
            let sharedBytes = Self.missingBytes(shared)
            let checkpointBytes = Self.remainingBytes(of: Self.xlCheckpoint, in: directory)
            let fraction = Double(sharedBytes) / Double(max(1, sharedBytes + checkpointBytes))
            try await performDownload(shared) { onProgress(fraction * $0) }
            try await downloadPack(Self.xlCheckpoint, variant: variant, into: directory, checkpoint: true) {
                onProgress(fraction + (1 - fraction) * $0)
            }
            return
        }
        try await performDownload(entries, onProgress: onProgress)
    }

    /// Downloads a custom ACE-Step-compatible model from an arbitrary HF repo.
    /// File layout matches `baseVariant`'s manifest; vae/text are symlinked
    /// from the turbo directory when `baseVariant != .turbo`.
    func downloadCustom(
        repoID: String,
        baseVariant: DiTVariant,
        to directory: URL,
        turboDirectory: URL,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws {
        let proto = Self.manifest(for: baseVariant)
        guard !proto.isEmpty else {
            throw ModelDownloadError.scriptRequired(baseVariant)
        }
        let entries = proto.map { entry in
            (entry: ManifestEntry(path: entry.path, repoID: repoID, bytes: entry.bytes),
             destination: directory.appending(path: entry.path))
        }
        if baseVariant.requiresTurboBase {
            try createCustomSymlinks(in: directory, linkedTo: turboDirectory)
        }
        try await performDownload(entries, onProgress: onProgress)
    }

    private static func missingBytes(_ entries: [(entry: ManifestEntry, destination: URL)]) -> Int64 {
        entries.filter { !FileManager.default.fileExists(atPath: $0.destination.path) }.reduce(0) { $0 + $1.entry.bytes }
    }

    /// Keep the detailed breakdown and the progress bar in sync after a partial download.
    static func remainingEntries(for variant: DiTVariant, in directory: URL, turboDirectory: URL) -> [ManifestEntry] {
        let checkpoint: CoreAIPackCatalog.Pack? = switch variant {
        case .flash: FlashCheckpoint.pack
        case .xlTurbo: xlCheckpoint
        default: nil
        }
        let files = installationEntries(for: variant, in: directory, turboDirectory: turboDirectory)
        return files.compactMap { entry, destination in
            if let file = checkpoint?.files.first(where: { $0.path == entry.path }) {
                guard (try? fileSize(destination)) != file.bytes else { return nil }
                let bytes = file.bytes - partialBytes(file, in: directory)
                return bytes > 0 ? ManifestEntry(path: entry.path, repoID: entry.repoID, bytes: bytes) : nil
            }
            return FileManager.default.fileExists(atPath: destination.path) ? nil : entry
        }
    }

    private func performDownload(
        _ entries: [(entry: ManifestEntry, destination: URL)],
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws {
        let remaining = entries.filter { !FileManager.default.fileExists(atPath: $0.destination.path) }
        let totalBytes = remaining.reduce(Int64(0)) { $0 + $1.entry.bytes }
        var doneSoFar: Int64 = 0

        for (entry, destination) in remaining {
            try FileManager.default.createDirectory(
                at: destination.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )

            let urlString = "\(Self.hfBase)/\(entry.repoID)/resolve/main/\(entry.path)"
            guard let remoteURL = URL(string: urlString) else { throw URLError(.badURL) }
            let baseBytes = doneSoFar

            try await fetch(remoteURL, destination) { fileFraction in
                let total = baseBytes + Int64(Double(entry.bytes) * fileFraction)
                onProgress(Double(total) / Double(totalBytes))
            }

            doneSoFar += entry.bytes
        }

        onProgress(1.0)
    }

    // MARK: - Core AI packs

    /// Unfinished pack files, kept between launches and named by digest so a file resumes where it stopped.
    nonisolated static func partialsFolder(in staging: URL) -> URL {
        staging.appending(path: ".incoming", directoryHint: .isDirectory)
    }

    private nonisolated static func partialBytes(_ file: CoreAIPackCatalog.File, in staging: URL) -> Int64 {
        let size = (try? fileSize(partialsFolder(in: staging).appending(path: file.sha256))) ?? 0
        return size <= file.bytes ? max(0, size) : 0
    }

    /// Bytes still to fetch for `pack`. Files reach their place in `staging` only after their
    /// size and SHA-256 match the catalog, so a placed file never needs fetching again, and a
    /// partial file needs only its remainder.
    nonisolated static func remainingBytes(of pack: CoreAIPackCatalog.Pack, in staging: URL) -> Int64 {
        pack.files.reduce(0) { total, file in
            (try? fileSize(staging.appending(path: file.path))) == file.bytes
                ? total : total + file.bytes - partialBytes(file, in: staging)
        }
    }

    /// Downloads a hosted pack into `staging`, resuming after the last verified file and inside a
    /// partly fetched one. A 404 means the pack hasn't been published for this model.
    func downloadPack(
        _ pack: CoreAIPackCatalog.Pack,
        variant: DiTVariant,
        into staging: URL,
        checkpoint: Bool = false,
        onProgress: @escaping @Sendable (Double) -> Void
    ) async throws {
        let fm = FileManager.default
        let partials = Self.partialsFolder(in: staging)
        try fm.createDirectory(at: partials, withIntermediateDirectories: true)
        // Partials that belong to no file in this pack can never complete.
        let wanted = Set(pack.files.map(\.sha256))
        for item in (try? fm.contentsOfDirectory(at: partials, includingPropertiesForKeys: nil)) ?? []
            where !wanted.contains(item.lastPathComponent) {
            try? fm.removeItem(at: item)
        }

        let remaining = pack.files.filter { (try? Self.fileSize(staging.appending(path: $0.path))) != $0.bytes }
        let totalBytes = max(1, Self.remainingBytes(of: pack, in: staging))
        var doneSoFar: Int64 = 0
        for file in remaining {
            try Task.checkCancellation()
            let destination = staging.appending(path: file.path)
            let partial = partials.appending(path: file.sha256)
            var offset = (try? Self.fileSize(partial)) ?? 0
            if offset > file.bytes { try? fm.removeItem(at: partial); offset = 0 }
            if offset == 0 { fm.createFile(atPath: partial.path, contents: nil) }
            let start = offset
            let baseBytes = doneSoFar
            if offset < file.bytes {
                do {
                    let url = variant == .flash ? FlashCheckpoint.url(for: file) : pack.remoteURL(for: file, checkpoint: checkpoint)
                    try await fetchRange(url, partial, offset) { length in
                        onProgress(Double(baseBytes + max(0, length - start)) / Double(totalBytes))
                    }
                } catch ModelDownloadError.httpStatus(404) {
                    if variant == .flash || checkpoint { throw ModelDownloadError.httpStatus(404) }
                    throw CoreAIPackDownloadError.notPublished(variant)
                }
            }
            // The whole file is checked, however many sessions it took to arrive.
            guard try Self.fileSize(partial) == file.bytes, try Self.sha256(of: partial) == file.sha256 else {
                try? fm.removeItem(at: partial)
                if variant == .flash { throw ModelDownloadError.damagedFlash }
                if checkpoint { throw ModelDownloadError.damagedCheckpoint(variant) }
                throw CoreAIPackDownloadError.damaged
            }
            try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? fm.removeItem(at: destination)
            try fm.moveItem(at: partial, to: destination)
            doneSoFar += file.bytes - start
        }
        try? fm.removeItem(at: partials)
        onProgress(1.0)
    }

    /// Read fresh from the file system: URL resource values are cached and go stale while a file grows.
    nonisolated static func fileSize(_ url: URL) throws -> Int64 {
        (try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value ?? -1
    }

    nonisolated static func sha256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hash = SHA256()
        while try autoreleasepool(invoking: { () throws -> Bool in
            guard let data = try handle.read(upToCount: 4 * 1024 * 1024), !data.isEmpty else { return false }
            hash.update(data: data)
            return true
        }) {
            try Task.checkCancellation()
        }
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Estimated bytes for a custom model (uses the base variant's manifest sizes).
    static func estimatedBytes(forCustomBase variant: DiTVariant) -> Int64 {
        manifest(for: variant).reduce(0) { $0 + $1.bytes }
    }

    /// URLSession delivers HTTP error pages as successful download files. Only publish model data.
    static func validateResponse(_ response: URLResponse?) throws {
        guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
        guard (200..<300).contains(http.statusCode) else {
            throw ModelDownloadError.httpStatus(http.statusCode)
        }
        if http.mimeType == "text/html" { throw URLError(.cannotDecodeContentData) }
    }

    // MARK: - Private

    /// Symlinks vae/ and text/ from a custom-model directory to the turbo
    /// directory. The two dirs may be siblings (same parent) or arbitrary —
    /// we use absolute paths so external folders work too.
    nonisolated func createCustomSymlinks(in customDir: URL, linkedTo turboDir: URL) throws {
        let fm = FileManager.default
        try fm.createDirectory(at: customDir, withIntermediateDirectories: true)
        for sharedDir in ["vae", "text"] {
            let link = customDir.appendingPathComponent(sharedDir)
            if fm.fileExists(atPath: link.path) { continue }
            let target = turboDir.appendingPathComponent(sharedDir)
            if let existing = try? fm.destinationOfSymbolicLink(atPath: link.path) {
                let oldTarget = URL(fileURLWithPath: existing, relativeTo: customDir.appendingPathComponent("", isDirectory: true))
                if oldTarget.standardizedFileURL.path == target.standardizedFileURL.path { continue }
                try fm.removeItem(at: link)
            }
            try fm.createSymbolicLink(at: link, withDestinationURL: target)
        }
    }

    private static func downloadRange(
        _ url: URL,
        _ destination: URL,
        _ offset: Int64,
        _ onProgress: @escaping @Sendable (Int64) -> Void
    ) async throws {
        var request = URLRequest(url: url)
        if offset > 0 { request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range") }
        try await withCheckedThrowingContinuation { continuation in
            let handler = RangeDownloadHandler(destination: destination, offset: offset,
                                               onProgress: onProgress, continuation: continuation)
            let session = URLSession(configuration: .default, delegate: handler, delegateQueue: nil)
            session.dataTask(with: request).resume()
            session.finishTasksAndInvalidate()
        }
    }

    private static func downloadFile(
        _ url: URL,
        _ destination: URL,
        _ onProgress: @escaping @Sendable (Double) -> Void
    ) async throws {
        try await withCheckedThrowingContinuation { continuation in
            let handler = DownloadHandler(
                destination: destination,
                onProgress:  onProgress,
                continuation: continuation
            )
            let session = URLSession(
                configuration: .default,
                delegate: handler,
                delegateQueue: nil
            )
            session.downloadTask(with: url).resume()
            session.finishTasksAndInvalidate()
        }
    }
}

// MARK: - Errors

enum ModelDownloadError: LocalizedError {
    case damagedFlash
    case damagedCheckpoint(DiTVariant)
    case scriptRequired(DiTVariant)
    case httpStatus(Int)

    var errorDescription: String? {
        switch self {
        case .damagedCheckpoint(let variant):
            return "A file for the \(variant.modelName) didn’t match the published copy. Try downloading it again."
        case .damagedFlash:
            return "A Flash file didn’t match the published copy. Download the model again."
        case .httpStatus(let code):
            return "The model server returned HTTP \(code). Check the model source and try again."
        case .scriptRequired(let v):
            return "\(v.technicalName) requires script conversion. Run: python tools/convert_weights.py --variant \(v.rawValue)"
        }
    }
}

/// Why a hosted Core AI pack couldn't be added. The model files stay installed either way.
enum CoreAIPackDownloadError: LocalizedError, Equatable {
    case notPublished(DiTVariant)
    case damaged

    var errorDescription: String? {
        switch self {
        case .notPublished(let variant):
            "The Core AI pack for the \(variant.modelName) isn’t available to download yet."
        case .damaged:
            "A Core AI pack file didn’t match the published copy. Download the pack again."
        }
    }
}

// MARK: - Ranged download bridge

/// Streams a response into a file. A 206 continues the existing bytes; any other success starts over.
private final class RangeDownloadHandler: NSObject, URLSessionDataDelegate, @unchecked Sendable {
    private let destination: URL
    private let offset: Int64
    private let onProgress: @Sendable (Int64) -> Void
    private let continuation: CheckedContinuation<Void, Error>
    // Delegate callbacks arrive one at a time on the session's serial queue.
    private var handle: FileHandle?
    private var length: Int64 = 0
    private var failure: Error?
    private var finished = false

    init(destination: URL, offset: Int64, onProgress: @escaping @Sendable (Int64) -> Void,
         continuation: CheckedContinuation<Void, Error>) {
        self.destination = destination
        self.offset = offset
        self.onProgress = onProgress
        self.continuation = continuation
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void) {
        do {
            guard let http = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
            if http.statusCode == 206, offset > 0 {
                let file = try FileHandle(forWritingTo: destination)
                length = Int64(try file.seekToEnd())
                guard length == offset else { throw URLError(.cannotWriteToFile) }
                handle = file
            } else {
                try ModelDownloader.validateResponse(response)
                FileManager.default.createFile(atPath: destination.path, contents: nil)
                handle = try FileHandle(forWritingTo: destination)
                length = 0
            }
            completionHandler(.allow)
        } catch {
            failure = error
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        do {
            try handle?.write(contentsOf: data)
            length += Int64(data.count)
            onProgress(length)
        } catch {
            failure = error
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        try? handle?.close()
        handle = nil
        guard !finished else { return }
        finished = true
        if let failure = failure ?? error { continuation.resume(throwing: failure) }
        else { continuation.resume() }
    }
}

// MARK: - URLSessionDownloadDelegate bridge

private final class DownloadHandler: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {

    private let destination:  URL
    private let onProgress:   @Sendable (Double) -> Void
    private let continuation: CheckedContinuation<Void, Error>
    private var finished = false

    init(
        destination:  URL,
        onProgress:   @escaping @Sendable (Double) -> Void,
        continuation: CheckedContinuation<Void, Error>
    ) {
        self.destination  = destination
        self.onProgress   = onProgress
        self.continuation = continuation
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData _: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        guard totalBytesExpectedToWrite > 0 else { return }
        onProgress(Double(totalBytesWritten) / Double(totalBytesExpectedToWrite))
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        do {
            try ModelDownloader.validateResponse(downloadTask.response)
            if FileManager.default.fileExists(atPath: destination.path) {
                try FileManager.default.removeItem(at: destination)
            }
            try FileManager.default.moveItem(at: location, to: destination)
            complete(with: nil)
        } catch {
            complete(with: error)
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        if let error { complete(with: error) }
    }

    private func complete(with error: Error?) {
        guard !finished else { return }
        finished = true
        if let error {
            continuation.resume(throwing: error)
        } else {
            continuation.resume()
        }
    }
}
