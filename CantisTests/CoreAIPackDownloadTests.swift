import CryptoKit
import Foundation
import XCTest
@testable import Cantis

/// Hosted Core AI packs: catalog parsing, sizes, the unpublished (404) path, and staging into the pack store.
/// Every test works in a temporary folder with a fake fetch, so nothing touches the network or the app's data.
final class CoreAIPackDownloadTests: XCTestCase {
    private static let revision = String(repeating: "ab", count: 20)

    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appending(path: "CoreAIPackDownloadTests-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    // MARK: - Fixtures

    /// The bytes the fake server returns for a pack file.
    private static func content(_ path: String) -> Data { Data(("pack:" + path).utf8) }

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static let packPaths: [String] = MusicRenderer.packages.flatMap { [$0 + "/manifest.json", $0 + "/Program.aimodel/main.mlirb"] }

    private static func pack(for variant: DiTVariant, revision: String = revision) -> CoreAIPackCatalog.Pack {
        let repo = ModelDownloader.manifest(for: variant)[0].repoID
        return .init(repo: repo, revision: revision, files: packPaths.map {
            .init(path: $0, bytes: Int64(content($0).count), sha256: sha256(content($0)))
        })
    }

    private static func catalogJSON(_ packs: [String: Any], formatVersion: Int = 1) throws -> Data {
        try JSONSerialization.data(withJSONObject: ["formatVersion": formatVersion, "packs": packs])
    }

    private static func packJSON(_ pack: CoreAIPackCatalog.Pack) throws -> Any {
        try JSONSerialization.jsonObject(with: JSONEncoder().encode(pack))
    }

    /// Serves model files whole and pack files by byte range, from memory.
    /// `pack404` makes every `coreai/` path missing; `interruptAt` drops the connection inside a pack file.
    private final class FakeServer: @unchecked Sendable {
        private let lock = NSLock()
        private var fetched: [String] = []
        private var ranges: [String: [Int64]] = [:]
        var pack404 = false
        var failAfter: Int?
        var corrupt: String?
        var interruptAt: (path: String, bytes: Int)?

        var requests: [String] { lock.withLock { fetched } }
        func offsets(_ path: String) -> [Int64] { lock.withLock { ranges[path] ?? [] } }

        private func record(_ url: URL) throws {
            let count = lock.withLock { fetched.append(url.absoluteString); return fetched.count }
            if let failAfter, count > failAfter { throw URLError(.networkConnectionLost) }
        }

        func fetch(_ url: URL, _ destination: URL, _ progress: @Sendable (Double) -> Void) throws {
            try record(url)
            try Data(url.absoluteString.utf8).write(to: destination)
            progress(1)
        }

        func fetchRange(_ url: URL, _ destination: URL, _ offset: Int64, _ progress: @Sendable (Int64) -> Void) throws {
            try record(url)
            if pack404 { throw ModelDownloadError.httpStatus(404) }
            let path = String(url.path[url.path.range(of: "/coreai/")!.upperBound...])
            lock.withLock { ranges[path, default: []].append(offset) }
            let body = path == corrupt ? Data("tampered".utf8) : CoreAIPackDownloadTests.content(path)
            XCTAssertEqual(try ModelDownloader.fileSize(destination), offset, "The partial holds exactly the bytes before the range")
            let handle = try FileHandle(forWritingTo: destination)
            defer { try? handle.close() }
            try handle.seekToEnd()
            if let cut = interruptAt, cut.path == path {
                interruptAt = nil
                try handle.write(contentsOf: body[Int(offset)..<cut.bytes])
                progress(Int64(cut.bytes))
                throw URLError(.networkConnectionLost)
            }
            try handle.write(contentsOf: body[Int(offset)...])
            progress(Int64(body.count))
        }

        var downloader: ModelDownloader {
            ModelDownloader(fetch: { url, destination, progress in try self.fetch(url, destination, progress) },
                            fetchRange: { url, destination, offset, progress in
                                try self.fetchRange(url, destination, offset, progress)
                            })
        }
    }

    private final class ProgressLog: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [Double] = []
        func add(_ value: Double) { lock.withLock { values.append(value) } }
        var all: [Double] { lock.withLock { values } }
    }

    // MARK: - Catalog

    func testCommittedCatalogLoadsFromTheAppBundle() throws {
        let catalog = try CoreAIPackCatalog.loadBundled()
        let xl = try XCTUnwrap(catalog.pack(for: .xlTurbo))
        let checkpoint = ModelDownloader.xlCheckpoint
        XCTAssertEqual(xl.repo, checkpoint.repo)
        XCTAssertEqual(checkpoint.revision.count, 40)
        XCTAssertTrue(checkpoint.revision.allSatisfy(\.isHexDigit))
        XCTAssertTrue(checkpoint.files.allSatisfy { $0.sha256.count == 64 && $0.sha256.allSatisfy(\.isHexDigit) })
        XCTAssertEqual(xl.bytes + checkpoint.bytes + ModelDownloader.sharedEntries.reduce(0) { $0 + $1.bytes },
                       14_683_162_726)
        for (variant, pack) in catalog.packs {
            XCTAssertNoThrow(try CoreAIPackCatalog.validate(pack, for: variant))
        }
    }

    func testCatalogParsesPinnedPacksAndTotalsTheirSizes() throws {
        let sft = Self.pack(for: .sft)
        let catalog = try CoreAIPackCatalog(data: Self.catalogJSON(["sft": Self.packJSON(sft)]))
        let parsed = try XCTUnwrap(catalog.pack(for: .sft))
        XCTAssertNil(catalog.pack(for: .turbo))
        XCTAssertEqual(parsed, sft)
        XCTAssertEqual(parsed.files.count, 8)
        XCTAssertEqual(parsed.bytes, Self.packPaths.reduce(0) { $0 + Int64(Self.content($1).count) })
        XCTAssertEqual(parsed.remoteURL(for: parsed.files[0]).absoluteString,
                       "https://huggingface.co/Team-AER/ace-step-v1.5-sft-mlx/resolve/\(Self.revision)/coreai/" + parsed.files[0].path)
        XCTAssertEqual(try CoreAIPackCatalog(data: Self.catalogJSON([:])).packs.count, 0)
    }

    func testCatalogRejectsPacksItCannotVerify() throws {
        let good = Self.pack(for: .turbo)
        func rejects(_ key: String, _ pack: CoreAIPackCatalog.Pack, line: UInt = #line) {
            XCTAssertThrowsError(try CoreAIPackCatalog(data: Self.catalogJSON([key: Self.packJSON(pack)])), line: line)
        }
        func with(files: [CoreAIPackCatalog.File]) -> CoreAIPackCatalog.Pack {
            .init(repo: good.repo, revision: good.revision, files: files)
        }
        rejects("xl-turbo", good)
        rejects("base", good) // Hosted in another model's repo.
        rejects("turbo", .init(repo: good.repo, revision: "main", files: good.files))
        rejects("turbo", with(files: Array(good.files.dropFirst()))) // A component without its manifest.
        rejects("turbo", with(files: good.files + [.init(path: "dit/CoreAIDecoder/../../escape", bytes: 1, sha256: good.files[0].sha256)]))
        rejects("turbo", with(files: good.files + [.init(path: "notes/readme.txt", bytes: 1, sha256: good.files[0].sha256)]))
        rejects("turbo", with(files: good.files + [good.files[0]]))
        rejects("turbo", with(files: [.init(path: good.files[0].path, bytes: 0, sha256: good.files[0].sha256)] + good.files.dropFirst()))
        rejects("turbo", with(files: [.init(path: good.files[0].path, bytes: 1, sha256: "XYZ")] + good.files.dropFirst()))
        XCTAssertThrowsError(try CoreAIPackCatalog(data: Self.catalogJSON([:], formatVersion: 2))) { error in
            XCTAssertEqual(error as? CoreAIPackCatalog.CatalogError, .unsupportedFormat(2))
        }
    }

    // MARK: - Download and install

    func testFastXLCheckpointResumesAtPinnedRootAndRejectsCorruption() async throws {
        let bytes = Data("checkpoint".utf8)
        let file = CoreAIPackCatalog.File(path: "dit/dit_weights.safetensors", bytes: Int64(bytes.count),
                                         sha256: Self.sha256(bytes))
        let pack = CoreAIPackCatalog.Pack(repo: ModelDownloader.xlCheckpoint.repo, revision: Self.revision, files: [file])
        let folder = try XCTUnwrap(root)
        let partials = ModelDownloader.partialsFolder(in: folder)
        try FileManager.default.createDirectory(at: partials, withIntermediateDirectories: true)
        let partial = partials.appending(path: file.sha256)
        let output = folder.appending(path: file.path)
        try Data(repeating: 0, count: bytes.count).write(to: partial)
        do {
            try await ModelDownloader.shared.downloadPack(pack, variant: .xlTurbo, into: folder, checkpoint: true) { _ in }
            XCTFail("A full corrupt partial must fail verification")
        } catch ModelDownloadError.damagedCheckpoint(.xlTurbo) {}
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: partial.path))
        try bytes.prefix(3).write(to: partial)
        let downloader = ModelDownloader(fetchRange: { url, target, offset, progress in
            XCTAssertEqual(url.path, "/\(pack.repo)/resolve/\(pack.revision)/\(file.path)")
            XCTAssertEqual(offset, 3)
            let handle = try FileHandle(forWritingTo: target)
            defer { try? handle.close() }
            try handle.seekToEnd()
            try handle.write(contentsOf: bytes.dropFirst(Int(offset)))
            progress(file.bytes)
        })
        try await downloader.downloadPack(pack, variant: .xlTurbo, into: folder, checkpoint: true) { _ in }
        XCTAssertEqual(try Data(contentsOf: output), bytes)
    }

    func testPackDownloadResumesVerifiesAndInstallsAtomically() async throws {
        let pack = Self.pack(for: .turbo)
        let support = root.appending(path: "Support")
        let weights = root.appending(path: "Models/turbo")
        let staging = CoreAIPackStore.downloadStaging(for: .turbo, pack: pack, under: support)
        let server = FakeServer()
        server.failAfter = 3
        XCTAssertEqual(ModelDownloader.remainingBytes(of: pack, in: staging), pack.bytes)

        do {
            try await server.downloader.downloadPack(pack, variant: .turbo, into: staging) { _ in }
            XCTFail("The interrupted download finished")
        } catch {
            XCTAssertEqual((error as? URLError)?.code, .networkConnectionLost)
        }
        let kept = pack.files.prefix(3).reduce(Int64(0)) { $0 + $1.bytes }
        XCTAssertEqual(ModelDownloader.remainingBytes(of: pack, in: staging), pack.bytes - kept)

        server.failAfter = nil
        let progress = ProgressLog()
        try await server.downloader.downloadPack(pack, variant: .turbo, into: staging) { progress.add($0) }
        XCTAssertEqual(server.requests.count, 4 + pack.files.count - 3, "Verified files are not fetched again")
        XCTAssertEqual(ModelDownloader.remainingBytes(of: pack, in: staging), 0)
        XCTAssertEqual(progress.all.last, 1)
        XCTAssertEqual(progress.all, progress.all.sorted())
        XCTAssertFalse(FileManager.default.fileExists(atPath: ModelDownloader.partialsFolder(in: staging).path))

        try await CoreAIPackStore.installDownload(from: staging, weights: weights, under: support, revision: pack.revision) { _ in }
        let installed = try XCTUnwrap(CoreAIPackStore.active(for: weights, under: support))
        for file in pack.files {
            XCTAssertEqual(try Data(contentsOf: installed.appending(path: file.path)), Self.content(file.path))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: staging.path), "The download is freed once installed")
        XCTAssertEqual(CoreAIPackStore.installedRevision(for: weights, under: support), pack.revision)
    }

    func testInterruptedFileResumesFromItsPartialBytes() async throws {
        let pack = Self.pack(for: .turbo)
        let staging = CoreAIPackStore.downloadStaging(for: .turbo, pack: pack, under: root.appending(path: "Support"))
        let first = pack.files[0]
        let server = FakeServer()
        server.interruptAt = (first.path, 10)
        do {
            try await server.downloader.downloadPack(pack, variant: .turbo, into: staging) { _ in }
            XCTFail("The interrupted download finished")
        } catch {
            XCTAssertEqual((error as? URLError)?.code, .networkConnectionLost)
        }
        XCTAssertEqual(ModelDownloader.remainingBytes(of: pack, in: staging), pack.bytes - 10)

        let progress = ProgressLog()
        try await server.downloader.downloadPack(pack, variant: .turbo, into: staging) { progress.add($0) }
        XCTAssertEqual(server.offsets(first.path), [0, 10], "The second request asks only for the missing bytes")
        XCTAssertEqual(try Data(contentsOf: staging.appending(path: first.path)), Self.content(first.path))
        XCTAssertEqual(progress.all, progress.all.sorted())
        XCTAssertEqual(progress.all.last, 1)
    }

    func testUnpublishedPackReportsPlainlyAndInstallsNothing() async throws {
        let pack = Self.pack(for: .sft)
        let support = root.appending(path: "Support")
        let staging = CoreAIPackStore.downloadStaging(for: .sft, pack: pack, under: support)
        let server = FakeServer()
        server.pack404 = true
        do {
            try await server.downloader.downloadPack(pack, variant: .sft, into: staging) { _ in }
            XCTFail("Downloaded a pack that isn't published")
        } catch {
            XCTAssertEqual(error as? CoreAIPackDownloadError, .notPublished(.sft))
            XCTAssertEqual(error.localizedDescription, "The Core AI pack for the Detailed model isn’t available to download yet.")
        }
        XCTAssertEqual(ModelDownloader.remainingBytes(of: pack, in: staging), pack.bytes)
        XCTAssertNil(CoreAIPackStore.active(for: root.appending(path: "Models/sft"), under: support))
    }

    func testDamagedFileIsDiscardedAndFailedVerificationFreesTheDownload() async throws {
        let pack = Self.pack(for: .base)
        let support = root.appending(path: "Support")
        let weights = root.appending(path: "Models/base")
        let staging = CoreAIPackStore.downloadStaging(for: .base, pack: pack, under: support)
        let server = FakeServer()
        server.corrupt = pack.files[1].path
        do {
            try await server.downloader.downloadPack(pack, variant: .base, into: staging) { _ in }
            XCTFail("Accepted a file that doesn't match the catalog")
        } catch {
            XCTAssertEqual(error as? CoreAIPackDownloadError, .damaged)
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: staging.appending(path: pack.files[0].path).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: staging.appending(path: pack.files[1].path).path))

        server.corrupt = nil
        try await server.downloader.downloadPack(pack, variant: .base, into: staging) { _ in }
        do {
            try await CoreAIPackStore.installDownload(from: staging, weights: weights, under: support, revision: pack.revision) { _ in
                throw CocoaError(.fileReadCorruptFile)
            }
            XCTFail("Installed a pack that failed verification")
        } catch {
            XCTAssertEqual((error as? CocoaError)?.code, .fileReadCorruptFile)
        }
        XCTAssertNil(CoreAIPackStore.active(for: weights, under: support))
        XCTAssertFalse(FileManager.default.fileExists(atPath: staging.path))
    }

    // MARK: - Engine wiring

    @MainActor
    private func makeEngine(catalog: CoreAIPackCatalog, server: FakeServer) throws -> (NativeInferenceEngine, UserDefaults, String) {
        let domain = "CoreAIPackDownloadTests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: domain))
        // The cases follow the Detailed model, whatever the platform's default.
        let settings = SettingsViewModel(defaults: defaults)
        settings.ditVariant = .sft
        let engine = NativeInferenceEngine(
            settings: settings,
            customModels: CustomModelRegistry(storeURL: root.appending(path: "registry.json")),
            modelDirectory: root.appending(path: "Models"),
            supportDirectory: root.appending(path: "Support"),
            downloader: server.downloader,
            packCatalog: catalog,
            verifyPack: { _, _, _ in })
        return (engine, defaults, domain)
    }

    @MainActor
    func testModelDownloadIncludesItsPackInOneTotalAndInstallsIt() async throws {
        try XCTSkipUnless(MusicRenderer.isAvailable, "Packs are offered only where Core AI can run them.")
        let pack = Self.pack(for: .sft)
        let server = FakeServer()
        let (engine, defaults, domain) = try makeEngine(catalog: .init(packs: [.sft: pack]), server: server)
        defer { defaults.removePersistentDomain(forName: domain) }

        let request = ModelDownloadRequest(variant: .sft, customModel: nil, engine: engine)
        XCTAssertEqual(request.packBytes, pack.bytes)
        XCTAssertEqual(request.remainingBytes, 6_323_129_330 + pack.bytes)
        XCTAssertEqual(engine.packOffer(for: .sft), .download(bytes: pack.bytes))
        XCTAssertEqual(engine.packOffer(for: .turbo), .unavailable)

        try await request.download()
        XCTAssertTrue(engine.isDownloaded(.sft))
        XCTAssertTrue(engine.hasCoreAIPack(for: .sft))
        XCTAssertEqual(engine.packOffer(for: .sft), .none)
        XCTAssertEqual(request.remainingBytes, 0)
        XCTAssertEqual(engine.modelState, .downloaded)
        XCTAssertNil(engine.packStage)
        XCTAssertNil(engine.packFailures[.sft])
        XCTAssertEqual(server.requests.filter { $0.contains("/coreai/") }.count, pack.files.count)
    }

    @MainActor
    func testUnpublishedPackKeepsTheDownloadedModel() async throws {
        try XCTSkipUnless(MusicRenderer.isAvailable, "Packs are offered only where Core AI can run them.")
        let server = FakeServer()
        server.pack404 = true
        let (engine, defaults, domain) = try makeEngine(catalog: .init(packs: [.sft: Self.pack(for: .sft)]), server: server)
        defer { defaults.removePersistentDomain(forName: domain) }

        await engine.download(.sft)
        XCTAssertTrue(engine.isDownloaded(.sft))
        XCTAssertEqual(engine.modelState, .downloaded)
        XCTAssertEqual(engine.packOffer(for: .sft), .unavailable)
        XCTAssertEqual(engine.missingPackMessage, "The Core AI pack for the Detailed model isn’t available to download yet.")
        XCTAssertEqual(ModelDownloadRequest(variant: .sft, customModel: nil, engine: engine).remainingBytes, 0)
        XCTAssertNil(engine.activeDownloadID)
    }

    @MainActor
    func testNewerPackIsOfferedAsAnUpdateAndDeletingTheModelRemovesIt() async throws {
        try XCTSkipUnless(MusicRenderer.isAvailable, "Packs are offered only where Core AI can run them.")
        let support = root.appending(path: "Support")
        let server = FakeServer()
        let (first, defaults, domain) = try makeEngine(catalog: .init(packs: [.sft: Self.pack(for: .sft)]), server: server)
        defer { defaults.removePersistentDomain(forName: domain) }
        await first.download(.sft)
        XCTAssertEqual(first.packOffer(for: .sft), .none)

        let newer = Self.pack(for: .sft, revision: String(repeating: "cd", count: 20))
        let (engine, otherDefaults, otherDomain) = try makeEngine(catalog: .init(packs: [.sft: newer]), server: server)
        defer { otherDefaults.removePersistentDomain(forName: otherDomain) }
        XCTAssertEqual(engine.packOffer(for: .sft), .update(bytes: newer.bytes))
        await engine.downloadCoreAIPack(for: .sft)
        let weights = engine.mlxModelDirectory(for: .sft)
        XCTAssertEqual(CoreAIPackStore.installedRevision(for: weights, under: support), newer.revision)
        XCTAssertEqual(engine.packOffer(for: .sft), .none)

        // A partial download of the next revision is cleaned up with the model too.
        let partial = CoreAIPackStore.downloadStaging(for: .sft, pack: Self.pack(for: .sft), under: support)
        try FileManager.default.createDirectory(at: partial, withIntermediateDirectories: true)
        await engine.delete(.sft)
        XCTAssertFalse(engine.isDownloaded(.sft))
        XCTAssertNil(CoreAIPackStore.active(for: weights, under: support))
        XCTAssertFalse(FileManager.default.fileExists(atPath: partial.path))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: support.appending(path: "CoreAIPacks").path), [])
    }

    @MainActor
    func testPackActionTitles() {
        XCTAssertEqual(CoreAIPackDownloadButton.title(for: .download(bytes: 0)), "Finish setting up the Core AI pack")
        XCTAssertEqual(CoreAIPackDownloadButton.title(for: .download(bytes: 3_170_000_000)), "Download Core AI pack · 3.17 GB")
        XCTAssertEqual(CoreAIPackDownloadButton.title(for: .update(bytes: 3_170_000_000)), "Update Core AI pack · 3.17 GB")
        XCTAssertEqual(CoreAIPackDownloadButton.title(for: .repair(bytes: 3_170_000_000)), "Download Core AI pack again · 3.17 GB")
        XCTAssertNil(CoreAIPackDownloadButton.title(for: .unavailable))
        XCTAssertNil(CoreAIPackDownloadButton.title(for: .none))
    }
}
