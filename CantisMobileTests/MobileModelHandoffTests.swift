import CryptoKit
import XCTest
@testable import CantisMobile

/// A model shared from a Mac: the `.cantismodel` package installs through `MobilePackInstaller` like a prepared folder,
/// and a file that changed on the way is refused before anything is published. Tiny files, temporary folders.
final class MobileModelHandoffTests: XCTestCase {
    private var root: URL!
    private var documents: URL { root.appending(path: "Documents", directoryHint: .isDirectory) }

    override func setUpWithError() throws {
        root = URL.temporaryDirectory.appending(path: "MobileModelHandoffTests-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: documents, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func write(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
    }

    private static func hex(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }

    /// A package as the Mac builds it, with `Info.json` describing its files.
    private func makePackage(_ kind: MobileModelPackage.Kind, in folder: URL) throws -> (URL, MobileModelPackage.Info) {
        let package = folder.appending(path: kind.packageName + ".cantismodel", directoryHint: .isDirectory)
        var contents: [String: Data] = [:]
        for stage in MobileModelPackage.stages(for: kind) {
            let base = "CoreAI/" + stage.folder + "/"
            let weights = Data("weights for \(stage.weights)".utf8)
            let program = Data("program for \(stage.folder)".utf8)
            contents[stage.weights] = weights
            contents[base + stage.program + "/main.mlirb"] = program
            contents[base + stage.program + "/main.hash"] = Data(SHA256.hash(data: program))
            contents[base + stage.program + "/metadata.json"] = Data("{}".utf8)
            contents[base + "manifest.json"] = Data("{\"formatVersion\":1,\"weightsSHA256\":\"\(Self.hex(weights))\"}".utf8)
            if stage.conditioning { contents[base + "null.f32"] = Data(count: 2048 * 4) }
        }
        for path in MobileModelPackage.modelFiles(for: kind) { contents[path] = Data("contents of \(path)".utf8) }
        for (path, data) in contents { try write(data, to: package.appending(path: path)) }
        let info = MobileModelPackage.Info(formatVersion: 1, pack: kind, files: contents.keys.sorted().map {
            MobileModelPackage.Entry(path: $0, bytes: Int64(contents[$0]!.count), sha256: Self.hex(contents[$0]!))
        })
        try write(try JSONEncoder().encode(info), to: package.appending(path: "Info.json"))
        return (package, info)
    }

    private func install(_ pack: MobilePack, from package: URL) async throws {
        let info = try MobileModelPackage.readInfo(at: package)
        try await MobilePackInstaller.copy(pack, from: package, documents: documents,
                                           verify: { try MobileModelPackage.verify($0, against: info) }, progress: { _ in })
    }

    func testPackageLayoutIsThePreparedFolder() {
        XCTAssertEqual(Set(MobileModelPackage.paths(for: .sft)), Set(MobilePack.sft.requiredPaths))
        XCTAssertEqual(Set(MobileModelPackage.paths(for: .turbo)), Set(MobilePack.turbo.requiredPaths))
        XCTAssertEqual(Set(MobilePack.sft.stages.map(\.weights)), Set(MobileModelPackage.stages(for: .sft).map(\.weights)))
    }

    func testASharedModelInstallsAndVerifies() async throws {
        let (package, _) = try makePackage(.sft, in: root.appending(path: "Inbox"))
        try await install(.sft, from: package)
        XCTAssertTrue(MobilePack.sft.isPresent(in: documents))
        XCTAssertFalse(FileManager.default.fileExists(atPath: documents.appending(path: "SFT/Info.json").path),
                       "Only the model's own files are installed")

        let (addOn, _) = try makePackage(.turbo, in: root.appending(path: "Inbox"))
        try await install(.turbo, from: addOn)
        XCTAssertTrue(MobilePack.turbo.isPresent(in: documents))
    }

    func testAFileChangedOnTheWayIsRefused() async throws {
        let (package, _) = try makePackage(.sft, in: root)
        let merges = package.appending(path: "text/text_merges.txt")
        var bytes = try Data(contentsOf: merges)
        bytes[0] ^= 0xFF
        try bytes.write(to: merges)
        do {
            try await install(.sft, from: package)
            XCTFail("Installed a tampered model")
        } catch let error as MobileModelPackage.PackageError {
            XCTAssertEqual(error, .mismatch("text/text_merges.txt"))
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: documents.appending(path: "SFT").path), "Nothing is published")
    }

    func testAChangedCheckpointIsRefusedByItsManifest() async throws {
        let (package, _) = try makePackage(.turbo, in: root)
        let weights = package.appending(path: "dit/dit_weights.safetensors")
        var bytes = try Data(contentsOf: weights)
        bytes[bytes.count - 1] ^= 0xFF   // Same size, so only the digest chain can catch it.
        try bytes.write(to: weights)
        do {
            try await install(.turbo, from: package)
            XCTFail("Installed a tampered checkpoint")
        } catch {
            XCTAssertTrue(error is MobilePackInstaller.InstallError, "\(error)")
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: documents.appending(path: "Turbo").path))
    }

    func testOnlyACopyTheSystemMadeIsRemovedAfterImport() throws {
        let inbox = documents.appending(path: "Inbox/Cantis Detailed model.cantismodel")
        let elsewhere = root.appending(path: "Downloads/Cantis Detailed model.cantismodel")
        for url in [inbox, elsewhere] { try write(Data("{}".utf8), to: url.appending(path: "Info.json")) }
        let temporary = root.appending(path: "tmp")
        MobileModelHandoff.discard(inbox, documents: documents, temporary: temporary)
        MobileModelHandoff.discard(elsewhere, documents: documents, temporary: temporary)
        XCTAssertFalse(FileManager.default.fileExists(atPath: inbox.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: elsewhere.path), "The musician's own file in Files stays")
        XCTAssertTrue(MobileModelHandoff.accepts(elsewhere))
        XCTAssertFalse(MobileModelHandoff.accepts(root.appending(path: "take.m4a")))
    }
}
