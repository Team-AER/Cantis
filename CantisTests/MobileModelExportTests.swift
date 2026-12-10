import CryptoKit
import XCTest
@testable import Cantis

/// Sharing a model from the Mac to iPhone and iPad: the `.cantismodel` package built from an installed model (Detailed
/// links Fast's text and audio folders, as downloads do), its `Info.json`, and the checks the receiving device runs.
/// Every file is tiny and lives in a temporary folder.
final class MobileModelExportTests: XCTestCase {
    private var root: URL!
    private var models: URL { root.appending(path: "Models") }
    private var sft: URL { models.appending(path: DiTVariant.sft.mlxDirectoryName) }
    private var turbo: URL { models.appending(path: DiTVariant.turbo.mlxDirectoryName) }
    private var sftPack: URL { root.appending(path: "Packs/sft") }
    private var turboPack: URL { root.appending(path: "Packs/turbo") }
    private var digests: MobileModelDigests!

    override func setUpWithError() throws {
        root = URL.temporaryDirectory.appending(path: "MobileModelExportTests-\(UUID())", directoryHint: .isDirectory)
        digests = MobileModelDigests(file: root.appending(path: "Caches/MobileModelDigests.json"))
        // Fast owns the text encoder and audio codec; Detailed links to them.
        try write("text/text_weights.safetensors", "text weights", in: turbo)
        try write("text/text_vocab.json", "{\"a\":1}", in: turbo)
        try write("text/text_merges.txt", "a b", in: turbo)
        try write("vae/vae_weights.safetensors", "vae weights", in: turbo)
        try write("dit/dit_weights.safetensors", "turbo dit", in: turbo)
        try write("dit/silence_latent.safetensors", "silence", in: turbo)
        try write("dit/dit_weights.safetensors", "sft dit", in: sft)
        try write("dit/silence_latent.safetensors", "silence", in: sft)
        for folder in ["text", "vae"] {
            try FileManager.default.createSymbolicLink(at: sft.appending(path: folder), withDestinationURL: turbo.appending(path: folder))
        }
        try makePack(at: sftPack, weights: sft)
        try makePack(at: turboPack, weights: turbo)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func write(_ path: String, _ text: String, in folder: URL) throws {
        try write(Data(text.utf8), to: folder.appending(path: path))
    }

    private func write(_ data: Data, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
    }

    /// A pack in the published layout, each stage compiled against `weights` (decoder included, which isn't shared).
    private func makePack(at pack: URL, weights: URL) throws {
        let stages = MobileModelPackage.stages(for: .sft) + [
            MobileModelPackage.Stage(folder: "dit/CoreAIDecoder", program: "Decoder.aimodel",
                                     weights: "dit/dit_weights.safetensors", conditioning: false),
        ]
        for stage in stages {
            let folder = pack.appending(path: stage.folder)
            let program = Data("program for \(stage.folder) \(pack.lastPathComponent)".utf8)
            try write(program, to: folder.appending(path: stage.program + "/main.mlirb"))
            try write(Data(SHA256.hash(data: program)), to: folder.appending(path: stage.program + "/main.hash"))
            try write(Data("{}".utf8), to: folder.appending(path: stage.program + "/metadata.json"))
            let checkpoint = try Data(contentsOf: weights.appending(path: stage.weights))
            let hex = SHA256.hash(data: checkpoint).map { String(format: "%02x", $0) }.joined()
            try write(Data("{\"formatVersion\":1,\"weightsSHA256\":\"\(hex)\"}".utf8), to: folder.appending(path: "manifest.json"))
            if stage.conditioning { try write(Data(count: 2048 * 4), to: folder.appending(path: "null.f32")) }
        }
    }

    private func build(_ variant: DiTVariant) async throws -> URL {
        let weights = variant == .sft ? sft : turbo
        let source = try XCTUnwrap(MobileModelExport.source(for: variant, weights: weights, pack: variant == .sft ? sftPack : turboPack))
        let out = root.appending(path: "Out-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        return try await MobileModelExport.build(source, in: out, digests: digests)
    }

    func testDetailedPackageHoldsTheMobileLayoutWithLinksResolved() async throws {
        let package = try await build(.sft)
        XCTAssertEqual(package.lastPathComponent, "Cantis Detailed model.cantismodel")
        XCTAssertTrue(MobileModelPackage.isPackage(package))

        let info = try MobileModelPackage.readInfo(at: package)
        XCTAssertEqual(info.pack, .sft)
        XCTAssertEqual(Set(info.files.map(\.path)), Set(MobileModelPackage.paths(for: .sft)))
        XCTAssertFalse(info.files.contains { $0.path.contains("CoreAIDecoder") }, "The app bundles the decoder")
        for entry in info.files {
            let file = package.appending(path: entry.path)
            let values = try file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
            XCTAssertEqual(values.isRegularFile, true, entry.path)
            XCTAssertNotEqual(values.isSymbolicLink, true, entry.path)
            XCTAssertEqual(Int64(values.fileSize ?? 0), entry.bytes, entry.path)
            XCTAssertEqual(try MobileModelPackage.sha256(of: file), entry.sha256, entry.path)
        }
        // Detailed's text folder is a link to Fast's: the package carries the file itself.
        XCTAssertEqual(try String(contentsOf: package.appending(path: "text/text_vocab.json"), encoding: .utf8), "{\"a\":1}")
        XCTAssertEqual(try String(contentsOf: package.appending(path: "dit/dit_weights.safetensors"), encoding: .utf8), "sft dit")
        XCTAssertNoThrow(try MobileModelPackage.verify(package, against: info))
        // Building leaves only the package behind.
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: package.deletingLastPathComponent().path),
                       [package.lastPathComponent])
    }

    func testFastPackageIsTheAddOnAlone() async throws {
        let package = try await build(.turbo)
        let info = try MobileModelPackage.readInfo(at: package)
        XCTAssertEqual(info.pack, .turbo)
        XCTAssertEqual(Set(info.files.map(\.path)), [
            "CoreAI/dit/CoreAIConditioner/manifest.json",
            "CoreAI/dit/CoreAIConditioner/Conditioner.aimodel/main.hash",
            "CoreAI/dit/CoreAIConditioner/Conditioner.aimodel/main.mlirb",
            "CoreAI/dit/CoreAIConditioner/Conditioner.aimodel/metadata.json",
            "CoreAI/dit/CoreAIConditioner/null.f32",
            "dit/dit_weights.safetensors",
            "dit/silence_latent.safetensors",
        ])
        XCTAssertEqual(try String(contentsOf: package.appending(path: "dit/dit_weights.safetensors"), encoding: .utf8), "turbo dit")
    }

    func testAddedTokensTravelWithDetailed() async throws {
        try write("text/text_added_tokens.json", "[]", in: turbo)
        let info = try MobileModelPackage.readInfo(at: try await build(.sft))
        XCTAssertTrue(info.files.contains { $0.path == MobileModelPackage.addedTokens })
    }

    func testNothingToShareWithoutThePackOrOtherModels() throws {
        XCTAssertNil(MobileModelExport.source(for: .sft, weights: sft, pack: nil))
        XCTAssertNil(MobileModelExport.source(for: .base, weights: sft, pack: sftPack))
        try FileManager.default.removeItem(at: sftPack.appending(path: "vae/CoreAIAudioVAE/manifest.json"))
        XCTAssertNil(MobileModelExport.source(for: .sft, weights: sft, pack: sftPack))
    }

    func testWeightsThatDoNotMatchThePackAreNotShared() async throws {
        try write("dit/dit_weights.safetensors", "a different checkpoint", in: sft)
        do {
            _ = try await build(.sft)
            XCTFail("Shared a checkpoint its pack wasn't compiled against")
        } catch let error as MobileModelExport.ExportError {
            XCTAssertEqual(error, .mismatch("dit/CoreAIConditioner"))
        }
    }

    func testDigestsAreCachedUntilAFileChanges() async throws {
        let file = sft.appending(path: "dit/silence_latent.safetensors")
        let first = try await digests.sha256(of: file)
        XCTAssertTrue(FileManager.default.fileExists(atPath: root.appending(path: "Caches/MobileModelDigests.json").path))
        let reloaded = MobileModelDigests(file: root.appending(path: "Caches/MobileModelDigests.json"))
        let second = try await reloaded.sha256(of: file)
        XCTAssertEqual(first, second)
        try write("dit/silence_latent.safetensors", "a longer silence", in: sft)
        let third = try await reloaded.sha256(of: file)
        XCTAssertNotEqual(third, first)
        XCTAssertEqual(third, try MobileModelPackage.sha256(of: file))
    }

    /// What the Models list offers: Detailed and Fast with their packs; nothing for a model without one, or for
    /// Exploratory. The package comes from the share item as a destination would ask for it, and a second ask reuses it.
    @MainActor func testTheModelsListOffersOnlyInstalledModelsWithPacks() async throws {
        let suite = "MobileModelExportTests-\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let engine = NativeInferenceEngine(settings: SettingsViewModel(defaults: defaults), modelDirectory: models,
                                           supportDirectory: root.appending(path: "Support"))
        let sharing = MobileModelSharing(digests: digests)
        XCTAssertNil(sharing.item(for: .sft, engine: engine), "No pack is installed for Detailed yet")
        try FileManager.default.copyItem(at: sftPack, to: sft.appending(path: "CoreAI"))
        try FileManager.default.copyItem(at: turboPack, to: turbo.appending(path: "CoreAI"))
        XCTAssertNil(sharing.item(for: .base, engine: engine))
        XCTAssertNotNil(sharing.item(for: .turbo, engine: engine))
        let item = try XCTUnwrap(sharing.item(for: .sft, engine: engine))
        let package = try await sharing.package(for: item.source)
        defer { try? FileManager.default.removeItem(at: package.deletingLastPathComponent()) }
        XCTAssertEqual(try MobileModelPackage.readInfo(at: package).pack, .sft)
        XCTAssertNil(sharing.preparing)
        let again = try await sharing.package(for: item.source)
        XCTAssertEqual(again, package, "An unchanged model is shared again without rebuilding")
    }

    // MARK: Info.json

    func testInfoRoundTripsAndRejectsOtherLayouts() throws {
        let files = MobileModelPackage.paths(for: .turbo).map {
            MobileModelPackage.Entry(path: $0, bytes: 4, sha256: String(repeating: "a", count: 64))
        }
        let info = MobileModelPackage.Info(formatVersion: 1, pack: .turbo, files: files)
        let package = root.appending(path: "Round.cantismodel", directoryHint: .isDirectory)
        try write(try JSONEncoder().encode(info), to: package.appending(path: "Info.json"))
        XCTAssertEqual(try MobileModelPackage.readInfo(at: package), info)

        func rejects(_ other: MobileModelPackage.Info, line: UInt = #line) throws {
            try write(try JSONEncoder().encode(other), to: package.appending(path: "Info.json"))
            XCTAssertThrowsError(try MobileModelPackage.readInfo(at: package), line: line)
        }
        try write(try JSONEncoder().encode(MobileModelPackage.Info(formatVersion: 2, pack: .turbo, files: files)),
                  to: package.appending(path: "Info.json"))
        XCTAssertThrowsError(try MobileModelPackage.readInfo(at: package)) {
            XCTAssertEqual($0 as? MobileModelPackage.PackageError, .unsupportedFormat(2))
        }
        try rejects(.init(formatVersion: 1, pack: .sft, files: files))
        try rejects(.init(formatVersion: 1, pack: .turbo, files: files + [files[0]]))
        try rejects(.init(formatVersion: 1, pack: .turbo,
                          files: files + [.init(path: "../escape", bytes: 1, sha256: files[0].sha256)]))
        try rejects(.init(formatVersion: 1, pack: .turbo,
                          files: [.init(path: files[0].path, bytes: 0, sha256: files[0].sha256)] + files.dropFirst()))
        try rejects(.init(formatVersion: 1, pack: .turbo,
                          files: [.init(path: files[0].path, bytes: 4, sha256: "XYZ")] + files.dropFirst()))
        try Data("not json".utf8).write(to: package.appending(path: "Info.json"))
        XCTAssertThrowsError(try MobileModelPackage.readInfo(at: package)) {
            XCTAssertEqual($0 as? MobileModelPackage.PackageError, .unreadable)
        }
    }

    func testVerificationRejectsATamperedFile() async throws {
        let package = try await build(.sft)
        let info = try MobileModelPackage.readInfo(at: package)
        let vocab = package.appending(path: "text/text_vocab.json")
        try FileManager.default.removeItem(at: vocab)
        try Data("{\"b\":1}".utf8).write(to: vocab)   // Same size, different bytes.
        XCTAssertThrowsError(try MobileModelPackage.verify(package, against: info)) {
            XCTAssertEqual($0 as? MobileModelPackage.PackageError, .mismatch("text/text_vocab.json"))
        }
        try Data("{\"a\":1}".utf8).write(to: vocab)
        XCTAssertNoThrow(try MobileModelPackage.verify(package, against: info))
        // A checkpoint of the wrong size is caught here; one of the right size, by the installer against its manifest.
        try Data("short".utf8).write(to: package.appending(path: "dit/dit_weights.safetensors"))
        XCTAssertThrowsError(try MobileModelPackage.verify(package, against: info))
    }
}
