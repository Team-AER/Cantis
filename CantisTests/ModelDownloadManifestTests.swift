import Foundation
import XCTest
@testable import Cantis

@MainActor
final class ModelDownloadManifestTests: XCTestCase {
    func testCurrentWeightInventorySupportsCleanTrainingAndGenerationInstall() async throws {
        let expected: Set<String> = ["dit/dit_weights.safetensors", "dit/silence_latent.safetensors",
                                     "vae/vae_weights.safetensors", "text/text_weights.safetensors",
                                     "text/text_vocab.json", "text/text_merges.txt"]
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let turbo = root.appendingPathComponent("turbo")
        let engine = NativeInferenceEngine(turboPreviewDirectory: turbo)
        XCTAssertEqual(Set(ModelDownloader.manifest(for: .turbo).map(\.path)), expected)
        XCTAssertEqual(ModelDownloader.estimatedBytes(for: .turbo), 6_323_129_330)
        XCTAssertFalse(engine.isDownloaded(.turbo))
        for path in expected {
            let url = turbo.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([0]).write(to: url)
        }
        XCTAssertTrue(SoundTrainingRun.weightsPresent(in: turbo))
        XCTAssertTrue(engine.isDownloaded(.turbo))
        for variant in [DiTVariant.sft, .base] {
            let files = ModelDownloader.manifest(for: variant)
            XCTAssertEqual(ModelDownloader.estimatedBytes(for: variant), 4_789_742_684)
            XCTAssertEqual(Set(files.map(\.path)), expected.filter { $0.hasPrefix("dit/") })
            let folder = root.appendingPathComponent(variant.rawValue)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: turbo.appendingPathComponent("dit"), to: folder.appendingPathComponent("dit"))
            try await ModelDownloader.shared.download(variant: variant, to: folder, turboDirectory: turbo, onProgress: { _ in })
            XCTAssertTrue(ModelDownloader.weightsPresent(in: folder))
            XCTAssertEqual(Set(try FileManager.default.contentsOfDirectory(atPath: folder.path)), ["dit", "vae", "text"])
        }
    }

    func testCleanBuiltinInstallsFetchOneCheckpointAndReuseSharedFilesThroughDeletion() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let registry = CustomModelRegistry(storeURL: root.appending(path: "test-registry.json"))
        let engine = NativeInferenceEngine(customModels: registry, modelDirectory: root)
        let turbo = engine.mlxModelDirectory(for: .turbo)
        let downloader = ModelDownloader { remote, destination, progress in
            try Data(remote.absoluteString.utf8).write(to: destination)
            progress(1)
        }

        for variant in [DiTVariant.sft, .base, .turbo] {
            let target = engine.mlxModelDirectory(for: variant)
            let entries = ModelDownloader.installationEntries(for: variant, in: target, turboDirectory: turbo)
            let missing = entries.filter { !fm.fileExists(atPath: $0.destination.path) }
            XCTAssertEqual(missing.count, variant == .sft ? 6 : 2)
            XCTAssertEqual(missing.reduce(Int64(0)) { $0 + $1.entry.bytes },
                           variant == .sft ? 6_323_129_330 : 4_789_742_684)
            try await downloader.download(variant: variant, to: target, turboDirectory: turbo) { _ in }
            XCTAssertTrue(engine.isDownloaded(variant))
            let source = try String(contentsOf: target.appending(path: "dit/dit_weights.safetensors"), encoding: .utf8)
            XCTAssertTrue(source.contains("/Team-AER/" + variant.mlxDirectoryName + "/"))
            if variant != .turbo {
                XCTAssertFalse(engine.isDownloaded(.turbo))
                XCTAssertFalse(fm.fileExists(atPath: turbo.appending(path: "dit").path))
                XCTAssertEqual(try fm.destinationOfSymbolicLink(atPath: target.appending(path: "text").path), turbo.appending(path: "text").path)
            }
        }

        await engine.delete(.turbo)
        XCTAssertFalse(engine.isDownloaded(.turbo))
        XCTAssertTrue(engine.isDownloaded(.sft))
        XCTAssertTrue(engine.isDownloaded(.base))
        await engine.delete(.base)
        XCTAssertTrue(engine.isDownloaded(.sft))
        await engine.delete(.sft)
        XCTAssertFalse(fm.fileExists(atPath: turbo.path))
    }

    func testImportUsesPrivateOrSharedComponentsWithoutInstallingTurbo() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let registry = CustomModelRegistry(storeURL: root.appending(path: "registry.json"))
        let engine = NativeInferenceEngine(customModels: registry, modelDirectory: root)
        let local = root.appending(path: "self-contained")
        let turbo = engine.mlxModelDirectory(for: .turbo)
        let sft = engine.mlxModelDirectory(for: .sft)
        for path in ModelDownloader.requiredWeightPaths {
            let file = local.appending(path: path)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([3]).write(to: file)
        }
        let privateModel = try engine.importLocalCustomModel(displayName: "Private", folder: local, baseVariant: .sft)
        XCTAssertTrue(engine.isDownloaded(privateModel))
        XCTAssertFalse(fm.fileExists(atPath: turbo.path))
        let thin = root.appending(path: "thin")
        try fm.createDirectory(at: thin, withIntermediateDirectories: true)
        try fm.copyItem(at: local.appending(path: "dit"), to: thin.appending(path: "dit"))
        XCTAssertThrowsError(try engine.importLocalCustomModel(displayName: "Thin", folder: thin, baseVariant: .base))
        let downloader = ModelDownloader { _, destination, _ in try Data([4]).write(to: destination) }
        try await downloader.download(variant: .sft, to: sft, turboDirectory: turbo) { _ in }
        let linked = try engine.importLocalCustomModel(displayName: "Thin", folder: thin, baseVariant: .base)
        XCTAssertTrue(engine.isDownloaded(linked))
        XCTAssertFalse(engine.isDownloaded(.turbo))
        await engine.delete(.sft)
        XCTAssertTrue(engine.isDownloaded(linked))
        XCTAssertTrue(engine.isDownloaded(privateModel))
        await engine.deleteCustom(linked)
        XCTAssertFalse(fm.fileExists(atPath: turbo.path))
        XCTAssertTrue(engine.isDownloaded(privateModel))
    }

    func testLastRegisteredSharedFileUserSurvivesBuiltinDeletion() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let registry = CustomModelRegistry(storeURL: root.appending(path: "registry.json"))
        let engine = NativeInferenceEngine(customModels: registry, modelDirectory: root)
        let turbo = engine.mlxModelDirectory(for: .turbo)
        for entry in ModelDownloader.manifest(for: .turbo) {
            let file = turbo.appending(path: entry.path)
            try fm.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data([12]).write(to: file)
        }
        let imported = root.appending(path: "local-checkpoint")
        try ModelDownloader.shared.createCustomSymlinks(in: imported, linkedTo: turbo)
        try fm.copyItem(at: turbo.appending(path: "dit"), to: imported.appending(path: "dit"))
        let custom = try engine.importLocalCustomModel(displayName: "Imported", folder: imported, baseVariant: .base)
        await engine.delete(.turbo)
        XCTAssertTrue(engine.isDownloaded(custom))
        XCTAssertFalse(engine.isDownloaded(.turbo))
        let extra = turbo.appending(path: "text/extra-vocab.txt")
        try Data([44]).write(to: extra)
        await engine.deleteCustom(custom)
        XCTAssertTrue(fm.fileExists(atPath: imported.appending(path: "dit/dit_weights.safetensors").path))
        XCTAssertFalse(fm.fileExists(atPath: turbo.appending(path: "text/text_weights.safetensors").path))
        XCTAssertEqual(try Data(contentsOf: extra), Data([44]))
    }

    func testInterruptedSFTInstallResumesOnlyTheMissingFiles() async throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let turbo = root.appending(path: "turbo")
        let sft = root.appending(path: "sft")
        let interrupted = ModelDownloader { _, file, _ in
            guard file.lastPathComponent != "vae_weights.safetensors" else { throw URLError(.networkConnectionLost) }
            try Data([1]).write(to: file)
        }
        do {
            try await interrupted.download(variant: .sft, to: sft, turboDirectory: turbo) { _ in }
            XCTFail("The simulated interruption must reach the caller")
        } catch let error as URLError {
            XCTAssertEqual(error.code, .networkConnectionLost)
        }
        XCTAssertFalse(ModelDownloader.weightsPresent(in: sft))
        let retry = ModelDownloader { _, file, _ in
            XCTAssertNotEqual(file.deletingLastPathComponent().lastPathComponent, "dit")
            try Data([2]).write(to: file)
        }
        try await retry.download(variant: .sft, to: sft, turboDirectory: turbo) { _ in }
        XCTAssertTrue(ModelDownloader.weightsPresent(in: sft))
        XCTAssertFalse(ModelDownloader.weightsPresent(in: turbo))
        XCTAssertEqual(try Data(contentsOf: sft.appending(path: "dit/dit_weights.safetensors")), Data([1]))
        XCTAssertEqual(try Data(contentsOf: sft.appending(path: "vae/vae_weights.safetensors")), Data([2]))
    }

    func testHTTPErrorPagesNeverBecomeInstalledModelFiles() throws {
        let url = try XCTUnwrap(URL(string: "https://huggingface.co/model"))
        func response(_ code: Int, _ type: String) -> HTTPURLResponse? {
            HTTPURLResponse(url: url, statusCode: code, httpVersion: nil, headerFields: ["Content-Type": type])
        }
        XCTAssertThrowsError(try ModelDownloader.validateResponse(response(404, "text/plain")))
        XCTAssertThrowsError(try ModelDownloader.validateResponse(response(200, "text/html")))
        XCTAssertNoThrow(try ModelDownloader.validateResponse(response(200, "application/octet-stream")))
        XCTAssertNoThrow(try ModelDownloader.validateResponse(response(200, "text/plain")))
    }

    func testCreatingSharedLinksPreservesExistingLanguageModelFiles() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let legacy = root.appendingPathComponent("custom/lm")
        try fm.createDirectory(at: legacy, withIntermediateDirectories: true)
        let file = legacy.appendingPathComponent("lm_weights.safetensors")
        let data = Data([12, 7, 4])
        try data.write(to: file)
        try ModelDownloader.shared.createCustomSymlinks(in: legacy.deletingLastPathComponent(), linkedTo: root.appendingPathComponent("turbo"))
        XCTAssertEqual(try Data(contentsOf: file), data)
    }
}
