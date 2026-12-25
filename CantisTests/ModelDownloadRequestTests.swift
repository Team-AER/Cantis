import Foundation
import XCTest
@testable import Cantis

@MainActor
final class ModelDownloadRequestTests: XCTestCase {
    func testBuiltinForecastAndDownloadUseOnlyTheSelectedGeneratorAndSharedFiles() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let domain = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: domain))
        defer {
            try? FileManager.default.removeItem(at: root)
            defaults.removePersistentDomain(forName: domain)
        }
        let settings = SettingsViewModel(defaults: defaults)
        // Model files only: the published packs are covered by CoreAIPackDownloadTests.
        let engine = NativeInferenceEngine(settings: settings, modelDirectory: root, packCatalog: .init(packs: [:]))
        let turbo = engine.mlxModelDirectory(for: .turbo)
        let requests = [DiTVariant.sft, .base].map { ModelDownloadRequest(variant: $0, customModel: nil, engine: engine) }

        for request in requests {
            XCTAssertFalse(request.needsTurbo)
            XCTAssertEqual(request.packages, [request.variant])
            XCTAssertTrue(request.includesSharedFiles)
            XCTAssertEqual(request.remainingBytes, 6_323_129_330)
            let files = request.remainingFiles
            XCTAssertEqual(files.count, 6)
            XCTAssertTrue(files.filter { $0.path.hasPrefix("dit/") }.allSatisfy { $0.repoID.contains(request.variant.rawValue) })
            XCTAssertTrue(files.filter { !$0.path.hasPrefix("dit/") }.allSatisfy { $0.repoID == "Team-AER/ace-step-v1.5-mlx" })
        }
        // Seed small stand-ins for already-downloaded files; the request then needs no network.
        let shared = ModelDownloader.sharedEntries
        let first = try XCTUnwrap(shared.first)
        try place(first, in: turbo)
        XCTAssertEqual(requests[0].remainingBytes, 6_323_129_330 - first.bytes)
        for entry in shared.dropFirst() { try place(entry, in: turbo) }

        for request in requests {
            XCTAssertFalse(request.includesSharedFiles)
            XCTAssertEqual(request.remainingBytes, 4_789_742_684)
            XCTAssertTrue(request.remainingFiles.allSatisfy { $0.path.hasPrefix("dit/") })
            let directory = engine.mlxModelDirectory(for: request.variant)
            for entry in request.remainingFiles { try place(entry, in: directory) }
            XCTAssertEqual(request.remainingBytes, 0)
            XCTAssertFalse(request.installed)
            try await request.download()
            XCTAssertTrue(request.installed)
            XCTAssertFalse(engine.isDownloaded(.turbo))
        }
        XCTAssertEqual(settings.ditVariant, .defaultGenerationVariant)
    }

    func testFastXLEligibilityAndSharedDownload() throws {
        let threshold: UInt64 = 24 * 1024 * 1024 * 1024
        XCTAssertEqual(DiTVariant.studioChoices(memory: threshold - 1), [.flash, .sft, .turbo, .base])
        XCTAssertEqual(DiTVariant.studioChoices(memory: threshold), [.flash, .sft, .turbo, .xlTurbo, .base])
        XCTAssertEqual(DiTVariant.defaultGenerationVariant, .flash)
        XCTAssertEqual(DiTVariant.xlTurbo.defaultNumSteps, 8)
        XCTAssertFalse(DiTVariant.xlTurbo.respectsCFG)
        XCTAssertFalse(SoundAdapter.canTune(.xlTurbo))
        XCTAssertFalse(DiTVariant.xlBase.canDownloadInApp)
        XCTAssertFalse(DiTVariant.xlSft.canDownloadInApp)

        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = NativeInferenceEngine(modelDirectory: root, packCatalog: .init(packs: [:]))
        let request = ModelDownloadRequest(variant: .xlTurbo, customModel: nil, engine: engine)
        XCTAssertEqual(request.packages, [.xlTurbo])
        XCTAssertFalse(request.needsTurbo)
        XCTAssertTrue(request.includesSharedFiles)
        XCTAssertEqual(request.remainingBytes, 11_510_023_186)
        let turbo = engine.mlxModelDirectory(for: .turbo)
        for entry in ModelDownloader.sharedEntries { try place(entry, in: turbo) }
        XCTAssertFalse(request.includesSharedFiles)
        XCTAssertFalse(engine.isDownloaded(.turbo))
        XCTAssertEqual(request.remainingBytes, 9_976_636_540)
        let xl = engine.mlxModelDirectory(for: .xlTurbo)
        let partials = ModelDownloader.partialsFolder(in: xl)
        try FileManager.default.createDirectory(at: partials, withIntermediateDirectories: true)
        let generator = try XCTUnwrap(ModelDownloader.xlCheckpoint.files.first)
        try Data(repeating: 1, count: 1024).write(to: partials.appending(path: generator.sha256))
        XCTAssertEqual(request.remainingBytes, 9_976_636_540 - 1024)
        XCTAssertEqual(request.remainingFiles.first?.bytes, generator.bytes - 1024)
        XCTAssertFalse(request.installed)
    }

    func testLocalCustomModelRetainsItsExplicitTurboPrerequisite() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let domain = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: domain))
        defer { defaults.removePersistentDomain(forName: domain) }
        let engine = NativeInferenceEngine(settings: SettingsViewModel(defaults: defaults), modelDirectory: root)
        let custom = CustomModel(id: UUID().uuidString, displayName: "Studio model",
                                 source: .localFolder(absolutePath: root.appendingPathComponent("custom").path),
                                 baseVariant: .base, addedAt: .now)
        let request = ModelDownloadRequest(variant: .base, customModel: custom, engine: engine)
        XCTAssertTrue(request.needsTurbo)
        XCTAssertFalse(request.canDownloadTarget)
        XCTAssertEqual(request.packages, [.turbo])
        XCTAssertEqual(request.remainingBytes, 6_323_129_330)
    }

    private func place(_ entry: ModelDownloader.ManifestEntry, in directory: URL) throws {
        let file = directory.appendingPathComponent(entry.path)
        try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data([1]).write(to: file)
    }
}
