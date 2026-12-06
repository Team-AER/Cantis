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
