import XCTest
@testable import Cantis

final class CoreAIPackStoreTests: XCTestCase {
    @MainActor func testFailedReplacementKeepsUsablePack() async throws {
        let fm = FileManager.default
        let support = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: support) }
        let source = support.appendingPathComponent("source")
        let weights = support.appendingPathComponent("model")
        for part in MusicRenderer.packages {
            let folder = source.appendingPathComponent(part)
            try fm.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: folder.appendingPathComponent("manifest.json"))
        }
        try await CoreAIPackStore.install(source: source, weights: weights, under: support) { _ in }
        let installed = try XCTUnwrap(CoreAIPackStore.active(for: weights, under: support))
        do {
            try await CoreAIPackStore.install(source: source, weights: weights, under: support) { _ in
                throw CocoaError(.fileReadCorruptFile)
            }
            XCTFail("Installed a pack that failed verification")
        } catch let error as CocoaError {
            XCTAssertEqual(error.code, .fileReadCorruptFile)
        }
        XCTAssertEqual(CoreAIPackStore.active(for: weights, under: support), installed)
        XCTAssertTrue(fm.fileExists(atPath: installed.appendingPathComponent("text/CoreAITextEncoder/manifest.json").path))

        let link = source.appendingPathComponent("text/CoreAITextEncoder/external")
        try fm.createSymbolicLink(at: link, withDestinationURL: weights)
        do {
            try await CoreAIPackStore.install(source: source, weights: weights, under: support) { _ in }
            XCTFail("Installed a pack that requires an external file")
        } catch {
            XCTAssertEqual(CoreAIPackStore.active(for: weights, under: support), installed)
        }
    }
}
