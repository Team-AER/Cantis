import SwiftData
import XCTest
@testable import Cantis

@MainActor
final class GenerationJobTests: XCTestCase {
    private var continuations: [AsyncThrowingStream<GenerationProgress, Error>.Continuation] = []
    /// A context does not keep its container alive.
    private var container: ModelContainer?

    private func draft() -> GenerationViewModel {
        let viewModel = GenerationViewModel(engine: NativeInferenceEngine())
        viewModel.prompt = "warm piano"
        viewModel.render = { [unowned self] _ in
            let (stream, continuation) = AsyncThrowingStream<GenerationProgress, Error>.makeStream()
            continuations.append(continuation)
            return stream
        }
        return viewModel
    }

    private func context() throws -> ModelContext {
        let container = try ModelContainer(for: GeneratedTrack.self, Preset.self, Tag.self,
                                           configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        self.container = container
        return container.mainContext
    }

    private func settle() async throws {
        for _ in 0..<5 { await Task.yield() }
        try await Task.sleep(for: .milliseconds(30))
    }

    func testACancelledRenderWindingDownLeavesTheNextOneAlone() async throws {
        let viewModel = draft()
        let context = try context()
        viewModel.generate(in: context)
        viewModel.cancel()
        viewModel.generate(in: context)
        try await settle()
        XCTAssertEqual(viewModel.state, .preparing)

        continuations[1].yield(.step(current: 1, total: 8))
        try await settle()
        XCTAssertEqual(viewModel.state, .generating)

        // The second render can still be cancelled: its handle survived the first one's exit.
        viewModel.cancel()
        continuations[1].yield(.step(current: 2, total: 8))
        try await settle()
        XCTAssertEqual(viewModel.state, .idle)
        XCTAssertTrue(viewModel.renderingInputs.isEmpty)
    }

    func testACancelAfterTheTakeIsSavedStillReportsItSaved() async throws {
        let viewModel = draft()
        let context = try context()
        let audio = try AudioFixtures.sineWave()
        defer { try? FileManager.default.removeItem(at: audio) }
        viewModel.generate(in: context)
        continuations[0].yield(.completed(audioURL: audio))
        try await settle()
        XCTAssertNotNil(viewModel.lastTrack)

        viewModel.cancel()
        try await settle()

        XCTAssertEqual(viewModel.state, .completed)
        XCTAssertEqual(viewModel.lastTrack?.audioFilePath, audio.standardizedFileURL.path)
    }

    func testCancellingBeforeAnythingIsSavedReportsNothingSaved() async throws {
        let viewModel = draft()
        viewModel.generate(in: try context())
        continuations[0].yield(.step(current: 1, total: 8))
        try await settle()
        viewModel.cancel()
        try await settle()
        XCTAssertEqual(viewModel.state, .idle)
        XCTAssertNil(viewModel.lastTrack)
    }

    func testTheRunningRenderHoldsItsClips() async throws {
        let viewModel = draft()
        let clip = try AudioFixtures.sineWave(duration: 2)
        defer { try? FileManager.default.removeItem(at: clip) }
        viewModel.mode = .cover
        viewModel.sourceAudioURL = clip
        viewModel.generate(in: try context())
        XCTAssertEqual(viewModel.renderingInputs, [clip])
        continuations[0].finish()
        try await settle()
        XCTAssertTrue(viewModel.renderingInputs.isEmpty)
    }
}
