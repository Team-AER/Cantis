import Foundation
import XCTest
@testable import CantisMobile

@MainActor
final class MobileRenderActivityTests: XCTestCase {
    func testTrackedRenderPublishesStepAndRetainsResultUntilAcknowledged() throws {
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }

        let run = RenderMeasurement(id: UUID(), started: .now, preset: .short, prompt: "Felt piano", lyrics: "",
                                    seed: 44, profile: .sft, steps: 60, guidanceScale: 15, decoderCompute: .gpu,
                                    pairedGuidance: true)
        let files = FileManager.default
        try files.createDirectory(at: run.folder, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: run.folder) }

        let studio = MobileStudio(defaults: defaults)
        studio.beginTracking(run, at: ProcessInfo.processInfo.systemUptime)
        XCTAssertEqual(studio.active?.id, run.id)
        XCTAssertNil(studio.latestResultID)
        let preparation = MobileRenderActivity(studio.renderProgress, cancelling: studio.cancelling)
        XCTAssertEqual(preparation.title, "Preparing")
        XCTAssertNil(preparation.percentage)
        XCTAssertNil(preparation.fraction)

        studio.record(.step(current: 24, total: 60))
        XCTAssertEqual(studio.active?.id, run.id)
        let activity = MobileRenderActivity(studio.renderProgress, cancelling: studio.cancelling)
        XCTAssertEqual(activity.title, "Composing")
        XCTAssertEqual(activity.percentage, 0.4.formatted(.percent))
        XCTAssertEqual(activity.fraction, 0.4)
        let checkpoint = try JSONDecoder().decode(RenderMeasurement.self, from: Data(contentsOf: run.json))
        XCTAssertEqual(checkpoint.phase, "Denoising 24/60")

        studio.finish(.complete)
        XCTAssertNil(studio.active)
        XCTAssertNil(studio.renderProgress)
        XCTAssertEqual(studio.latestResultID, run.id)
        XCTAssertEqual(studio.history.map(\.id), [run.id])
        XCTAssertEqual(studio.history.first?.status, .complete)
        let completed = try JSONDecoder().decode(RenderMeasurement.self, from: Data(contentsOf: run.json))
        XCTAssertEqual(completed.status, .complete)

        studio.acknowledgeResult(UUID())
        XCTAssertEqual(studio.latestResultID, run.id)
        studio.acknowledgeResult(run.id)
        XCTAssertNil(studio.latestResultID)
        XCTAssertEqual(studio.history.first?.id, run.id)
    }

    func testProgressClampsReportedCountsAndOmitsFractionsWhenIndeterminateOrCancelling() {
        let negative = MobileRenderActivity(.step(current: -3, total: 60), cancelling: false)
        XCTAssertEqual(negative.percentage, 0.0.formatted(.percent))
        XCTAssertEqual(negative.fraction, 0)

        let overrun = MobileRenderActivity(.renderingAudio(frames: 40, totalFrames: 25), cancelling: false)
        XCTAssertEqual(overrun.title, "Finishing audio")
        XCTAssertEqual(overrun.percentage, 1.0.formatted(.percent))
        XCTAssertEqual(overrun.fraction, 1)

        XCTAssertEqual(MobileRenderActivity(.preparing(message: "Loading denoiser"), cancelling: false).title, "Preparing")
        let decodingPreparation = MobileRenderActivity(.preparing(message: "Preparing audio decoder"), cancelling: false)
        XCTAssertEqual(decodingPreparation.title, "Finishing audio")
        XCTAssertNil(decodingPreparation.percentage)
        XCTAssertEqual(MobileRenderActivity(.saving, cancelling: false).title, "Saving take")

        let unknownTotal = MobileRenderActivity(.step(current: 24, total: 0), cancelling: false)
        XCTAssertNil(unknownTotal.percentage)
        XCTAssertNil(unknownTotal.fraction)

        let cancelling = MobileRenderActivity(.step(current: 24, total: 60), cancelling: true)
        XCTAssertEqual(cancelling.title, "Cancelling")
        XCTAssertNil(cancelling.percentage)
        XCTAssertNil(cancelling.fraction)
    }
}
