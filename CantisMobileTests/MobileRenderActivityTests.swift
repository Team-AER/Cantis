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
        XCTAssertEqual(preparation.fraction, 0)

        studio.record(.step(current: 24, total: 60))
        XCTAssertEqual(studio.active?.id, run.id)
        let activity = MobileRenderActivity(studio.renderProgress, cancelling: studio.cancelling)
        XCTAssertEqual(activity.title, "Composing")
        // 24 of 60 steps fills 40 % of the composing share of the whole render.
        XCTAssertEqual(try XCTUnwrap(activity.fraction), 0.4 * MobileRenderActivity.composingShare, accuracy: 1e-9)
        XCTAssertEqual(activity.percentage, (0.4 * MobileRenderActivity.composingShare).formatted(.percent.precision(.fractionLength(0))))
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

    func testProgressClampsReportedCountsAndOmitsFractionsWhenIndeterminateOrCancelling() throws {
        let negative = MobileRenderActivity(.step(current: -3, total: 60), cancelling: false)
        XCTAssertEqual(negative.percentage, 0.0.formatted(.percent))
        XCTAssertEqual(negative.fraction, 0)

        let composed = MobileRenderActivity(.step(current: 60, total: 60), cancelling: false)
        XCTAssertEqual(composed.fraction, MobileRenderActivity.composingShare)

        let overrun = MobileRenderActivity(.renderingAudio(frames: 40, totalFrames: 25), cancelling: false)
        XCTAssertEqual(overrun.title, "Finishing audio")
        let decoded = MobileRenderActivity.composingShare + MobileRenderActivity.decodingShare
        XCTAssertEqual(try XCTUnwrap(overrun.fraction), decoded, accuracy: 1e-9)

        XCTAssertEqual(MobileRenderActivity(.preparing(message: "Loading denoiser"), cancelling: false).title, "Preparing")
        let decodingPreparation = MobileRenderActivity(.preparing(message: "Preparing audio decoder"), cancelling: false)
        XCTAssertEqual(decodingPreparation.title, "Finishing audio")
        XCTAssertEqual(decodingPreparation.fraction, MobileRenderActivity.composingShare)
        let saving = MobileRenderActivity(.saving, cancelling: false)
        XCTAssertEqual(saving.title, "Saving take")
        XCTAssertEqual(try XCTUnwrap(saving.fraction), decoded, accuracy: 1e-9)
        XCTAssertLessThan(decoded, 1, "Only the saved take fills the bar.")

        let unknownTotal = MobileRenderActivity(.step(current: 24, total: 0), cancelling: false)
        XCTAssertNil(unknownTotal.percentage)
        XCTAssertNil(unknownTotal.fraction)

        let cancelling = MobileRenderActivity(.step(current: 24, total: 60), cancelling: true)
        XCTAssertEqual(cancelling.title, "Cancelling")
        XCTAssertNil(cancelling.percentage)
        XCTAssertNil(cancelling.fraction)
    }

    func testFlashProgressReservesTimeForDiffusionAndDecoding() {
        let phases: [GenerationProgress] = [
            .step(current: 375, total: 390), .step(current: 376, total: 390),
            .step(current: 390, total: 390), .renderingAudio(frames: 1, totalFrames: 375),
            .renderingAudio(frames: 375, totalFrames: 375), .saving
        ]
        let values = phases.compactMap { MobileRenderActivity($0, cancelling: false, flashSteps: 15).fraction }
        XCTAssertEqual(values.count, phases.count)
        XCTAssertEqual(values.first, 0.15)
        XCTAssertEqual(values, values.sorted())
        XCTAssertLessThan(values.last ?? 1, 1)
    }

    func testWholeRenderFractionNeverFallsBackBetweenPhases() {
        let phases: [GenerationProgress] = [
            .preparing(message: "Encoding prompt"), .preparing(message: "Loading denoiser"),
            .step(current: 1, total: 60), .step(current: 30, total: 60), .step(current: 60, total: 60),
            .preparing(message: "Preparing audio decoder"),
            .renderingAudio(frames: 25, totalFrames: 750), .renderingAudio(frames: 750, totalFrames: 750),
            .saving, .completed(audioURL: URL(fileURLWithPath: "/tmp/take.wav"))
        ]
        let fractions = phases.compactMap { MobileRenderActivity($0, cancelling: false).fraction }
        XCTAssertEqual(fractions.count, phases.count)
        XCTAssertEqual(fractions, fractions.sorted(), "The bar should only move forward: \(fractions)")
        XCTAssertEqual(fractions.last, 1)
    }
}
