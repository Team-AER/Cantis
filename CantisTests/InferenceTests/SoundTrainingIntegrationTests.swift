import AVFoundation
import Foundation
import XCTest
@testable import Cantis

final class SoundTrainingIntegrationTests: XCTestCase {
    /// Opt in on an Apple silicon Mac with the built-in Turbo training files.
    @MainActor func testRecordingProducesReloadableAdapter() async throws {
        guard let path = ProcessInfo.processInfo.environment["CANTIS_TEST_TURBO_DIRECTORY"] else {
            throw XCTSkip("Set CANTIS_TEST_TURBO_DIRECTORY to the full Turbo checkpoint to exercise training.")
        }
        let base = URL(fileURLWithPath: path)
        let audio = try AudioFixtures.sineWave(frequency: 330, duration: 1)
        let destination = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer {
            try? FileManager.default.removeItem(at: audio)
            try? FileManager.default.removeItem(at: destination)
        }
        let clip = SoundTrainingClip(url: audio, caption: "A sustained clean tone")
        let outcome = try await SoundTrainingRun.run(clips: [clip], base: base, output: destination, steps: 1) { _, _ in }
        let result = outcome.url
        XCTAssertEqual(result, destination.appendingPathComponent("Versions/\(outcome.jobID.uuidString).safetensors"))
        XCTAssertEqual(outcome.losses.count, 1)
        let size = try result.resourceValues(forKeys: [.fileSizeKey]).fileSize
        XCTAssertGreaterThan(size ?? 0, 1_000)
        if #available(macOS 27, *), MusicRenderer.packageRoot(for: base, variant: .turbo, builtin: false) != nil {
            let engine = NativeInferenceEngine(turboPreviewDirectory: base)
            let service = SoundTrainingService(engine: engine)
            var completedTakes: [Int] = []
            let personal = SoundTrainingService.ListeningTake(
                title: "Version 1", sound: .init(id: UUID(), name: "Test sound", url: result, versionID: outcome.jobID, versionName: "Version 1"))
            let takes = try await service.compare(.original, personal, caption: clip.caption, seed: 42) { take, stage in
                if case .completed = stage { completedTakes.append(take) }
            }
            XCTAssertEqual(completedTakes, [0, 1])
            defer { try? FileManager.default.removeItem(at: takes.first.deletingLastPathComponent()) }
            // Compare decoded audio. AAC and ALAC can encode equal durations into different byte counts.
            func samples(_ url: URL) throws -> [Float] {
                let file = try AVAudioFile(forReading: url)
                XCTAssertEqual(file.processingFormat.sampleRate, 48_000)
                XCTAssertEqual(file.processingFormat.channelCount, 2)
                XCTAssertEqual(file.length, 480_000)
                let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 480_000))
                try file.read(into: buffer)
                XCTAssertEqual(buffer.frameLength, 480_000)
                let channels = try XCTUnwrap(buffer.floatChannelData)
                return (0..<Int(buffer.format.channelCount)).flatMap {
                    Array(UnsafeBufferPointer(start: channels[$0], count: Int(buffer.frameLength)))
                }
            }
            let original = try samples(takes.first)
            let personalized = try samples(takes.second)
            XCTAssertTrue(original != personalized, "The trained adapter should change the audio.")
        } else {
            let dit = ACEStepDiT(config: .turbo)
            try DiTWeightLoader.load(baseDir: base, into: dit)
            try SoundLoRATrainer.applyAdapter(from: result, baseIdentity: SoundTrainingRun.baseIdentity(base), to: dit.decoder)
        }
    }
    func testPausedRunResumesAndReusesPreparedRecording() async throws {
        guard let path = ProcessInfo.processInfo.environment["CANTIS_TEST_TURBO_DIRECTORY"] else {
            throw XCTSkip("Set CANTIS_TEST_TURBO_DIRECTORY to run the checkpoint test with real Turbo weights.")
        }
        let base = URL(fileURLWithPath: path)
        let audio = try AudioFixtures.sineWave(frequency: 220, duration: 1)
        let output = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: audio)
            try? FileManager.default.removeItem(at: output)
        }
        let clip = SoundTrainingClip(url: audio, caption: "A low, steady tone")
        let adapter = output.appendingPathComponent("adapter.safetensors")
        let previous = Data("previously published sound".utf8)
        try previous.write(to: adapter)
        let interrupted = Task.detached {
            try await SoundTrainingRun.run(clips: [clip], base: base, output: output, steps: 2) { message, _ in
                if message == "Training · update 2 of 2" {
                    withUnsafeCurrentTask { $0?.cancel() }
                }
            }
        }
        do {
            _ = try await interrupted.value
            XCTFail("The training worker ignored the pause.")
        } catch is CancellationError {}
        XCTAssertEqual(try Data(contentsOf: adapter), previous)
        let state = try XCTUnwrap(SoundTrainingRun.resumeInfo(in: output))
        XCTAssertEqual(state.completedSteps, 1)
        XCTAssertEqual(state.totalSteps, 2)
        let cache = output.appendingPathComponent("Training/Examples")
        let examples = try FileManager.default.contentsOfDirectory(at: cache, includingPropertiesForKeys: [.contentModificationDateKey])
        XCTAssertEqual(examples.count, 1)
        let example = try XCTUnwrap(examples.first)
        let writeDate = try example.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate

        let changed = SoundTrainingClip(url: audio, caption: "A different label")
        do {
            _ = try await SoundTrainingRun.run(clips: [changed], base: base, output: output, steps: 2, resume: true) { _, _ in }
            XCTFail("Changed dataset resumed an incompatible checkpoint.")
        } catch AdapterTrainingError.invalid {}
        XCTAssertEqual(try Data(contentsOf: adapter), previous)
        let interruptedMarker = try Data(contentsOf: output.appendingPathComponent("Training/job.json"))
        let obsolete = cache.appendingPathComponent(String(repeating: "a", count: 64) + ".safetensors")
        try Data().write(to: obsolete)
        let saved = try await SoundTrainingRun.run(clips: [clip], base: base, output: output, steps: 2, resume: true) { _, _ in }
        XCTAssertEqual(try SafetensorsReader(url: saved.url).metadata["steps"], "2")
        // The resumed version keeps the loss of the update made before the pause.
        XCTAssertEqual(saved.losses.count, 2)
        XCTAssertNotNil(try SafetensorsReader(url: saved.url).metadata[SoundVersionArchive.Key.finalLoss])
        // A new run publishes a new version and leaves the earlier file alone.
        XCTAssertEqual(try Data(contentsOf: adapter), previous)
        XCTAssertFalse(FileManager.default.fileExists(atPath: obsolete.path))
        XCTAssertNil(SoundTrainingRun.resumeInfo(in: output))
        // Simulate process exit after the adapter rename and before removal of the old marker.
        try interruptedMarker.write(to: output.appendingPathComponent("Training/job.json"), options: .atomic)
        XCTAssertNil(SoundTrainingRun.resumeInfo(in: output))
        XCTAssertEqual(try example.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate, writeDate)
    }

}
