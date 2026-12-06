import AVFoundation
import Foundation
import XCTest
@testable import Cantis

final class CoreAIGenerationTests: XCTestCase {
    func testInstrumentAudioGateRejectsQuietResidueAndIsolatedClicks() {
        let rate = 48_000
        let phrase = (0..<rate).map { sample -> Float in
            guard sample > rate / 4, sample < rate / 2 else { return 0 }
            return Float(0.06 * sin(Double(sample) * 2 * .pi * 82 / Double(rate)))
        }
        var click = [Float](repeating: 0, count: rate)
        click[rate / 2] = 0.8
        XCTAssertTrue(MusicRenderIO.hasAudibleInstrument(phrase, channels: 1, sampleRate: rate))
        XCTAssertFalse(MusicRenderIO.hasAudibleInstrument(phrase.map { $0 * 0.1 }, channels: 1, sampleRate: rate))
        XCTAssertFalse(MusicRenderIO.hasAudibleInstrument(click, channels: 1, sampleRate: rate))
    }

    @MainActor func testRealMusicTasks() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["CANTIS_TEST_MODEL_DIRECTORY"],
              let variant = DiTVariant(rawValue: environment["CANTIS_TEST_MODEL_VARIANT"] ?? "turbo") else {
            throw XCTSkip("Supply a model directory with the matching Core AI pack to test full renders.")
        }
        let root = URL(fileURLWithPath: path)
        let renderer = try await MusicRenderer.load(from: root, variant: variant, builtin: false, adapter: nil)
        let core = try XCTUnwrap(renderer, "This real-weight test requires a usable Core AI pack.")
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let source = try AudioFixtures.sineWave(frequency: 220, duration: 1)
        defer {
            try? FileManager.default.removeItem(at: source)
            try? FileManager.default.removeItem(at: directory)
        }
        let suite = "CantisTests.CoreAIGeneration." + UUID().uuidString
        let preferences = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { preferences.removePersistentDomain(forName: suite) }
        let defaults = SettingsViewModel(defaults: preferences)
        defaults.ditVariant = variant
        for mode in [GenerationMode.text2music, .extract, .cover, .repaint] {
            let firstRun = variant == .sft && mode == .text2music
            let duration = firstRun ? 8.0 : 1.0
            let steps = firstRun ? defaults.defaultNumSteps : 2
            let guidance = firstRun ? defaults.defaultCfgScale : variant.defaultCfgScale
            if firstRun {
                XCTAssertEqual(defaults.ditVariant, .sft)
                XCTAssertEqual(steps, 60)
                XCTAssertEqual(guidance, 15)
            }
            let parameters = GenerationParameters(prompt: "A warm plucked bass", lyrics: "", tags: [],
                duration: duration, variance: 0.5, seed: 44, mode: mode, numSteps: steps, cfgScale: guidance,
                referAudioURL: mode == .extract || mode == .cover ? source : nil,
                sourceAudioURL: mode.requiresSourceAudio ? source : nil,
                repaintMaskRanges: [.init(start: 0.2, end: 0.6)])
            let finishedSampling = expectation(description: "Completed all sampling steps for " + mode.rawValue)
            let output = try await core.render(parameters, directory, .standard) { progress in
                if case let .step(current, total) = progress, current == steps, total == steps {
                    finishedSampling.fulfill()
                }
            }
            await fulfillment(of: [finishedSampling], timeout: 1)
            let file = try AVAudioFile(forReading: output)
            XCTAssertEqual(file.processingFormat.sampleRate, 48_000)
            XCTAssertEqual(file.processingFormat.channelCount, 2)
            XCTAssertEqual(file.length, AVAudioFramePosition(duration * 48_000))
            XCTAssertEqual(output.pathExtension, TakeAudioFormat.standard.fileExtension)
            let frames = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
            try file.read(into: frames)
            let data = try XCTUnwrap(frames.floatChannelData)
            let left = UnsafeBufferPointer(start: data[0], count: Int(frames.frameLength))
            XCTAssertTrue(left.allSatisfy(\.isFinite))
            XCTAssertGreaterThan(left.map(abs).max() ?? 0, 0.001, mode.rawValue)
        }
    }
}
