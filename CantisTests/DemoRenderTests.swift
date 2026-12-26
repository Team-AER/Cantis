#if DEBUG
import AVFoundation
import XCTest
@testable import Cantis

final class DemoRenderTests: XCTestCase {
    private var directory: URL!

    override func setUp() {
        directory = FileManager.default.temporaryDirectory.appending(path: "Cantis-demo-\(UUID())", directoryHint: .isDirectory)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: directory)
    }

    func testRenderReportsEveryPassAndSavesAPlayableTake() async throws {
        var steps: [Int] = []
        var savedAudio: URL?
        for try await event in DemoRender.stream(for: GenerationParameters.default, directory: directory, pass: .milliseconds(5)) {
            switch event {
            case .step(let current, let total):
                XCTAssertEqual(total, 8)
                steps.append(current)
            case .completed(let url): savedAudio = url
            case .preparing, .renderingAudio, .restoringTreble, .saving: break
            }
        }

        XCTAssertEqual(steps, Array(1...8))
        let url = try XCTUnwrap(savedAudio)
        XCTAssertEqual(url.deletingLastPathComponent().standardizedFileURL, directory.standardizedFileURL)
        let file = try AVAudioFile(forReading: url)
        XCTAssertEqual(file.processingFormat.channelCount, 2)
        XCTAssertEqual(Double(file.length) / file.processingFormat.sampleRate, DemoRender.seconds, accuracy: 0.001)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 48_000))
        try file.read(into: buffer)
        let samples = UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength))
        XCTAssertGreaterThan(samples.map(abs).max() ?? 0, 0.05)
    }

    func testCancellingStopsTheRenderWithoutSavingAFile() async throws {
        let stream = DemoRender.stream(for: GenerationParameters.default, directory: directory, pass: .milliseconds(40))
        let consumer = Task {
            var completed = false
            for try await event in stream {
                if case .completed = event { completed = true }
            }
            return completed
        }
        try await Task.sleep(for: .milliseconds(60))
        consumer.cancel()

        let completed = try await consumer.value
        XCTAssertFalse(completed)
        try await Task.sleep(for: .milliseconds(600))
        let written = (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? []
        XCTAssertTrue(written.isEmpty)
    }

    func testTheSeedChoosesTheKey() throws {
        let first = try DemoRender.writeTones(seed: 0, in: directory)
        let second = try DemoRender.writeTones(seed: 1, in: directory)
        XCTAssertNotEqual(try Data(contentsOf: first), try Data(contentsOf: second))
    }
}
#endif
