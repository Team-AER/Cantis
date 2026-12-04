import AVFAudio
import XCTest
@testable import Cantis

final class RhythmAlignmentTests: XCTestCase {
    func testOffersAPositionForTheSamePulseWithADifferentEntrance() throws {
        try withRecordings(clipPeriod: 0.60, referencePeriod: 0.60, referenceEntrance: 0.32) { clip, reference in
            let hint = try XCTUnwrap(RhythmAlignment.hint(for: clip, against: reference))
            XCTAssertEqual(try XCTUnwrap(hint.position), 0.20, accuracy: 0.025)
            XCTAssertEqual(hint.clipBPM, 100, accuracy: 2)
            XCTAssertGreaterThanOrEqual(hint.anchors.count, 8)
        }
    }

    func testDifferentTemposProduceOrderedAnchorsWithoutAPosition() throws {
        try withRecordings(clipPeriod: 0.56, referencePeriod: 0.76, referenceEntrance: 0.12) { clip, reference in
            let hint = try XCTUnwrap(RhythmAlignment.hint(for: clip, against: reference))
            XCTAssertNil(hint.position)
            XCTAssertGreaterThan(hint.stretch, 1.2)
            XCTAssertTrue(zip(hint.anchors, hint.anchors.dropFirst()).allSatisfy {
                $0.source < $1.source && $0.target < $1.target
            })
        }
    }

    func testSilenceDoesNotProduceAHint() throws {
        try withRecordings(clipPeriod: nil, referencePeriod: 0.60, referenceEntrance: 0.12) { clip, reference in
            XCTAssertNil(try RhythmAlignment.hint(for: clip, against: reference))
        }
    }

    private func withRecordings(clipPeriod: Double?, referencePeriod: Double, referenceEntrance: Double,
                                _ check: (RhythmAlignment.Input, RhythmAlignment.Input) throws -> Void) throws {
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let clip = try makeRecording(at: directory.appending(path: "clip.caf"), period: clipPeriod, entrance: 0.12)
        let reference = try makeRecording(at: directory.appending(path: "ref.caf"), period: referencePeriod,
                                          entrance: referenceEntrance)
        try check(clip, reference)
    }

    private func makeRecording(at url: URL, period: Double?, entrance: Double) throws -> RhythmAlignment.Input {
        let duration = 10.0
        let rate = 48_000.0
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(duration * rate)))
        buffer.frameLength = buffer.frameCapacity
        let samples = try XCTUnwrap(buffer.floatChannelData)[0]
        for i in 0..<Int(buffer.frameLength) { samples[i] = 0 }
        if let period {
            for time in stride(from: entrance, to: duration - 0.08, by: period) {
                let first = Int((time * rate).rounded())
                for i in 0..<1_440 {
                    let t = Double(i) / rate
                    samples[first + i] = Float(0.65 * exp(-145 * t) * sin(2 * .pi * 520 * t))
                }
            }
        }
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        try file.write(from: buffer)
        return RhythmAlignment.Input(url: url, channels: [0], trim: 0..<duration, position: 0)
    }
}
