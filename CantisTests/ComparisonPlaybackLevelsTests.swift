import AVFAudio
import XCTest
@testable import Cantis

@MainActor
final class ComparisonPlaybackLevelsTests: XCTestCase {
    private func fixture(folder: URL, name: String, scale: Float, transient: Bool = false) throws -> URL {
        let url = folder.appendingPathComponent(name + ".wav")
        let rate = 48_000
        var pcm = [Float]()
        for frame in 0..<(2 * rate) {
            let time = Double(frame) / Double(rate)
            let note = time < 1 ? 220.0 : 330.0
            let chord = sin(2 * .pi * note * time) + 0.5 * sin(2 * .pi * note * 1.25 * time)
            let envelope = time < 0.5 ? 0 : exp(-3 * time.truncatingRemainder(dividingBy: 0.5))
            let left = transient && frame == rate ? Float(0.98) : Float(chord * envelope) * scale
            pcm.append(contentsOf: [left, 0.75 * left])
        }
        try NativeInferenceEngine.writeTake(pcm: pcm, channels: 2, to: url, sampleRate: rate, format: .uncompressed)
        return url
    }

    private func channel(_ url: URL) throws -> [Float] {
        let audio = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
        XCTAssertEqual(audio.processingFormat.sampleRate, 48_000)
        XCTAssertEqual(audio.processingFormat.channelCount, 2)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: audio.processingFormat, frameCapacity: AVAudioFrameCount(audio.length)))
        try audio.read(into: buffer)
        XCTAssertEqual(buffer.frameLength, 96_000)
        return Array(UnsafeBufferPointer(start: buffer.floatChannelData![0], count: Int(buffer.frameLength)))
    }

    private func temporaryFolder() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        return root
    }

    func testQuietAndLoudVersionsConvergeWithoutChangingEitherSource() async throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let loud = try fixture(folder: folder, name: "a", scale: 0.45)
        let quiet = try fixture(folder: folder, name: "b", scale: 0.045)
        let before = try [Data(contentsOf: loud), Data(contentsOf: quiet)]
        let pair = try await ComparisonPlaybackLevels.prepare(original: loud, personal: quiet, in: folder)
        XCTAssertTrue(pair.matched)
        let a = try channel(pair.original), b = try channel(pair.personal)
        let maxDifference = zip(a, b).map { abs($0 - $1) }.max()!
        XCTAssertLessThan(maxDifference, 0.001)
        XCTAssertGreaterThan(b.max()!, try channel(quiet).max()! * 2)
        XCTAssertEqual(try [Data(contentsOf: loud), Data(contentsOf: quiet)], before)
    }

    func testSilentTakeDoesNotQuietTheAudibleTakeOrAmplifySilence() async throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let silent = try fixture(folder: folder, name: "silent", scale: 0)
        let music = try fixture(folder: folder, name: "music", scale: 0.03)
        let pair = try await ComparisonPlaybackLevels.prepare(original: silent, personal: music, in: folder)
        XCTAssertFalse(pair.matched)
        XCTAssertTrue(try channel(pair.original).allSatisfy { $0 == 0 })
        XCTAssertGreaterThan(try channel(pair.personal).max()!, 0.1)
    }

    func testIsolatedTransientLowersCommonTargetWithoutLimitingTheWaveform() async throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        let loud = try fixture(folder: folder, name: "loud", scale: 0.45)
        let quiet = try fixture(folder: folder, name: "transient", scale: 0.025, transient: true)
        let pair = try await ComparisonPlaybackLevels.prepare(original: loud, personal: quiet, in: folder)
        let a = try channel(pair.original), b = try channel(pair.personal)
        let input = try channel(quiet)
        let gain = b[48_000] / input[48_000]
        XCTAssertLessThanOrEqual(abs(b[48_000]), 0.892)
        XCTAssertGreaterThan(gain, 0)
        XCTAssertLessThan(a.max()!, 0.1)
        XCTAssertEqual(b[50_231], input[50_231] * gain, accuracy: 0.00001)
    }
}
