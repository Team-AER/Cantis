import AVFAudio
import Foundation
import XCTest
@testable import Cantis

final class MusicStemSeparatorTests: XCTestCase {
    func testTonalAndTransientLayersStayAlignedAndReconstructStereoAcrossBlocks() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appending(path: "performance.caf")
        let frames = 54_213
        let sampleRate: Double = 48_000
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 2))
        let data = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
        data.frameLength = data.frameCapacity
        let input = try XCTUnwrap(data.floatChannelData)
        let pulseInterval = 5_001
        for i in 0..<frames {
            let tone = Float(0.20 * sin(2 * .pi * 375 * Double(i) / sampleRate))
            let pulse: Float = i % pulseInterval == 0 ? 0.70 : 0
            input[0][i] = tone + pulse
            input[1][i] = -tone + 0.5 * pulse
        }
        do {
            let file = try AVAudioFile(forWriting: source, settings: [
                AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: 2,
                AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true
            ])
            try file.write(from: data)
        }
        let stems = try await MusicStemSeparator.separate(source, method: .harmonicPercussive, into: root)
        XCTAssertEqual(stems.map { $0.deletingPathExtension().lastPathComponent }, ["Tonal", "Transients"])
        let buffers = try stems.map { url -> AVAudioPCMBuffer in
            let file = try AVAudioFile(forReading: url)
            XCTAssertEqual(file.length, AVAudioFramePosition(frames))
            XCTAssertEqual(file.processingFormat.channelCount, 2)
            let output = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(frames)))
            try file.read(into: output)
            return output
        }
        let harmonic = try XCTUnwrap(buffers[0].floatChannelData)
        let percussive = try XCTUnwrap(buffers[1].floatChannelData)
        var maxError: Float = 0
        var harmonicToneEnergy: Float = 0, percussiveToneEnergy: Float = 0
        for i in 0..<frames {
            for ch in 0..<2 {
                maxError = max(maxError, abs((harmonic[ch][i] + percussive[ch][i]) - input[ch][i]))
            }
            if i > 2048, i < frames - 2048 {
                let tonalSide = harmonic[0][i] - harmonic[1][i]
                let percussiveSide = percussive[0][i] - percussive[1][i]
                harmonicToneEnergy += tonalSide * tonalSide
                percussiveToneEnergy += percussiveSide * percussiveSide
                if i.isMultiple(of: pulseInterval) { XCTAssertGreaterThan(percussive[0][i], 0.55) }
            }
        }
        XCTAssertLessThan(maxError, 1e-6)
        XCTAssertGreaterThan(harmonicToneEnergy, 50 * percussiveToneEnergy)
        withExtendedLifetime(buffers) {}
    }

    func testCancelledSeparationDiscardsPartialTracks() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let source = try AudioFixtures.sineWave(duration: 2)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: source)
        }
        let job = Task {
            try await MusicStemSeparator.separate(source, method: .harmonicPercussive, into: root) { _ in
                withUnsafeCurrentTask { $0?.cancel() }
            }
        }
        do {
            _ = try await job.value
            XCTFail("Cancelled work must not produce tracks.")
        } catch is CancellationError {
            XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path), [])
        }
    }

    func testRealInstrumentExtraction() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let input = env["CANTIS_TEST_STEM_SOURCE"], let pack = env["CANTIS_TEST_STEM_PACK"] else {
            throw XCTSkip("Supply a recording and the HTDemucs Core AI model to test instrument extraction.")
        }
        let source = URL(fileURLWithPath: input)
        let dir = env["CANTIS_TEST_STEM_OUTPUT"].map { URL(fileURLWithPath: $0) } ??
            FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { if env["CANTIS_TEST_STEM_OUTPUT"] == nil { try? FileManager.default.removeItem(at: dir) } }
        let result = try await MusicStemSeparator.separate(source, method: .instruments, into: dir,
            model: URL(fileURLWithPath: pack))
        XCTAssertEqual(result.count, 4)
        let original = try AVAudioFile(forReading: source)
        let stems = try result.map { try AVAudioFile(forReading: $0) }
        for file in stems {
            XCTAssertEqual(file.length, original.length)
            XCTAssertEqual(file.processingFormat.channelCount, original.processingFormat.channelCount)
            XCTAssertEqual(file.processingFormat.sampleRate, original.processingFormat.sampleRate)
        }
        var reconstructionError: Float = 0
        for i in stride(from: 0, to: Int(original.length), by: 16_384) {
            let count = min(16_384, Int(original.length) - i)
            let mix = try StemPCM.read(original, from: i, count: count)
            let layers = try stems.map { try StemPCM.read($0, from: i, count: count) }
            for channel in mix.indices {
                for frame in 0..<count {
                    let sum = layers.reduce(Float.zero) { $0 + $1[channel][frame] }
                    reconstructionError = max(reconstructionError, abs(sum - mix[channel][frame]))
                }
            }
        }
        XCTAssertLessThan(reconstructionError, 1e-5)
    }
}
