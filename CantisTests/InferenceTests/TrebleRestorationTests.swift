import MLX
import XCTest
@testable import Cantis

final class TrebleRestorationTests: XCTestCase {
    @MainActor func testDefaultAndOptOut() throws {
        let name = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: name))
        defer { defaults.removePersistentDomain(forName: name) }
        let settings = SettingsViewModel(defaults: defaults)
        XCTAssertTrue(settings.restoreTreble)
        settings.restoreTreble = false
        XCTAssertFalse(SettingsViewModel(defaults: defaults).restoreTreble)
        settings.resetToDefaults()
        XCTAssertTrue(SettingsViewModel(defaults: defaults).restoreTreble)
    }

    func testOffSkipsAnalysisAndModel() throws {
        let input: [Float] = [0.12, -0.4, 0.16, 0.33]
        let out = try TrebleRestoration.$enabled.withValue(false) {
            try TrebleRestoration.finish(input) { _ in XCTFail("Unexpected processing") }
        }
        XCTAssertEqual(input, out)
    }

    private func signal() -> [Float] {
        // Deterministic, broadband stereo input with a hard 12 kHz cutoff.
        var state: UInt64 = 9
        let samples: [Float] = (0..<48000).map { _ in
            state = state &* 6364136223846793005 &+ 1
            return Float(Int32(truncatingIfNeeded: state >> 32)) / Float(Int32.max) * 0.1
        }
        let bins = MLXArray(0...24000)
        let wave = MLXFFT.irfft(MLXFFT.rfft(MLXArray(samples)) * (bins .< 12000))
        return stacked([wave, wave * 0.8], axis: 1).asArray(Float.self)
    }

    func testAnalysisAndSilenceBypass() throws {
        try Device.withDefaultDevice(.cpu) {
            let cut = try XCTUnwrap(TrebleRestoration.cutoff(signal()))
            XCTAssertEqual(Double(cut), 12000, accuracy: 300)
            XCTAssertNil(try TrebleRestoration.cutoff(Array(repeating: 0, count: 96000)))
        }
    }

    func testWidebandPassesUnchanged() throws {
        try Device.withDefaultDevice(.cpu) {
            let samples = MLXRandom.normal([2 * 48_000], scale: 0.05, key: MLXRandom.key(454)).asArray(Float.self)
            let out = try TrebleRestoration.$enabled.withValue(true) {
                try TrebleRestoration.finish(samples) { _ in }
            }
            XCTAssertEqual(out, samples)
        }
    }

    func testTakeAcrossProcessingWindows() throws {
        guard TrebleRestoration.checkpoint != nil else { throw XCTSkip("Run tools/fetch_treble.sh") }
        let tile = Device.withDefaultDevice(.cpu) { signal() }
        let take = Array(repeating: tile, count: 6).flatMap { $0 }
        let restored = try TrebleRestoration.$enabled.withValue(true) {
            try TrebleRestoration.finish(take) { _ in }
        }
        XCTAssertEqual(take.count, restored.count)
        XCTAssertTrue(restored.allSatisfy { $0.isFinite && abs($0) <= 1 })
        for offset in [0, 512 * 512 * 2] {
            let range = offset..<(offset + 4096)
            XCTAssertFalse(take[range].elementsEqual(restored[range]))
        }
    }

    func testCheckpoint() throws {
        guard let url = TrebleRestoration.checkpoint else { throw XCTSkip("Run tools/fetch_treble.sh") }
        try Device.withDefaultDevice(.cpu) {
            let input = signal()
            let output = try TrebleRestoration.process(input, cutoff: 12000, url: url)
            XCTAssertEqual(output.count, input.count)
            XCTAssertTrue(output.allSatisfy { $0.isFinite && abs($0) <= 1 })
            let difference = MLXArray(output).reshaped(-1, 2) - MLXArray(input).reshaped(-1, 2)
            let change = abs(MLXFFT.rfft(difference.T))
            XCTAssertLessThan(change[0..., 0..<11000].max().item(Float.self), 0.15)
            XCTAssertGreaterThan(change[0..., 13000..<18500].max().item(Float.self), 0.2)
        }
    }
}
