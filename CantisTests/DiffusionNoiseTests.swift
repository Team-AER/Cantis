import XCTest
@testable import Cantis

final class DiffusionNoiseTests: XCTestCase {
    func testGoldenStartingLatentAndOddLengthPrefix() {
        let expected: [Float] = [0.41471975, 0.65268123, -0.89188623, 1.3268336]
        let samples = DiffusionNoise.samples(count: expected.count, seed: 42)
        XCTAssertEqual(samples.count, expected.count)
        for (sample, reference) in zip(samples, expected) {
            XCTAssertEqual(sample, reference, accuracy: 1e-6)
        }
        XCTAssertEqual(DiffusionNoise.samples(count: 3, seed: 42), Array(samples.prefix(3)))
    }

    func testSignedSeedsAreIndependentAcrossRenders() {
        let baseline = DiffusionNoise.samples(count: 64, seed: -1)
        XCTAssertNotEqual(DiffusionNoise.samples(count: 64, seed: .max), baseline)
        XCTAssertEqual(DiffusionNoise.samples(count: 64, seed: -1), baseline)
    }
}
