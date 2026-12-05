import XCTest
@testable import Cantis

final class StudioSliderScaleTests: XCTestCase {
    private let gain = StudioSliderScale(range: -60...24, step: 0.5, detent: 0)
    private let pan = StudioSliderScale(range: -1...1, step: 0.05, detent: 0)

    func testFractionsClampToTheRange() {
        XCTAssertEqual(pan.fraction(of: -1), 0)
        XCTAssertEqual(pan.fraction(of: 0), 0.5)
        XCTAssertEqual(pan.fraction(of: 3), 1)
        XCTAssertEqual(pan.fraction(of: .nan), 0)
        XCTAssertEqual(gain.value(atFraction: -0.2), -60)
        XCTAssertEqual(gain.value(atFraction: 2), 24)
        let empty = StudioSliderScale(range: 0...0)
        XCTAssertEqual(empty.fraction(of: 0), 0)
        XCTAssertEqual(empty.value(atFraction: 0.5), 0)
    }

    func testSteppingCountsFromTheLowerBoundAndLandsExactlyOnTheDetent() {
        XCTAssertEqual(gain.stepped(-6.2), -6)
        XCTAssertEqual(gain.stepped(-6.3), -6.5)
        XCTAssertEqual(pan.stepped(0.0001), 0)
        XCTAssertEqual(pan.stepped(-0.33), -0.35, accuracy: 1e-9)
        let odd = StudioSliderScale(range: 0...1, step: 0.3)
        XCTAssertEqual(odd.stepped(1), 0.9, accuracy: 1e-9)
        XCTAssertEqual(StudioSliderScale(range: 0...10, step: 0).step, nil)
    }

    func testDragsSnapOnlyWithinAFewPointsAndNeverSwallowANeighbouringStep() {
        // 300 pt of track over 84 dB is 3.6 pt per dB; a 0.5 dB step is about 1.8 pt.
        func gainAt(_ dB: Double, from current: Double = -6) -> Double {
            gain.dragValue(atFraction: gain.fraction(of: dB), trackLength: 300, from: current)
        }
        XCTAssertEqual(gainAt(0.2), 0)
        XCTAssertEqual(gainAt(0.5), 0.5)
        XCTAssertEqual(gainAt(-0.5), -0.5)
        XCTAssertEqual(gainAt(1), 1)
        XCTAssertEqual(gainAt(-1.5), -1.5)
        // Continuous values snap within 3 pt: 3 / 300 of a 72 dB span is 0.72 dB.
        let mac = StudioSliderScale(range: -60...12, detent: 0)
        XCTAssertEqual(mac.dragValue(atFraction: mac.fraction(of: 0.6), trackLength: 300, from: -6), 0)
        XCTAssertEqual(mac.dragValue(atFraction: mac.fraction(of: 1), trackLength: 300, from: -6), 1, accuracy: 1e-9)
        XCTAssertEqual(pan.dragValue(atFraction: 0.35, trackLength: 200, from: 0), -0.3, accuracy: 1e-9)
        let time = StudioSliderScale(range: 0...120)
        XCTAssertEqual(time.dragValue(atFraction: 0.35, trackLength: 300, from: 0), 42, accuracy: 1e-9)
    }

    func testSettledDragsReleaseOnlyPastTheWiderWindow() {
        let mac = StudioSliderScale(range: -60...12, detent: 0)
        // Capture is 0.72 dB and release 1.44 dB on a 300 pt track.
        XCTAssertEqual(mac.snapWindow(trackLength: 300, holding: false), 0.72, accuracy: 1e-9)
        XCTAssertEqual(mac.snapWindow(trackLength: 300, holding: true), 1.44, accuracy: 1e-9)
        XCTAssertEqual(mac.dragValue(atFraction: mac.fraction(of: 1.0), trackLength: 300, from: 0), 0)
        XCTAssertEqual(mac.dragValue(atFraction: mac.fraction(of: 1.0), trackLength: 300, from: 2), 1, accuracy: 1e-9)
        XCTAssertEqual(mac.dragValue(atFraction: mac.fraction(of: 1.6), trackLength: 300, from: 0), 1.6, accuracy: 1e-9)
        // Stepped scales cap the windows below a step so the neighbouring step is still reachable.
        XCTAssertEqual(gain.snapWindow(trackLength: 300, holding: false), 0.25, accuracy: 1e-9)
        XCTAssertEqual(gain.snapWindow(trackLength: 300, holding: true), 0.375, accuracy: 1e-9)
        XCTAssertEqual(gain.dragValue(atFraction: gain.fraction(of: 0.5), trackLength: 300, from: 0), 0.5)
        XCTAssertEqual(StudioSliderScale(range: 0...1).snapWindow(trackLength: 300, holding: false), 0)
    }

    func testDetentOutsideTheRangeIsIgnored() {
        let scale = StudioSliderScale(range: 1...20, detent: 0)
        XCTAssertNil(scale.detent)
        XCTAssertEqual(scale.dragValue(atFraction: scale.fraction(of: 1.1), trackLength: 300, from: 5), 1.1, accuracy: 1e-9)
    }

    func testNudgesMoveByStepsWithoutSnapping() {
        XCTAssertEqual(gain.nudged(0, by: 1), 0.5)
        XCTAssertEqual(gain.nudged(0, by: -1), -0.5)
        XCTAssertEqual(pan.nudged(0, by: 10), 0.5, accuracy: 1e-9)
        XCTAssertEqual(pan.nudged(0.98, by: 1), 1)
        let time = StudioSliderScale(range: 0...120)
        XCTAssertEqual(time.nudged(60, by: 1), 61.2, accuracy: 1e-9)
    }

    func testFillGrowsFromTheDetent() throws {
        XCTAssertNil(pan.fill(for: 0, from: .fromDetent))
        let left = try XCTUnwrap(pan.fill(for: -0.3, from: .fromDetent))
        XCTAssertEqual(left.lowerBound, 0.35, accuracy: 1e-9)
        XCTAssertEqual(left.upperBound, 0.5, accuracy: 1e-9)
        let right = try XCTUnwrap(pan.fill(for: 1, from: .fromDetent))
        XCTAssertEqual(right, 0.5...1)
        XCTAssertNil(gain.fill(for: 0, from: .fromDetent))
    }

    func testFillFromMinimumAndWithoutADetent() {
        let steps = StudioSliderScale(range: 1...100, step: 1)
        XCTAssertNil(steps.fill(for: 1, from: .fromMinimum))
        XCTAssertEqual(steps.fill(for: 100, from: .fromMinimum), 0...1)
        XCTAssertEqual(steps.fill(for: 100, from: .fromDetent), 0...1)
        XCTAssertNil(steps.fill(for: 50, from: .none))
    }

    func testDetentFeedbackFiresWhenReachingOrCrossingOnly() {
        XCTAssertTrue(pan.reachesDetent(from: -0.2, to: 0))
        XCTAssertTrue(pan.reachesDetent(from: -0.2, to: 0.2))
        XCTAssertFalse(pan.reachesDetent(from: 0, to: 0.2))
        XCTAssertFalse(pan.reachesDetent(from: 0.1, to: 0.2))
        XCTAssertFalse(pan.reachesDetent(from: 0, to: 0))
        XCTAssertFalse(StudioSliderScale(range: 0...1).reachesDetent(from: 0, to: 1))
    }
}
