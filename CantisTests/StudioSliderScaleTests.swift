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

    func testDragsSnapWithinTwoPercentOfTheRange() {
        // 2% of an 84 dB range is 1.68 dB either side of 0 dB.
        XCTAssertEqual(gain.dragValue(atFraction: gain.fraction(of: 1.5)), 0)
        XCTAssertEqual(gain.dragValue(atFraction: gain.fraction(of: -1.5)), 0)
        XCTAssertEqual(gain.dragValue(atFraction: gain.fraction(of: 2)), 2)
        XCTAssertEqual(pan.dragValue(atFraction: 0.51), 0)
        XCTAssertEqual(pan.dragValue(atFraction: 0.35), -0.3, accuracy: 1e-9)
        let time = StudioSliderScale(range: 0...120)
        XCTAssertEqual(time.dragValue(atFraction: 0.35), 42, accuracy: 1e-9)
    }

    func testDetentOutsideTheRangeIsIgnored() {
        let scale = StudioSliderScale(range: 1...20, detent: 0)
        XCTAssertNil(scale.detent)
        XCTAssertEqual(scale.snapped(1.1), 1.1)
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
