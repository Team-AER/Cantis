#if os(macOS)
import XCTest
@testable import Cantis

final class StudioSliderClicksTests: XCTestCase {
    private let interval = 0.5

    func testADoubleClickResetsWithoutTheFirstClickSettingAValue() {
        var clicks = StudioSliderClicks()
        XCTAssertEqual(clicks.press(at: 0, interval: interval), .none)
        XCTAssertEqual(clicks.move(by: 0.5), .none)
        XCTAssertTrue(clicks.release(at: 0.1))
        XCTAssertFalse(clicks.lapse(at: 0.3, interval: interval), "The first click waits inside the interval.")
        XCTAssertEqual(clicks.press(at: 0.3, interval: interval), .reset)
        XCTAssertEqual(clicks.move(by: 10), .none, "The reset press ignores its own movement.")
        XCTAssertFalse(clicks.release(at: 0.35))
        XCTAssertFalse(clicks.lapse(at: 2, interval: interval), "Nothing is left to set after the reset.")
    }

    func testASingleClickSetsItsValueOnceTheIntervalLapses() {
        var clicks = StudioSliderClicks()
        _ = clicks.press(at: 0, interval: interval)
        XCTAssertTrue(clicks.release(at: 0.05))
        XCTAssertTrue(clicks.lapse(at: 0.6, interval: interval))
        XCTAssertFalse(clicks.lapse(at: 0.7, interval: interval), "A click sets its value only once.")
        XCTAssertEqual(clicks.press(at: 0.8, interval: interval), .none, "A later press starts afresh.")
    }

    func testMovementBeyondTheSlopDragsAtOnceAndLeavesNothingWaiting() {
        var clicks = StudioSliderClicks()
        _ = clicks.press(at: 0, interval: interval)
        XCTAssertEqual(clicks.move(by: StudioSliderClicks.slop - 0.5), .none)
        XCTAssertEqual(clicks.move(by: StudioSliderClicks.slop), .follow)
        XCTAssertEqual(clicks.move(by: 0), .follow, "A drag keeps following once it has started.")
        XCTAssertFalse(clicks.release(at: 0.2))
        XCTAssertEqual(clicks.press(at: 0.3, interval: interval), .none, "A press after a drag is not a double-click.")
    }

    func testASecondPressAfterTheIntervalIsANewClick() {
        var clicks = StudioSliderClicks()
        _ = clicks.press(at: 0, interval: interval)
        _ = clicks.release(at: 0.05)
        XCTAssertEqual(clicks.press(at: 0.9, interval: interval), .none)
    }
}
#endif
