import Foundation
import XCTest
@testable import CantisMobile

final class MobileWorkspaceRulesTests: XCTestCase {
    func testBackgroundKeepsOnlyPlayingTransports() {
        let idle = MobileBackgroundPlan(takePlaying: false, mixPlaying: false)
        XCTAssertTrue(idle.stopsTake)
        XCTAssertTrue(idle.stopsMix)
        XCTAssertTrue(idle.deactivatesSession)

        let take = MobileBackgroundPlan(takePlaying: true, mixPlaying: false)
        XCTAssertFalse(take.stopsTake)
        XCTAssertTrue(take.stopsMix)
        XCTAssertFalse(take.deactivatesSession)

        let mix = MobileBackgroundPlan(takePlaying: false, mixPlaying: true)
        XCTAssertTrue(mix.stopsTake)
        XCTAssertFalse(mix.stopsMix)
        XCTAssertFalse(mix.deactivatesSession)
    }
}
