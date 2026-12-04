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

        // A take paused by a call keeps its Lock Screen entry, but nothing is audible.
        let call = MobileBackgroundPlan(takePlaying: false, mixPlaying: false, takeInterrupted: true)
        XCTAssertFalse(call.stopsTake)
        XCTAssertTrue(call.stopsMix)
        XCTAssertTrue(call.deactivatesSession)
    }

    func testAnInterruptionKeepsItsTransportOnlyUntilTheMusicianReturns() {
        var interruptions = MobileInterruptions()
        interruptions.interrupt(takePlaying: true, mixPlaying: false)
        let call = interruptions.backgroundPlan(takePlaying: false, mixPlaying: false)
        XCTAssertFalse(call.stopsTake, "A take paused by a call keeps its Lock Screen entry.")
        XCTAssertTrue(call.stopsMix)

        // Back in the app, the paused take is simply paused, so the next trip out releases it.
        interruptions.clear()
        let later = interruptions.backgroundPlan(takePlaying: false, mixPlaying: false)
        XCTAssertTrue(later.stopsTake)
        XCTAssertTrue(later.stopsMix)

        interruptions.interrupt(takePlaying: false, mixPlaying: true)
        XCTAssertFalse(interruptions.backgroundPlan(takePlaying: false, mixPlaying: false).stopsMix)
        XCTAssertTrue(interruptions.backgroundPlan(takePlaying: false, mixPlaying: false).stopsTake,
                      "Only a transport that was playing is marked.")
    }

    func testSidebarFoldsForANarrowMixUnlessExpanded() {
        let automatic = MobileSidebarChoice.automatic
        XCTAssertTrue(automatic.isCollapsed(in: .mix, width: 1024))
        XCTAssertFalse(automatic.isCollapsed(in: .mix, width: 1180))
        XCTAssertFalse(automatic.isCollapsed(in: .compose, width: 1024))

        // Expanding over a narrow Mix sticks, including on a later visit.
        let expanded = automatic.toggled(in: .mix, width: 1024)
        XCTAssertEqual(expanded, .expanded)
        XCTAssertFalse(expanded.isCollapsed(in: .mix, width: 1024))
        // Collapsing it again there returns to the automatic rule.
        XCTAssertEqual(expanded.toggled(in: .mix, width: 1024), .automatic)

        // Collapsing elsewhere is an explicit choice that holds everywhere; expanding returns to automatic.
        let collapsed = automatic.toggled(in: .library, width: 1366)
        XCTAssertEqual(collapsed, .collapsed)
        XCTAssertTrue(collapsed.isCollapsed(in: .compose, width: 1366))
        XCTAssertEqual(collapsed.toggled(in: .library, width: 1366), .automatic)
    }

    func testSpacePausesWhatIsAudibleThenPlaysThePagesTransport() {
        XCTAssertEqual(MobileSpaceTarget.resolve(inMix: true, mixAvailable: true, mixPlaying: false,
                                                 takeLoaded: true, takePlaying: true), .take)
        XCTAssertEqual(MobileSpaceTarget.resolve(inMix: false, mixAvailable: true, mixPlaying: true,
                                                 takeLoaded: true, takePlaying: false), .mix)
        XCTAssertEqual(MobileSpaceTarget.resolve(inMix: true, mixAvailable: true, mixPlaying: false,
                                                 takeLoaded: true, takePlaying: false), .mix)
        XCTAssertNil(MobileSpaceTarget.resolve(inMix: true, mixAvailable: false, mixPlaying: false,
                                               takeLoaded: true, takePlaying: false))
        XCTAssertEqual(MobileSpaceTarget.resolve(inMix: false, mixAvailable: true, mixPlaying: false,
                                                 takeLoaded: true, takePlaying: false), .take)
        XCTAssertNil(MobileSpaceTarget.resolve(inMix: false, mixAvailable: true, mixPlaying: false,
                                               takeLoaded: false, takePlaying: false))
    }

    @MainActor
    func testPhoneKeepsThreeLanesAboveTheInspectorWhenItFits() {
        XCTAssertEqual(MobileMixView.focusedLaneCount(tracks: 5, height: 730), 3)
        XCTAssertGreaterThanOrEqual(730 - MobileMixView.focusedTimelineHeight(lanes: 3), 200)
        XCTAssertEqual(MobileMixView.focusedLaneCount(tracks: 5, height: 560), 2)
        XCTAssertEqual(MobileMixView.focusedLaneCount(tracks: 1, height: 730), 1)
        XCTAssertEqual(MobileMixView.focusedLaneCount(tracks: 2, height: 400), 2)
    }

    @MainActor
    func testDroppedAudioLandsBelowItsLaneInDropOrder() {
        func track(_ name: String) -> MixTrack {
            MixTrack(name: name, assetID: UUID(), sourceDuration: 1, channels: [0], channelPeaks: [[0.5]], trimEnd: 1)
        }
        let a = track("A"), b = track("B"), first = track("first"), second = track("second"), end = track("end")
        let placed = MobileMixStudio.placing([(a.id, [first]), (nil, [end]), (a.id, [second])], in: [a, b])
        XCTAssertEqual(placed.map(\.name), ["A", "first", "second", "B", "end"])

        // A lane removed before the import finished sends its audio to the end.
        let orphan = MobileMixStudio.placing([(UUID(), [first])], in: [a])
        XCTAssertEqual(orphan.map(\.name), ["A", "first"])
    }
}
