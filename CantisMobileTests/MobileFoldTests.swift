import CoreGraphics
import XCTest
@testable import CantisMobile

final class MobileFoldTests: XCTestCase {
    func testOnlyAnUnfoldedHingeAcrossAWideWindowCreasesIt() {
        let inner = CGSize(width: 951, height: 669)
        XCTAssertEqual(MobileFold.foldLine(creased: true, windowSize: inner), 475.5)
        XCTAssertNil(MobileFold.foldLine(creased: false, windowSize: inner), "Folded shut, nothing creases the window.")
        XCTAssertNil(MobileFold.foldLine(creased: true, windowSize: CGSize(width: 669, height: 951)),
                     "Turned on its side, the hinge lies across the window.")
    }

    func testTheGutterCentresOnTheCrease() throws {
        // iPhone Duo's inner screen with the sidebar folded to its rail: Compose's row starts at 101 pt.
        let leading = try XCTUnwrap(MobileFold.leadingWidth(foldLine: 475.5, rowMinX: 101, rowWidth: 738, gutter: 30,
                                                             minimumLeading: 330, minimumTrailing: 260))
        XCTAssertEqual(101 + leading + 15, 475.5, accuracy: 0.5)
        XCTAssertEqual(738 - 30 - leading, 349, accuracy: 1)
    }

    func testAFoldThatWouldCrampAColumnKeepsTheUsualSplit() {
        // With the full sidebar, the brief's column would be under 300 pt wide.
        XCTAssertNil(MobileFold.leadingWidth(foldLine: 475.5, rowMinX: 197, rowWidth: 642, gutter: 30,
                                             minimumLeading: 330, minimumTrailing: 260))
        XCTAssertNil(MobileFold.leadingWidth(foldLine: nil, rowMinX: 0, rowWidth: 900, gutter: 30,
                                             minimumLeading: 100, minimumTrailing: 100))
        XCTAssertNil(MobileFold.leadingWidth(foldLine: 1200, rowMinX: 0, rowWidth: 900, gutter: 30,
                                             minimumLeading: 100, minimumTrailing: 100), "The crease misses the row.")
    }

    func testTheAutomaticSidebarFoldsToIconsOnAHalfOpenHinge() {
        let automatic = MobileSidebarChoice.automatic
        XCTAssertTrue(automatic.isCollapsed(in: .compose, width: 867, folded: true))
        XCTAssertFalse(automatic.isCollapsed(in: .compose, width: 867, folded: false))
        XCTAssertFalse(MobileSidebarChoice.expanded.isCollapsed(in: .compose, width: 867, folded: true),
                       "The musician's choice wins.")
        // Expanding over the fold sticks; collapsing it there again returns to the automatic rule.
        let expanded = automatic.toggled(in: .library, width: 867, folded: true)
        XCTAssertEqual(expanded, .expanded)
        XCTAssertEqual(expanded.toggled(in: .library, width: 867, folded: true), .automatic)
    }

    func testThePresetShelfAlwaysPeeksAtItsNextJacket() {
        for row: CGFloat in [300, 362, 373, 420, 560] {
            let width = MobileComposeView.shelfJacketWidth(row: row, minimum: 124)
            XCTAssertGreaterThanOrEqual(width, 124)
            XCTAssertLessThanOrEqual(width, 180)
            // Whatever is left after the whole jackets is a visible part of the next one, never a sliver.
            let pitch = width + 14
            let peek = (row - (row / pitch).rounded(.down) * pitch) / width
            XCTAssertGreaterThan(peek, 0.2, "Row \(row) leaves a sliver of \(peek).")
        }
        // iPhone Duo's outer screen: two whole jackets and two fifths of the third.
        XCTAssertEqual(MobileComposeView.shelfJacketWidth(row: 362, minimum: 124), 139)
    }
}
