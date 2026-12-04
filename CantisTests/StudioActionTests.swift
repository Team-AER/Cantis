import XCTest
@testable import Cantis

final class StudioActionTests: XCTestCase {
    func testToolbarOffersTheNextAvailableAction() {
        XCTAssertEqual(StudioAction(model: .notDownloaded, generating: false, canReload: false), .setup)
        XCTAssertEqual(StudioAction(model: .downloading(progress: 0.42), generating: false, canReload: false), .downloadProgress(0.42))
        XCTAssertEqual(StudioAction(model: .loading, generating: false, canReload: true), .loading)
        for state in [ModelState.downloaded, .ready] {
            XCTAssertEqual(StudioAction(model: state, generating: false, canReload: true), .generate)
        }
        XCTAssertEqual(StudioAction(model: .error("Offline"), generating: false, canReload: false), .setup)
        XCTAssertEqual(StudioAction(model: .error("Try again"), generating: false, canReload: true), .retryLoad)
    }

    func testActiveGenerationCanBeCancelledWhileTheModelLoads() {
        for state in [ModelState.loading, .ready] {
            XCTAssertEqual(StudioAction(model: state, generating: true, canReload: true), .cancel)
        }
    }
}
