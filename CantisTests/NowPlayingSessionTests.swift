import MediaPlayer
import XCTest
@testable import Cantis

@MainActor
final class NowPlayingSessionTests: XCTestCase {
    func testInfoCarriesTitleDurationPositionAndRate() {
        let info = NowPlayingSession.info(for: .init(title: "Felt piano", artist: "Cantis", duration: 30, elapsed: 12, isPlaying: true))
        XCTAssertEqual(info[MPMediaItemPropertyTitle] as? String, "Felt piano")
        XCTAssertEqual(info[MPMediaItemPropertyArtist] as? String, "Cantis")
        XCTAssertEqual(info[MPMediaItemPropertyPlaybackDuration] as? Double, 30)
        XCTAssertEqual(info[MPNowPlayingInfoPropertyElapsedPlaybackTime] as? Double, 12)
        XCTAssertEqual(info[MPNowPlayingInfoPropertyPlaybackRate] as? Double, 1)
    }

    func testInfoClampsPositionAndReportsPausedRate() {
        let info = NowPlayingSession.info(for: .init(title: "Mix", artist: nil, duration: 10, elapsed: 14, isPlaying: false))
        XCTAssertEqual(info[MPNowPlayingInfoPropertyElapsedPlaybackTime] as? Double, 10)
        XCTAssertEqual(info[MPNowPlayingInfoPropertyPlaybackRate] as? Double, 0)
        XCTAssertNil(info[MPMediaItemPropertyArtist])
    }

    func testPausedUpdatesDoNotClaimTheSystemControls() {
        let session = NowPlayingSession(commands: .init(play: { true }, pause: { true }, toggle: { true }, seek: { _ in true }))
        session.update(.init(title: "Take", artist: nil, duration: 5, elapsed: 0, isPlaying: false))
        XCTAssertFalse(session.isActive)
        session.update(.init(title: "Take", artist: nil, duration: 5, elapsed: 0, isPlaying: true))
        XCTAssertTrue(session.isActive)
        let other = NowPlayingSession(commands: .init(play: { true }, pause: { true }, toggle: { true }, seek: { _ in true }))
        other.update(.init(title: "Mix", artist: nil, duration: 5, elapsed: 0, isPlaying: true))
        XCTAssertTrue(other.isActive)
        XCTAssertFalse(session.isActive)
        session.clear()
        XCTAssertTrue(other.isActive)
        other.clear()
        XCTAssertFalse(other.isActive)
    }
}
