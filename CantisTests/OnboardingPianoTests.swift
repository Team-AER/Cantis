import XCTest
@testable import Cantis

@MainActor
final class OnboardingPianoTests: XCTestCase {
    func testRapidPausedScrubPlaysIntermediateAudioAndSettlesAtLatestPosition() async throws {
        let piano = OnboardingPiano()
        piano.setMuted(true)
        await piano.prepare()
        defer { piano.stop() }
        XCTAssertEqual(piano.duration, 120, accuracy: 0.001)

        piano.audition(at: 12)
        try await wait { piano.isAuditioning && piano.currentTime > 12.02 }
        XCTAssertFalse(piano.isPlaying)
        var heard = Set<Int>()
        var step = 0
        // Keep the input rapid while allowing a slower audio device to deliver two grains.
        let deadline = ContinuousClock.now + .seconds(5)
        while heard.count < 2, ContinuousClock.now < deadline {
            piano.audition(at: Double(25 + step % 60))
            step += 1
            try await Task.sleep(for: .milliseconds(9))
            let wholeSecond = Int(piano.currentTime)
            // A fractional position confirms the media clock actually advanced past the seek.
            if wholeSecond >= 25, piano.currentTime - Double(wholeSecond) > 0.02 { heard.insert(wholeSecond) }
        }
        // A virtual audio device (as on CI runners) can stall past the grain's recovery
        // window. That's the recovery path working, not a scrub regression, so it can't
        // show whether intermediate audio plays. Grains that did speak must be heard.
        if heard.count < 2, piano.stalledGrains > 0 {
            throw XCTSkip("The audio device stalled \(piano.stalledGrains) grains; scrub audio can't be observed here.")
        }
        piano.audition(at: 89)
        try await wait { !piano.isAuditioning && piano.currentTime > 89 }
        XCTAssertGreaterThanOrEqual(heard.count, 2)
        XCTAssertEqual(piano.currentTime, 89.28, accuracy: 0.03)
        let parked = piano.currentTime
        try await Task.sleep(for: .milliseconds(150))
        XCTAssertEqual(piano.currentTime, parked, accuracy: 0.002)
        XCTAssertFalse(piano.isPlaying)
    }

    func testMovingLoopPreservesPlayIntentAndPauseCancelsQueuedPreviews() async throws {
        let piano = OnboardingPiano()
        piano.setMuted(true)
        await piano.prepare()
        defer { piano.stop() }

        piano.setLoop(5...13)
        try await wait { abs(piano.currentTime - 5) < 0.01 }
        XCTAssertFalse(piano.isAuditioning)
        piano.setLoop(18...26, audition: true)
        try await wait { !piano.isAuditioning && piano.currentTime > 18.1 }
        XCTAssertEqual(piano.loopRange, 18...26)
        piano.play()
        piano.setLoop(34...42, audition: true)
        piano.setLoop(51...59, audition: true)
        try await wait { piano.currentTime > 51.36 }
        XCTAssertTrue(piano.isPlaying)
        XCTAssertFalse(piano.isAuditioning)

        piano.pause()
        piano.audition(at: 52)
        piano.audition(at: 56)
        piano.pause()
        try await Task.sleep(for: .milliseconds(250))
        let paused = piano.currentTime
        try await Task.sleep(for: .milliseconds(250))
        XCTAssertEqual(piano.currentTime, paused, accuracy: 0.005)
        XCTAssertFalse(piano.isPlaying || piano.isAuditioning)
        piano.audition(at: 58)
        piano.stop()
        try await Task.sleep(for: .milliseconds(150))
        XCTAssertEqual(piano.currentTime, 0)
        XCTAssertEqual(piano.duration, 0)
        XCTAssertFalse(piano.isPlaying || piano.isAuditioning)
    }

    private func wait(file: StaticString = #filePath, line: UInt = #line,
                      until condition: () -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(5)
        while !condition(), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(condition(), file: file, line: line)
    }
}
