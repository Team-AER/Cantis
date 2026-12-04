import AVFoundation
import SwiftData
import XCTest
@testable import Cantis

@MainActor
final class PlayerContinuityTests: XCTestCase {
    private func track(_ url: URL, name: String) -> GeneratedTrack {
        GeneratedTrack(title: name, prompt: "", lyrics: "", tags: [], duration: 2, variance: 0.5, seed: nil,
                       generationID: UUID().uuidString, audioFilePath: url.path)
    }

    func testTimeLabelsIgnoreTrimSubtractionErrorAndFloorPlaybackPositions() {
        let start = 62.153389438572425
        let loopDuration = (start + 8) - start
        XCTAssertLessThan(loopDuration, 8)
        XCTAssertEqual(PlayerTime.string(loopDuration), "0:08")
        XCTAssertEqual(PlayerTime.string(7.999999), "0:07")
        XCTAssertEqual(PlayerTime.string(59.9), "0:59")
        XCTAssertEqual(PlayerTime.string(60), "1:00")
    }

    func testRemountingPlayerPreservesLibraryPlaybackAndHandoffKeepsPosition() async throws {
        let url = try AudioFixtures.sineWave(duration: 3)
        defer { try? FileManager.default.removeItem(at: url) }
        let player = PlayerViewModel()
        defer { player.playerService.shutdown() }
        player.volume = 0
        let music = track(url, name: "Library track")
        var starts = 0
        player.willPlay = { starts += 1 }
        player.load(track: music)
        player.seek(to: 0.3)
        let seekPosition = player.currentTime
        player.playPause()
        let deadline = ContinuousClock.now + .seconds(5)
        while player.currentTime <= seekPosition + 0.02, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        let positionBeforeRemount = player.currentTime
        XCTAssertGreaterThan(positionBeforeRemount, seekPosition + 0.02)
        player.load(track: music)
        XCTAssertTrue(player.isPlaying)
        XCTAssertTrue(player.hasActivePlayback)
        XCTAssertGreaterThanOrEqual(player.currentTime, positionBeforeRemount)
        player.yieldPlayback()
        let position = player.currentTime
        XCTAssertFalse(player.isPlaying)
        XCTAssertFalse(player.hasActivePlayback)
        player.load(track: music)
        XCTAssertEqual(player.currentTime, position)
        player.playPause()
        player.playPause()
        XCTAssertEqual(starts, 2)
        XCTAssertFalse(player.isPlaying)
        XCTAssertTrue(player.hasActivePlayback)
        player.stop()
        XCTAssertFalse(player.hasActivePlayback)
    }

    func testTranscodingCompletesAfterThePlayerSelectionChanges() async throws {
        let source = try AudioFixtures.sineWave(duration: 3)
        let second = try AudioFixtures.sineWave(duration: 1)
        let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { for url in [directory, source, second] { try? FileManager.default.removeItem(at: url) } }
        let url = directory.appending(path: "Export.m4a")
        let player = PlayerViewModel()
        defer { player.playerService.shutdown() }
        let music = track(source, name: "Exported track"), other = track(second, name: "Selected track")
        player.load(track: music)
        player.export(music, to: url, format: .aac)
        XCTAssertEqual(player.exportingTrack?.id, music.id)
        player.load(track: other)
        for _ in 0..<150 where player.exportingTrack != nil { try await Task.sleep(for: .milliseconds(20)) }
        XCTAssertNil(player.exportingTrack)
        XCTAssertEqual(player.loadedTrack?.id, other.id)
        XCTAssertEqual(player.lastExport?.trackID, music.id)
        XCTAssertEqual(try player.lastExport?.result.get(), url)
        XCTAssertGreaterThan(try AVAudioFile(forReading: url).length, 0)
    }

    func testExportRemainsIdentifiableAfterDeletingItsHistoryItem() throws {
        let container = try ModelContainer(for: GeneratedTrack.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let context = container.mainContext
        let source = FileManager.default.temporaryDirectory.appending(path: "Source.wav")
        let destination = FileManager.default.temporaryDirectory.appending(path: "Saved.m4a")
        let track = self.track(source, name: "Late night piano")
        try HistoryService(context: context).insert(track)
        let export = ActiveTrackExport(track, destination: destination)
        let id = track.id
        XCTAssertNotNil(export.availableTrack)

        context.delete(track)
        try context.save()
        XCTAssertNil(export.availableTrack)
        XCTAssertEqual(export.id, id)
        XCTAssertEqual(export.title, "Late night piano")
        XCTAssertEqual(export.destination, destination)
    }
}
