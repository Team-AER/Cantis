import SwiftData
import XCTest
@testable import Cantis

@MainActor
final class HistoryViewModelTests: XCTestCase {
    func testSearchKeepsOpenTrackUntilDeleted() throws {
        let container = try ModelContainer(for: GeneratedTrack.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let track = GeneratedTrack(title: "Fog", prompt: "Rain on tape", lyrics: "", tags: [], duration: 30,
                                   variance: 0.5, seed: nil, generationID: UUID().uuidString)
        let context = container.mainContext
        try HistoryService(context: context).insert(track)
        let history = HistoryViewModel()
        history.selectedTrack = track

        history.query = "unrelated"
        history.refresh(context: context)
        XCTAssertTrue(history.tracks.isEmpty)
        XCTAssertEqual(history.selectedTrack?.id, track.id)

        history.query = ""
        history.refresh(context: context)
        XCTAssertEqual(history.tracks.first?.id, track.id)
        XCTAssertEqual(history.selectedTrack?.id, track.id)

        history.delete(track, context: context)
        XCTAssertNil(history.selectedTrack)
    }
}
