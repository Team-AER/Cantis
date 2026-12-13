import XCTest
@testable import Cantis

final class ClipLyricsTests: XCTestCase {
    private func words(_ spans: [(String, Double, Double)]) -> [ClipLyrics.Word] {
        spans.map { ClipLyrics.Word(text: $0.0, start: $0.1, end: $0.2) }
    }

    func testPausesBreakLinesAndFullStopsAreDropped() {
        // Word timings as SpeechAnalyzer reported them for a spoken two-line clip.
        let sung = words([("Walking", 0, 0.48), (" down", 0.48, 0.6), (" the", 0.6, 0.78), (" river.", 0.78, 1.2),
                          (" Every", 1.98, 2.3), (" little", 2.3, 2.5), (" thing", 2.5, 2.9)])
        XCTAssertEqual(ClipLyrics.lines(from: sung), "Walking down the river\nEvery little thing")
    }

    func testLongPhrasesWrapAndEmptyWordsAreSkipped() {
        var run: [(String, Double, Double)] = (0..<12).map { index in
            let start = Double(index) * 0.3
            return (" w\(index)", start, start + 0.25)
        }
        run.append(("  ", 4, 4.1))
        let lines = ClipLyrics.lines(from: words(run)).split(separator: "\n")
        XCTAssertEqual(lines.count, 2)
        XCTAssertEqual(lines[0].split(separator: " ").count, ClipLyrics.lineWords)
        XCTAssertEqual(ClipLyrics.lines(from: []), "")
    }

    func testReimagineAndRepaintUseTheirTrainedInstructions() {
        XCTAssertEqual(GenerationMode.cover.taskInstruction, "Generate audio semantic tokens based on the given conditions:")
        XCTAssertEqual(GenerationMode.repaint.taskInstruction, "Repaint the mask area based on the given conditions:")
        XCTAssertEqual(GenerationMode.text2music.taskInstruction, MusicRenderIO.textToMusicInstruction)
        XCTAssertEqual(GenerationMode.extract.taskInstruction, MusicRenderIO.textToMusicInstruction)
    }
}
