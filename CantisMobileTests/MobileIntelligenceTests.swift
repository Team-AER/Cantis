import CoreGraphics
import Foundation
import XCTest
@testable import CantisMobile

/// Apple Intelligence on iPhone and iPad, with test doubles for Apple's models (the cover press is Cantis's real one):
/// lyric results as one undoable change, the cover desk pressing and steering, a chosen image treated, covers as
/// undoable changes, and a new take's cover waiting for its pressing to come to rest.
@MainActor
final class MobileIntelligenceTests: XCTestCase {
    private var suite = ""
    private var defaults: UserDefaults!

    override func setUpWithError() throws {
        suite = UUID().uuidString
        defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
    }

    override func tearDown() {
        defaults.removePersistentDomain(forName: suite)
    }

    // MARK: Lyrics

    func testAFinishedSheetGoesIntoTheDraftAsOneUndoableChange() async throws {
        let studio = MobileStudio(defaults: defaults)
        studio.draft.prompt = "Rain on the window"
        studio.draft.lyrics = "[verse]\nMy own first line"
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics))
        await intelligence.prepare()
        XCTAssertEqual(intelligence.lyricAvailability, .available)
        let undo = Self.undoManager()

        intelligence.writeLyrics(for: intelligence.lyricBrief(for: studio.draft), undoManager: undo)
        XCTAssertEqual(intelligence.inkPhase, .writing)
        try await waitUntil { intelligence.writer.state == .finished }
        XCTAssertEqual(intelligence.inkPhase, .finished)
        XCTAssertEqual(studio.draft.lyrics, "[verse]\nMy own first line", "The draft keeps its words until the ink dissolves.")

        undo.beginUndoGrouping()
        intelligence.handOffLyrics(undoManager: undo)
        undo.endUndoGrouping()
        XCTAssertNil(intelligence.inkPhase)
        XCTAssertEqual(studio.draft.lyrics, "[verse]\nStreetlights hum a borrowed tune\nNeon pooling on the avenue")
        XCTAssertTrue(intelligence.canUndoLyrics)
        XCTAssertEqual(undo.undoActionName, "Write Lyrics")

        undo.undo()
        XCTAssertEqual(studio.draft.lyrics, "[verse]\nMy own first line")
        XCTAssertFalse(intelligence.canUndoLyrics, "After an undo the field is the musician's again.")
        undo.redo()
        XCTAssertEqual(studio.draft.lyrics, "[verse]\nStreetlights hum a borrowed tune\nNeon pooling on the avenue")
    }

    func testAnInstrumentalBriefIsDeclinedWithoutInk() async throws {
        let studio = MobileStudio(defaults: defaults)
        studio.draft.prompt = "Slow strings"
        studio.draft.tagsText = "cinematic, instrumental"
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics))
        let brief = intelligence.lyricBrief(for: studio.draft)
        XCTAssertTrue(brief.isInstrumental)
        intelligence.writeLyrics(for: brief, undoManager: nil)
        XCTAssertEqual(intelligence.writer.issue?.kind, .instrumental)
        XCTAssertNil(intelligence.inkPhase)
        XCTAssertEqual(studio.draft.lyrics, "")
    }

    func testTheBriefCarriesTagsStillBeingTypedAndTheTakesLength() {
        let studio = MobileStudio(defaults: defaults)
        studio.draft.prompt = "Night drive"
        studio.draft.tagsText = "synth"
        studio.draft.duration = .short
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics))
        let brief = intelligence.lyricBrief(for: studio.draft, pendingTag: "driving")
        XCTAssertEqual(brief.tags, ["synth", "driving"])
        XCTAssertEqual(brief.seconds, Double(MobilePreset.short.rawValue))
        XCTAssertEqual(brief.description, "Night drive")
    }

    // MARK: Covers

    func testCoverChangesAreUndoableEvenAfterRemoval() async throws {
        let studio = MobileStudio(defaults: defaults)
        let take = try finishedTake(in: studio)
        defer { try? FileManager.default.removeItem(at: take.folder) }
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, artist: CoverArtist(engine: Self.covers()))
        let undo = Self.undoManager()

        undo.beginUndoGrouping()
        try intelligence.setCover(Self.image(), for: take.id, actionName: "Use Cover", undoManager: undo)
        undo.endUndoGrouping()
        let first = try XCTUnwrap(studio.history.first?.coverURL)
        undo.beginUndoGrouping()
        try intelligence.setCover(nil, for: take.id, actionName: "Remove Cover", undoManager: undo)
        undo.endUndoGrouping()
        XCTAssertNil(studio.history.first?.coverURL)
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.path), "Removing deletes the cover's file.")

        undo.undo()
        let restored = try XCTUnwrap(studio.history.first?.coverURL, "Undo brings a removed cover back from memory.")
        XCTAssertNotEqual(restored, first, "A restored cover is a new file, so jackets develop it rather than reuse a cache.")
        undo.undo()
        XCTAssertNil(studio.history.first?.coverURL)
    }

    func testTheDeskPressesCandidatesAndSteeringPressesThemAgain() async throws {
        let studio = MobileStudio(defaults: defaults)
        let take = try finishedTake(in: studio)
        defer { try? FileManager.default.removeItem(at: take.folder) }
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers()))
        await intelligence.prepare()
        XCTAssertTrue(intelligence.offersCovers, "Pressed covers need only Foundation Models.")

        intelligence.openDesk(for: take)
        XCTAssertEqual(intelligence.deskTake, take.id)
        try await waitUntil(timeout: 20) { intelligence.artist.state == .finished }
        XCTAssertEqual(intelligence.artist.candidates.count, CoverArtist.candidateCount)
        XCTAssertTrue(intelligence.artist.candidates.allSatisfy { $0.source == .pressed })

        var guidance = intelligence.artist.guidance
        guidance.palette = .neonDusk
        intelligence.artist.steer(guidance)
        try await waitUntil(timeout: 20) { intelligence.artist.state == .finished }
        XCTAssertEqual(intelligence.artist.spec?.palette, .neonDusk, "A chip the musician sets wins over the direction.")
        intelligence.closeDesk()
        XCTAssertNil(intelligence.deskTake)
    }

    func testAChosenImageComesToTheDeskPlainThenTreated() async throws {
        let studio = MobileStudio(defaults: defaults)
        let take = try finishedTake(in: studio)
        defer { try? FileManager.default.removeItem(at: take.folder) }
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers(capability: .unavailable(IntelligenceIssue(.appleIntelligenceOff)))))
        await intelligence.prepare()
        XCTAssertFalse(intelligence.offersCovers)

        let photo = Self.image(side: 256)
        intelligence.presentDesk(for: take, chosen: photo)
        XCTAssertEqual(intelligence.deskTake, take.id, "Treating the musician's own image needs no Apple Intelligence.")
        XCTAssertTrue(intelligence.artist.candidates.first?.image === photo, "The image as chosen comes first.")
        try await waitUntil(timeout: 20) { intelligence.artist.state == .finished }
        XCTAssertGreaterThan(intelligence.artist.candidates.count, 1)
        XCTAssertTrue(intelligence.artist.candidates.allSatisfy { $0.source == .chosen })
    }

    func testANewTakesCoverWaitsForItsPressingToComeToRest() async throws {
        let studio = MobileStudio(defaults: defaults)
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers()),
                                              pressArtist: CoverArtist(engine: Self.covers()))
        intelligence.coverEachTake = true
        XCTAssertTrue(defaults.bool(forKey: MobileIntelligence.coverEachTakeKey))
        await intelligence.prepare()
        XCTAssertTrue(intelligence.coversAreAutomatic)

        let run = Self.run()
        try FileManager.default.createDirectory(at: run.folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: run.folder) }
        studio.beginTracking(run, at: ProcessInfo.processInfo.systemUptime)
        intelligence.pressingOnScreen = run.id
        intelligence.renderStarted(run)
        XCTAssertEqual(intelligence.pressTake, run.id)
        try await waitUntil { !intelligence.pressArtist.candidates.isEmpty }

        studio.finish(.complete)
        intelligence.renderEnded(try XCTUnwrap(studio.history.first))
        XCTAssertTrue(intelligence.hasPressedCover(run.id))
        XCTAssertNil(studio.history.first?.coverURL, "The cover waits while Compose shows the take's pressing.")
        XCTAssertTrue(intelligence.applyPressedCover(run.id))
        XCTAssertNotNil(studio.history.first?.coverURL)
        XCTAssertFalse(intelligence.applyPressedCover(run.id), "A cover goes on once.")
    }

    func testANewTakeOffScreenGetsItsCoverAtOnce() async throws {
        let studio = MobileStudio(defaults: defaults)
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers()),
                                              pressArtist: CoverArtist(engine: Self.covers()))
        intelligence.coverEachTake = true
        await intelligence.prepare()
        let run = Self.run()
        try FileManager.default.createDirectory(at: run.folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: run.folder) }
        studio.beginTracking(run, at: ProcessInfo.processInfo.systemUptime)
        intelligence.renderStarted(run)
        studio.finish(.complete)
        intelligence.renderEnded(try XCTUnwrap(studio.history.first))
        // The cover arrives after the take finished, with no pressing on screen to wait for.
        try await waitUntil { studio.history.first?.coverURL != nil }
    }

    func testCoversForEachTakeNeedAppleIntelligence() async throws {
        let studio = MobileStudio(defaults: defaults)
        let issue = IntelligenceIssue(.appleIntelligenceOff)
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers(capability: .unavailable(issue))),
                                              pressArtist: CoverArtist(engine: Self.covers(capability: .unavailable(issue))))
        intelligence.coverEachTake = true
        await intelligence.prepare()
        XCTAssertFalse(intelligence.coversAreAutomatic)
        intelligence.renderStarted(Self.run())
        XCTAssertNil(intelligence.pressTake, "Without Apple Intelligence nothing is drawn for a new take.")
    }

    // MARK: Doubles

    private static let lyrics = LyricEngine(
        availability: { .available },
        stream: { _, _ in
            AsyncThrowingStream { continuation in
                var sheet = LyricSheet(sections: [LyricSheet.Section(kind: .verse, lines: [])])
                for line in ["Streetlights hum a borrowed tune", "Neon pooling on the avenue"] {
                    sheet.sections[0].lines.append(line)
                    continuation.yield(sheet)
                }
                continuation.finish()
            }
        })

    /// Canned art direction; the press that renders it is Cantis's real one.
    private static func covers(capability: CoverArtist.Capability = .pressed) -> CoverEngine {
        CoverEngine(prepare: { capability },
                    direct: { brief, _ in CoverSpec.fallback(for: brief) },
                    paint: { _, _ in AsyncThrowingStream { $0.finish() } })
    }

    nonisolated private static func image(side: Int = 16) -> CGImage {
        let context = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(CGColor(srgbRed: 0.12, green: 0.36, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: side, height: side))
        return context.makeImage()!
    }

    private static func undoManager() -> UndoManager {
        let undo = UndoManager()
        undo.groupsByEvent = false
        return undo
    }

    private static func run() -> RenderMeasurement {
        RenderMeasurement(id: UUID(), started: .now, preset: .short, prompt: "Neon on wet streets", lyrics: "", seed: 44,
                          profile: .sft, steps: 60, guidanceScale: 15, decoderCompute: .gpu, pairedGuidance: true)
    }

    private func finishedTake(in studio: MobileStudio) throws -> RenderMeasurement {
        let run = Self.run()
        try FileManager.default.createDirectory(at: run.folder, withIntermediateDirectories: true)
        studio.beginTracking(run, at: ProcessInfo.processInfo.systemUptime)
        studio.finish(.complete)
        return try XCTUnwrap(studio.history.first)
    }

    private func waitUntil(timeout: Double = 5, _ condition: @MainActor () -> Bool) async throws {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            if Date() > deadline { return XCTFail("Timed out waiting for a condition.") }
            try await Task.sleep(for: .milliseconds(20))
        }
    }
}
