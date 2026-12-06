import CoreGraphics
import Foundation
import XCTest
@testable import CantisMobile

/// Apple Intelligence on iPhone and iPad, with test doubles for Apple's models: lyric results as one undoable change,
/// the cover desk drawing and steering, a chosen image treated, covers as undoable changes, and a new take's cover
/// waiting for its pressing to come to rest.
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
        try await intelligence.setCover(Self.image(), for: take.id, actionName: "Use Cover", undoManager: undo)
        undo.endUndoGrouping()
        let first = try XCTUnwrap(studio.history.first?.coverURL)
        undo.beginUndoGrouping()
        try intelligence.setCover(data: nil, for: take.id, actionName: "Remove Cover", undoManager: undo)
        undo.endUndoGrouping()
        XCTAssertNil(studio.history.first?.coverURL)
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.path), "Removing deletes the cover's file.")

        undo.undo()
        let restored = try XCTUnwrap(studio.history.first?.coverURL, "Undo brings a removed cover back from memory.")
        XCTAssertNotEqual(restored, first, "A restored cover is a new file, so jackets develop it rather than reuse a cache.")
        undo.undo()
        XCTAssertNil(studio.history.first?.coverURL)
    }

    func testTheDeskDrawsCandidatesAndSteeringDrawsThemAgain() async throws {
        let studio = MobileStudio(defaults: defaults)
        let take = try finishedTake(in: studio)
        defer { try? FileManager.default.removeItem(at: take.folder) }
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers()))
        await intelligence.prepare()
        XCTAssertTrue(intelligence.offersCovers)

        intelligence.openDesk(for: take)
        XCTAssertEqual(intelligence.deskTake, take.id)
        try await waitUntil(timeout: 20) { intelligence.artist.state == .finished }
        XCTAssertEqual(intelligence.artist.candidates.count, CoverArtist.candidateCount)
        XCTAssertTrue(intelligence.artist.candidates.allSatisfy { $0.source == .generated }, "Every cover is drawn by Apple Intelligence.")

        var guidance = intelligence.artist.steering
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
        let applied = await intelligence.applyPressedCover(run.id)
        XCTAssertTrue(applied)
        XCTAssertNotNil(studio.history.first?.coverURL)
        let again = await intelligence.applyPressedCover(run.id)
        XCTAssertFalse(again, "A cover goes on once.")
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

    func testWhereImagePlaygroundNeedsTheMusicianNewTakesGetNothing() async throws {
        let studio = MobileStudio(defaults: defaults)
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers(capability: .playground)),
                                              pressArtist: CoverArtist(engine: Self.covers(capability: .playground)))
        intelligence.coverEachTake = true
        await intelligence.prepare()
        XCTAssertTrue(intelligence.offersCovers, "Image Playground draws in the take page's desk.")
        XCTAssertFalse(intelligence.coversAreAutomatic, "but can't draw with nobody there, and nothing stands in for it.")
        intelligence.renderStarted(Self.run())
        XCTAssertNil(intelligence.pressTake)
    }

    // MARK: Audit follow-ups

    func testALateAutomaticCoverNeverReplacesTheMusiciansCover() async throws {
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
        intelligence.pressingOnScreen = run.id
        intelligence.renderStarted(run)
        try await waitUntil { !intelligence.pressArtist.candidates.isEmpty }
        studio.finish(.complete)
        intelligence.renderEnded(try XCTUnwrap(studio.history.first))
        XCTAssertTrue(intelligence.hasPressedCover(run.id))

        // The musician sets a cover before the pressing comes to rest.
        let undo = Self.undoManager()
        undo.beginUndoGrouping()
        try await intelligence.setCover(Self.image(side: 32), for: run.id, actionName: "Choose Cover", undoManager: undo)
        undo.endUndoGrouping()
        let theirs = try XCTUnwrap(studio.history.first?.coverURL)
        let applied = await intelligence.applyPressedCover(run.id)
        XCTAssertFalse(applied, "The automatic cover was dropped when the musician chose one.")
        XCTAssertEqual(studio.history.first?.coverURL, theirs)
        XCTAssertTrue(FileManager.default.fileExists(atPath: theirs.path))
        XCTAssertNil(intelligence.pressTake)

        // Even a cover that slipped through finds the take covered and leaves it be.
        try await intelligence.use(Self.image(side: 8), for: run.id)
        XCTAssertEqual(studio.history.first?.coverURL, theirs)
    }

    func testGenerateWaitsForInkAndRendersTheFinishedSheet() async throws {
        let studio = MobileStudio(defaults: defaults)
        studio.draft.prompt = "Rain on the window"
        let slow = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.slowLyrics))
        await slow.prepare()
        slow.writeLyrics(for: slow.lyricBrief(for: studio.draft), undoManager: Self.undoManager())
        try await waitUntil { slow.writer.state == .writing }
        XCTAssertTrue(MobileComposeAction(studio: studio).waitsForLyrics)
        XCTAssertFalse(MobileComposeAction(studio: studio).isEnabled, "Generate waits while lyrics are written.")
        slow.stopLyrics()
        XCTAssertFalse(MobileComposeAction(studio: studio).waitsForLyrics)

        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics))
        await intelligence.prepare()
        intelligence.writeLyrics(for: intelligence.lyricBrief(for: studio.draft), undoManager: Self.undoManager())
        try await waitUntil { intelligence.writer.state == .finished }
        XCTAssertEqual(intelligence.inkPhase, .finished, "The ink is still drying")
        studio.prepareToGenerate?()
        XCTAssertEqual(studio.draft.lyrics, "[verse]\nStreetlights hum a borrowed tune\nNeon pooling on the avenue",
                       "Generate hands the dried sheet to the draft before reading it")
        XCTAssertNil(intelligence.inkPhase)
    }

    func testAdoptingADraftMidWriteDropsTheSheetAndItsUndo() async throws {
        let studio = MobileStudio(defaults: defaults)
        studio.draft.prompt = "Rain on the window"
        studio.draft.lyrics = "mine"
        studio.savePreset(named: "Other")
        let preset = try XCTUnwrap(studio.presets.last)
        studio.draft.lyrics = "before"
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics))
        await intelligence.prepare()
        let undo = Self.undoManager()
        // A finished write handed off, so there's a lyric step in the history, then a second write still drying.
        intelligence.writeLyrics(for: intelligence.lyricBrief(for: studio.draft), undoManager: undo)
        try await waitUntil { intelligence.writer.state == .finished }
        undo.beginUndoGrouping()
        intelligence.handOffLyrics(undoManager: undo)
        undo.endUndoGrouping()
        XCTAssertTrue(undo.canUndo)
        intelligence.writeLyrics(for: intelligence.lyricBrief(for: studio.draft), undoManager: undo)

        studio.loadPreset(preset)
        XCTAssertEqual(intelligence.writer.state, .idle)
        XCTAssertNil(intelligence.inkPhase)
        XCTAssertEqual(studio.draft.lyrics, "mine")
        intelligence.handOffLyrics(undoManager: undo)
        XCTAssertEqual(studio.draft.lyrics, "mine", "Nothing from the old draft lands in the new one")
        XCTAssertFalse(undo.canUndo, "The old draft's lyric steps are gone")
    }

    func testTheUndoChipRestoresOnlyTheLyrics() async throws {
        let studio = MobileStudio(defaults: defaults)
        studio.draft.prompt = "Rain on the window"
        studio.draft.lyrics = "before"
        let take = try finishedTake(in: studio)
        defer { try? FileManager.default.removeItem(at: take.folder) }
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers()))
        await intelligence.prepare()
        let undo = Self.undoManager()
        intelligence.writeLyrics(for: intelligence.lyricBrief(for: studio.draft), undoManager: undo)
        try await waitUntil { intelligence.writer.state == .finished }
        undo.beginUndoGrouping()
        intelligence.handOffLyrics(undoManager: undo)
        undo.endUndoGrouping()
        // A cover set in Library lands on top of the scene's undo history.
        undo.beginUndoGrouping()
        try await intelligence.setCover(Self.image(), for: take.id, actionName: "Use Cover", undoManager: undo)
        undo.endUndoGrouping()
        XCTAssertEqual(undo.undoActionName, "Use Cover")
        XCTAssertTrue(intelligence.canUndoLyrics)

        undo.beginUndoGrouping()
        intelligence.undoLyrics(undoManager: undo)
        undo.endUndoGrouping()
        XCTAssertEqual(studio.draft.lyrics, "before")
        XCTAssertNotNil(studio.history.first?.coverURL, "The cover is untouched")
        XCTAssertFalse(intelligence.canUndoLyrics)
    }

    func testRedoKeepsEditsMadeByHandAfterTheWrite() async throws {
        let studio = MobileStudio(defaults: defaults)
        studio.draft.prompt = "Rain on the window"
        studio.draft.lyrics = "before"
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics))
        await intelligence.prepare()
        let undo = Self.undoManager()
        intelligence.writeLyrics(for: intelligence.lyricBrief(for: studio.draft), undoManager: undo)
        try await waitUntil { intelligence.writer.state == .finished }
        undo.beginUndoGrouping()
        intelligence.handOffLyrics(undoManager: undo)
        undo.endUndoGrouping()
        studio.draft.lyrics += "\nA line of my own"
        let edited = studio.draft.lyrics
        undo.undo()
        XCTAssertEqual(studio.draft.lyrics, "before")
        undo.redo()
        XCTAssertEqual(studio.draft.lyrics, edited, "Redo puts back what was there when undone, hand edits included")
    }

    func testSavingACoverNameKeepsUnknownKeysAndTheFullSeed() throws {
        let run = Self.run()
        try FileManager.default.createDirectory(at: run.folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: run.folder) }
        try run.save()
        var fields = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: run.json)) as? [String: Any])
        fields["seed"] = Int64.max - 1
        fields["fromANewerBuild"] = ["kept": true]
        try JSONSerialization.data(withJSONObject: fields).write(to: run.json)

        var take = try JSONDecoder().decode(RenderMeasurement.self, from: Data(contentsOf: run.json))
        take.coverFileName = "cover-1234abcd.heic"
        try take.saveCoverFileName()
        let saved = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: run.json)) as? [String: Any])
        XCTAssertEqual((saved["seed"] as? NSNumber)?.int64Value, Int64.max - 1)
        XCTAssertNotNil(saved["fromANewerBuild"])
        XCTAssertEqual(saved["coverFileName"] as? String, "cover-1234abcd.heic")
        XCTAssertEqual(try JSONDecoder().decode(RenderMeasurement.self, from: Data(contentsOf: run.json)).seed, Int(Int64.max - 1))
    }

    func testASecondRenderBeforeTheFirstCoverIsReadyLeavesTheFirstTakeAlone() async throws {
        let studio = MobileStudio(defaults: defaults)
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers()),
                                              pressArtist: CoverArtist(engine: Self.covers()))
        intelligence.coverEachTake = true
        await intelligence.prepare()
        let first = Self.run(), second = Self.run()
        for run in [first, second] { try FileManager.default.createDirectory(at: run.folder, withIntermediateDirectories: true) }
        defer { for run in [first, second] { try? FileManager.default.removeItem(at: run.folder) } }
        intelligence.renderStarted(first)
        intelligence.renderStarted(second)
        XCTAssertEqual(intelligence.pressTake, second.id)
        XCTAssertFalse(intelligence.hasPressedCover(first.id))
        try await waitUntil { !intelligence.pressArtist.candidates.isEmpty }
        XCTAssertFalse(intelligence.hasPressedCover(first.id), "The first take never gets the second's cover")
    }

    func testDeletingATakeClosesItsDeskAndDropsItsPressing() async throws {
        let studio = MobileStudio(defaults: defaults)
        let take = try finishedTake(in: studio)
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers()),
                                              pressArtist: CoverArtist(engine: Self.covers()))
        intelligence.coverEachTake = true
        await intelligence.prepare()
        intelligence.openDesk(for: take)
        intelligence.renderStarted(take)
        intelligence.takeWillBeDeleted(take.id)
        XCTAssertNil(intelligence.deskTake)
        XCTAssertNil(intelligence.pressTake)
        XCTAssertFalse(intelligence.pressArtist.isWorking)

        try FileManager.default.removeItem(at: take.folder)
        XCTAssertThrowsError(try studio.setCover(data: try XCTUnwrap(TakeCoverFile.encoded(Self.image())), forTake: take.id))
        XCTAssertFalse(FileManager.default.fileExists(atPath: take.folder.path), "A deleted take's folder is never recreated")
    }

    func testTheDeskSurvivesARebuiltPageButNotAPageThatWent() async throws {
        let studio = MobileStudio(defaults: defaults)
        let take = try finishedTake(in: studio)
        defer { try? FileManager.default.removeItem(at: take.folder) }
        let intelligence = MobileIntelligence(studio: studio, defaults: defaults, writer: LyricWriter(engine: Self.lyrics),
                                              artist: CoverArtist(engine: Self.covers()))
        await intelligence.prepare()
        intelligence.takePageAppeared(take.id)
        intelligence.openDesk(for: take)
        // A fold rebuilds the page: the old one goes and a new one comes at once.
        intelligence.takePageDisappeared(take.id)
        intelligence.takePageAppeared(take.id)
        try await Task.sleep(for: .milliseconds(900))
        XCTAssertEqual(intelligence.deskTake, take.id)

        intelligence.takePageDisappeared(take.id)
        try await waitUntil { intelligence.deskTake == nil }
        try await waitUntil { intelligence.artist.state == .idle && intelligence.artist.candidates.isEmpty }

        // A request to open the desk from Library is dropped when its page goes before it opens.
        intelligence.requestDesk(for: take.id)
        intelligence.takePageAppeared(take.id)
        intelligence.takePageDisappeared(take.id)
        try await waitUntil { intelligence.deskRequest == nil }
    }

    // MARK: Doubles

    /// Writes one line, then keeps writing until stopped.
    private static let slowLyrics = LyricEngine(
        availability: { .available },
        stream: { _, _ in
            AsyncThrowingStream { continuation in
                let task = Task {
                    continuation.yield(LyricSheet(sections: [LyricSheet.Section(kind: .verse, lines: ["One slow line"])]))
                    try? await Task.sleep(for: .seconds(30))
                    continuation.finish()
                }
                continuation.onTermination = { _ in task.cancel() }
            }
        })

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

    /// Canned art direction, and a plain image for each cover asked for, as `ImageCreator` would draw.
    private static func covers(capability: CoverArtist.Capability = .automatic) -> CoverEngine {
        let direction = CoverSpec(motif: .moon, composition: .field, palette: .haze, texture: .clean, mood: .dreamy,
                                  subject: "a pale moon", caption: "a pale moon on still water")
        let picture = CoverEngine.Image(image: image(side: 32))
        return CoverEngine(prepare: { capability },
                           direct: { _, _ in direction },
                           generate: { _, _, limit in
                               AsyncThrowingStream { continuation in
                                   for _ in 0..<limit { continuation.yield(picture) }
                                   continuation.finish()
                               }
                           })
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
