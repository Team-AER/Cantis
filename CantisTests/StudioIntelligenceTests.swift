import CoreGraphics
#if canImport(FoundationModels)
import FoundationModels
#endif
import SwiftData
import XCTest
@testable import Cantis

/// The press, the art direction's shape and the Mac studio's lyric and cover flows, on test engines.
final class CoverPressTests: XCTestCase {
    private func bytes(_ image: CGImage?) -> Data? {
        guard let image, let data = image.dataProvider?.data else { return nil }
        return data as Data
    }

    func testTheSameSpecAndSeedAlwaysPressTheSameSleeve() {
        let spec = CoverSpec(motif: .sun, composition: .horizon, palette: .neonDusk, texture: .grain, mood: .nocturnal)
        let first = CoverPress.render(spec, seed: 7, variant: 1, side: 96)
        XCTAssertEqual(first?.width, 96)
        XCTAssertEqual(bytes(first), bytes(CoverPress.render(spec, seed: 7, variant: 1, side: 96)), "Deterministic")
        XCTAssertNotEqual(bytes(first), bytes(CoverPress.render(spec, seed: 8, variant: 1, side: 96)), "A seed varies it")
        XCTAssertNotEqual(bytes(first), bytes(CoverPress.render(spec, seed: 7, variant: 2, side: 96)), "So does a variant")
    }

    @MainActor func testTheFourCandidatesAreDifferentLayoutsNotJitter() throws {
        XCTAssertEqual(CoverPress.variants, CoverArtist.candidateCount, "One layout per candidate")
        for motif in CoverSpec.Motif.allCases {
            let spec = CoverSpec(motif: motif, composition: .horizon, palette: .cobaltNight, texture: .clean, mood: .hushed)
            let pressed = try (0..<CoverPress.variants).map { try XCTUnwrap(bytes(CoverPress.render(spec, seed: 11, variant: $0, side: 48))) }
            for a in pressed.indices {
                for b in pressed.indices where b > a {
                    let difference = zip(pressed[a], pressed[b]).reduce(0) { $0 + abs(Int($1.0) - Int($1.1)) }
                    let mean = Double(difference) / Double(pressed[a].count) / 255
                    XCTAssertGreaterThan(mean, 0.03, "\(motif): layouts \(a) and \(b) look alike")
                }
            }
        }
    }

    func testSleevesPrintInFlatSpotInks() throws {
        // A clean sleeve is flat ink on paper: nearly every pixel is one of a handful of colours, never a photographic
        // spread of tones.
        let spec = CoverSpec(motif: .city, composition: .grid, palette: .cobaltNight, texture: .clean, mood: .bright)
        let data = try XCTUnwrap(bytes(CoverPress.render(spec, seed: 5, variant: 0, side: 128)))
        var counts: [UInt32: Int] = [:]
        stride(from: 0, to: data.count - 3, by: 4).forEach { i in
            // Quantise away the paper grain.
            let key = UInt32(data[i] / 24) << 16 | UInt32(data[i + 1] / 24) << 8 | UInt32(data[i + 2] / 24)
            counts[key, default: 0] += 1
        }
        let top = counts.values.sorted(by: >).prefix(8).reduce(0, +)
        XCTAssertGreaterThan(Double(top) / Double(data.count / 4), 0.85)
    }

    func testEveryCompositionMotifTextureAndPalettePresses() {
        for (c, composition) in CoverSpec.Composition.allCases.enumerated() {
            for (m, motif) in CoverSpec.Motif.allCases.enumerated() {
                let spec = CoverSpec(motif: motif, composition: composition, palette: CoverPalette.allCases[(c + m) % 8],
                                     texture: CoverSpec.Texture.allCases[(c * 3 + m) % 4], mood: CoverSpec.Mood.allCases[(m + 2 * c) % 6])
                XCTAssertNotNil(CoverPress.render(spec, seed: 3, variant: 0, side: 48), "\(composition) \(motif)")
            }
        }
        for palette in CoverPalette.allCases {
            for texture in CoverSpec.Texture.allCases {
                let spec = CoverSpec(motif: .sun, composition: .horizon, palette: palette, texture: texture, mood: .golden)
                XCTAssertNotNil(CoverPress.render(spec, seed: 1, variant: 2, side: 48))
            }
        }
    }

    func testTreatmentSquaresAndPressesAnyImage() throws {
        let context = try XCTUnwrap(CGContext(data: nil, width: 300, height: 120, bitsPerComponent: 8, bytesPerRow: 0,
                                              space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                              bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(srgbRed: 1, green: 0.4, blue: 0.1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 300, height: 120))
        let treated = CoverPress.treat(try XCTUnwrap(context.makeImage()), with: CoverSpec.treatment(in: .paperInk))
        XCTAssertEqual(treated?.width, CoverPress.side)
        XCTAssertEqual(treated?.height, CoverPress.side)
    }

    func testGuidanceWinsOverTheDirection() {
        let spec = CoverSpec(motif: .city, composition: .horizon, palette: .neonDusk, texture: .grain, mood: .nocturnal)
        let steered = spec.applying(CoverSteering(mood: .golden, palette: .moss, motif: .bloom))
        XCTAssertEqual(steered.mood, .golden)
        XCTAssertEqual(steered.palette, .moss)
        XCTAssertEqual(steered.motif, .bloom)
        XCTAssertEqual(steered.composition, .radial, "A motif chosen by hand brings a composition that suits it")
        XCTAssertEqual(spec.applying(CoverSteering(motif: .bloom, composition: .grid)).composition, .grid)
        XCTAssertEqual(spec.applying(.none), spec)
        XCTAssertEqual(steered.caption, CoverSpec.Motif.bloom.caption, "A new motif brings a caption that describes it")
        let captioned = CoverSpec(motif: .city, composition: .horizon, palette: .neonDusk, texture: .grain,
                                  mood: .nocturnal, caption: "neon over wet streets")
        XCTAssertEqual(captioned.applying(CoverSteering(palette: .rust, motif: .city)).caption, "neon over wet streets",
                       "The same motif keeps Apple Intelligence's caption")
        XCTAssertEqual(spec.steering.palette, .neonDusk, "The chips start from the direction")
    }

    func testDirectionPromptCarriesTheBriefChipsAndNudge() {
        let brief = CoverBrief(description: "night bus", tags: ["lofi"], lyrics: "[verse]\nRain on glass", title: "Bus")
        let prompt = CoverSpecPrompt.make(brief, steering: CoverSteering(palette: .tide, nudge: "  more like a postcard  "))
        XCTAssertTrue(prompt.contains("Song description: night bus"))
        XCTAssertTrue(prompt.contains("Title: Bus"), "The title is an input")
        XCTAssertTrue(prompt.contains("Style: lofi"))
        XCTAssertTrue(prompt.contains("Rain on glass"))
        XCTAssertTrue(prompt.contains("palette tide"))
        XCTAssertTrue(prompt.contains("more like: more like a postcard"))
        XCTAssertFalse(prompt.contains("[verse]"))
        XCTAssertTrue(CoverSpecPrompt.instructions.contains("never ask for text"))
        XCTAssertFalse(CoverSpecPrompt.instructions.contains("night bus"), "Instructions stay apart from the musician's words")
    }
}

@MainActor
final class StudioIntelligenceTests: XCTestCase {
    private var container: ModelContainer?
    private var folder: URL!

    override func setUp() async throws {
        folder = FileManager.default.temporaryDirectory.appending(path: "CantisStudioIntelligence-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: folder)
        container = nil
    }

    private func take() throws -> (GeneratedTrack, ModelContext) {
        let container = try ModelContainer(for: GeneratedTrack.self, Preset.self, Tag.self,
                                           configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        self.container = container
        let audio = folder.appending(path: "generated-take.wav")
        try Data("RIFF".utf8).write(to: audio)
        let track = GeneratedTrack(title: "Still water", prompt: "glassy pads", lyrics: "", tags: ["ambient"], duration: 30,
                                   variance: 0.5, seed: nil, generationID: UUID().uuidString, audioFilePath: audio.path)
        try HistoryService(context: container.mainContext).insert(track)
        return (track, container.mainContext)
    }

    private func lyricEngine(_ sheet: LyricSheet, availability: IntelligenceAvailability = .available) -> LyricEngine {
        LyricEngine(availability: { availability }, stream: { _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(sheet)
                continuation.finish()
            }
        })
    }

    nonisolated private static let direction = CoverSpec(motif: .moon, composition: .field, palette: .haze, texture: .clean, mood: .dreamy,
                                             subject: "a pale moon", caption: "a pale moon on still water")

    /// Draws a plain image for each cover asked for, as `ImageCreator` would.
    nonisolated private static func drawing(limit: Int) -> AsyncThrowingStream<CoverEngine.Image, Error> {
        let context = CGContext(data: nil, width: 32, height: 32, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(CGColor(srgbRed: 0.1, green: 0.4, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 32, height: 32))
        let picture = CoverEngine.Image(image: context.makeImage()!)
        return AsyncThrowingStream { continuation in
            for _ in 0..<limit { continuation.yield(picture) }
            continuation.finish()
        }
    }

    private let coverEngine = CoverEngine(prepare: { .automatic },
                                          direct: { _, _ in StudioIntelligenceTests.direction },
                                          generate: { _, _, limit in StudioIntelligenceTests.drawing(limit: limit) })

    private func until(_ condition: () -> Bool) async {
        for _ in 0..<500 where !condition() { try? await Task.sleep(for: .milliseconds(10)) }
    }

    func testWrittenLyricsLandInTheDraftAndUndoPutsBackWhatWasThere() async {
        let sheet = LyricSheet(sections: [.init(kind: .verse, lines: ["Rain draws maps along the glass"]),
                                          .init(kind: .chorus, lines: ["Stay a while in the amber light"])])
        let studio = StudioIntelligence(lyricEngine: lyricEngine(sheet), coverEngine: coverEngine)
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.prompt = "a rainy Sunday"
        draft.lyrics = "[verse]\nmy own words"
        let undo = UndoManager()
        undo.groupsByEvent = false

        undo.beginUndoGrouping()
        studio.lyricDesk.write(for: draft, undoManager: undo)
        await until { !studio.lyricDesk.isWriting }
        undo.endUndoGrouping()
        XCTAssertEqual(draft.lyrics, sheet.rendered, "The bracketed text the music model reads")
        XCTAssertTrue(studio.lyricDesk.canUndo(in: draft))
        XCTAssertEqual(undo.undoActionName, "Rewrite Lyrics")

        undo.undo()
        XCTAssertEqual(draft.lyrics, "[verse]\nmy own words", "Edit ▸ Undo puts back what was there")
        XCTAssertFalse(studio.lyricDesk.canUndo(in: draft))
        undo.redo()
        XCTAssertEqual(draft.lyrics, sheet.rendered, "and Redo brings the new lyrics back")
        XCTAssertTrue(studio.lyricDesk.canUndo(in: draft))

        draft.lyrics += "\nan edit of my own"
        XCTAssertFalse(studio.lyricDesk.canUndo(in: draft), "The bar's Undo steps aside once the musician edits")
    }

    func testInstrumentalAndUnavailableLeaveTheLyricsAlone() async {
        let studio = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet(sections: [.init(kind: .hook, lines: ["la"])])),
                                        coverEngine: coverEngine)
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.tags = ["ambient", "instrumental"]
        draft.lyrics = "kept"
        studio.lyricDesk.write(for: draft)
        await until { !studio.lyricDesk.isWriting }
        XCTAssertEqual(draft.lyrics, "kept")
        XCTAssertEqual(studio.lyricDesk.issue?.kind, .instrumental)
        XCTAssertNil(studio.lyricDesk.inkPhase)
    }

    func testToolStateFollowsAvailabilityAndTheBrief() {
        let brief = LyricBrief(description: "a love song")
        XCTAssertEqual(LyricToolState.make(availability: .available, brief: brief), .ready)
        XCTAssertEqual(LyricToolState.make(availability: .unavailable(IntelligenceIssue(.deviceNotEligible)), brief: brief), .hidden)
        XCTAssertEqual(LyricToolState.make(availability: .unavailable(IntelligenceIssue(.appleIntelligenceOff)), brief: brief),
                       .unavailable(IntelligenceIssue(.appleIntelligenceOff)))
        XCTAssertEqual(LyricToolState.make(availability: .available, brief: LyricBrief(description: "no vocals please")),
                       .instrumental(IntelligenceIssue(.instrumental)))
    }

    func testLyricBarWords() {
        XCTAssertEqual(LyricDeskCopy.shape(for: 15), "Shaped for 15 seconds: a hook.")
        XCTAssertTrue(LyricDeskCopy.shape(for: 30).hasPrefix("Shaped for 30 seconds: verse"))
        XCTAssertTrue(LyricDeskCopy.shape(for: 120).contains("bridge"))
        XCTAssertEqual(LyricDeskCopy.length(60), "1 minute")
        XCTAssertEqual(LyricDeskCopy.length(120), "2 minutes")
        XCTAssertEqual(LyricDeskCopy.length(90), "90 seconds")
        XCTAssertEqual(LyricDeskCopy.progress(LyricSheet()), "Finding the words…")
        XCTAssertEqual(LyricDeskCopy.progress(LyricSheet(sections: [.init(kind: .chorus, lines: [])])), "Writing the chorus…")
    }

    func testOnlyCoverActionsThatCanWorkAreOffered() {
        XCTAssertEqual(TakeCoverAction.offered(for: .automatic, hasCover: true), [.replace, .chooseImage, .choosePhoto, .remove])
        XCTAssertEqual(TakeCoverAction.offered(for: .playground, hasCover: false), [.make, .chooseImage, .choosePhoto])
        XCTAssertEqual(TakeCoverAction.offered(for: .unavailable(IntelligenceIssue(.appleIntelligenceOff)), hasCover: true),
                       [.chooseImage, .choosePhoto, .remove], "Your own image works without Apple Intelligence")
        XCTAssertEqual(TakeCoverAction.offered(for: .unknown, hasCover: false), [.chooseImage, .choosePhoto])
    }

    func testANewTakesCoverWaitsForItsTakeThePressingAndItsImage() {
        XCTAssertTrue(AutoCoverRun.shouldStart(enabled: true, capability: .automatic), "Drawn unattended where Image Playground can")
        XCTAssertFalse(AutoCoverRun.shouldStart(enabled: false, capability: .automatic))
        XCTAssertFalse(AutoCoverRun.shouldStart(enabled: true, capability: .unavailable(IntelligenceIssue(.appleIntelligenceOff))))
        XCTAssertFalse(AutoCoverRun.shouldStart(enabled: true, capability: .playground),
                       "Image Playground's view controller needs the musician, and nothing stands in for it")
        var run = AutoCoverRun()
        run.imageReady = true
        XCTAssertFalse(run.shouldApply)
        run.take = UUID()
        XCTAssertFalse(run.shouldApply, "Not before the pressing has finished")
        run.pressed = true
        XCTAssertTrue(run.shouldApply)
    }

    func testACoverSessionPutsTheChosenSleeveOnTheTakeAndUndoTakesItOff() async throws {
        let (track, context) = try take()
        let studio = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet()), coverEngine: coverEngine)
        await studio.refresh()
        XCTAssertEqual(studio.coverCapability, .automatic)
        let undo = UndoManager()
        undo.groupsByEvent = false

        studio.makeCover(for: track, in: context, undoManager: undo)
        await until { !studio.artist.isWorking }
        XCTAssertEqual(studio.artist.candidates.count, CoverArtist.candidateCount)
        undo.beginUndoGrouping()
        studio.use(studio.artist.candidates[2])
        undo.endUndoGrouping()
        XCTAssertEqual(studio.session?.phase, .developing)
        let cover = try XCTUnwrap(track.coverURL)
        XCTAssertEqual(undo.undoActionName, "Add Cover")

        undo.undo()
        XCTAssertNil(track.coverURL, "Undo takes the cover off again")
        XCTAssertFalse(FileManager.default.fileExists(atPath: cover.path))
        undo.redo()
        XCTAssertNotNil(track.coverURL, "Redo puts it back")

        undo.beginUndoGrouping()
        studio.removeCover(from: track, in: context, undoManager: undo)
        undo.endUndoGrouping()
        XCTAssertNil(track.coverURL)
        undo.undo()
        XCTAssertNotNil(track.coverURL, "Removing can be undone too")
    }

    private func addTake(_ name: String, to context: ModelContext) throws -> GeneratedTrack {
        let audio = folder.appending(path: "generated-\(name).wav")
        try Data("RIFF".utf8).write(to: audio)
        let track = GeneratedTrack(title: name, prompt: "glassy pads", lyrics: "", tags: ["ambient"], duration: 30,
                                   variance: 0.5, seed: nil, generationID: UUID().uuidString, audioFilePath: audio.path)
        try HistoryService(context: context).insert(track)
        return track
    }

    private var coverFiles: [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []).filter(TakeCoverFile.isCover(named:))
    }

    private let renderBrief = CoverBrief(description: "glassy pads drifting", tags: ["ambient"])

    func testANewTakesCoverLandsOnItOnceThePressingSettles() async throws {
        let (track, context) = try take()
        let studio = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet()), coverEngine: coverEngine)
        await studio.refresh()
        studio.followRender(state: .preparing, take: nil, brief: renderBrief, enabled: true, in: context)
        studio.followRender(state: .generating, take: nil, brief: renderBrief, enabled: true, in: context)
        XCTAssertNotNil(studio.autoCover, "A cover starts with the render")
        studio.followRender(state: .completed, take: track, brief: renderBrief, enabled: true, in: context)
        XCTAssertNil(track.coverURL, "Not before the pressing settles")
        await until { track.coverURL != nil }
        XCTAssertNotNil(track.coverURL)
        XCTAssertNil(studio.autoCover)
        XCTAssertGreaterThan(studio.developRemaining(for: track), .zero, "The take waits for the develop")

        // Off, nothing starts.
        let quiet = try addTake("quiet", to: context)
        studio.followRender(state: .preparing, take: nil, brief: renderBrief, enabled: false, in: context)
        XCTAssertNil(studio.autoCover)
        studio.followRender(state: .completed, take: quiet, brief: renderBrief, enabled: false, in: context)
        try await Task.sleep(for: .milliseconds(1_200))
        XCTAssertNil(quiet.coverURL)
    }

    func testWhereImagePlaygroundNeedsTheMusicianANewTakeGetsNoCover() async throws {
        let (track, context) = try take()
        let playground = CoverEngine(prepare: { .playground }, direct: { _, _ in StudioIntelligenceTests.direction },
                                     generate: { _, _, limit in StudioIntelligenceTests.drawing(limit: limit) })
        let studio = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet()), coverEngine: playground)
        await studio.refresh()
        studio.followRender(state: .preparing, take: nil, brief: renderBrief, enabled: true, in: context)
        XCTAssertNil(studio.autoCover, "No unattended Apple generation here, so nothing is made")
        studio.followRender(state: .completed, take: track, brief: renderBrief, enabled: true, in: context)
        try await Task.sleep(for: .milliseconds(1_200))
        XCTAssertNil(track.coverURL, "and no stand-in sleeve goes on the take")
        XCTAssertTrue(coverFiles.isEmpty)
    }

    func testASecondRenderBeforeTheImageIsReadyNeverPutsItOnTheWrongTake() async throws {
        let (first, context) = try take()
        let second = try addTake("second", to: context)
        let slow = CoverEngine(prepare: { .automatic },
                               direct: { _, _ in
                                   try await Task.sleep(for: .milliseconds(600))
                                   return StudioIntelligenceTests.direction
                               },
                               generate: { _, _, limit in StudioIntelligenceTests.drawing(limit: limit) })
        let studio = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet()), coverEngine: slow)
        await studio.refresh()
        studio.followRender(state: .preparing, take: nil, brief: renderBrief, enabled: true, in: context)
        studio.followRender(state: .completed, take: first, brief: renderBrief, enabled: true, in: context)
        // The next render starts at once, before the first take's image is drawn.
        studio.followRender(state: .preparing, take: nil, brief: renderBrief, enabled: true, in: context)
        studio.followRender(state: .generating, take: nil, brief: renderBrief, enabled: true, in: context)
        studio.followRender(state: .completed, take: second, brief: renderBrief, enabled: true, in: context)
        await until { second.coverURL != nil }
        XCTAssertNotNil(second.coverURL, "The second take gets its own cover")
        try await Task.sleep(for: .milliseconds(1_200))
        XCTAssertNil(first.coverURL, "The first take's run was let go; it never gets the second's cover")
        XCTAssertEqual(coverFiles.count, 1)
    }

    func testAnotherDraftsStatesLeaveARendersCoverAlone() async throws {
        let (track, context) = try take()
        let studio = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet()), coverEngine: coverEngine)
        await studio.refresh()
        // Two live drafts, so their identities differ.
        let drafts = (NSObject(), NSObject())
        let compose = ObjectIdentifier(drafts.0), record = ObjectIdentifier(drafts.1)
        studio.followRender(state: .preparing, take: nil, brief: renderBrief, enabled: true, renderer: compose, in: context)
        XCTAssertNotNil(studio.autoCover)
        // Record's draft dismisses an old failure, then finishes with a take of its own: Compose's cover stays put.
        studio.followRender(state: .failed("old"), take: nil, brief: renderBrief, enabled: true, renderer: record, in: context)
        studio.followRender(state: .idle, take: nil, brief: renderBrief, enabled: true, renderer: record, in: context)
        XCTAssertNotNil(studio.autoCover, "Another draft going idle doesn't stop this render's cover")
        let other = try addTake("record", to: context)
        studio.followRender(state: .completed, take: other, brief: renderBrief, enabled: true, renderer: record, in: context)
        XCTAssertNil(studio.autoCover?.take, "Another draft's take never takes this render's cover")
        studio.followRender(state: .completed, take: track, brief: renderBrief, enabled: true, renderer: compose, in: context)
        await until { track.coverURL != nil }
        XCTAssertNotNil(track.coverURL)
        XCTAssertNil(other.coverURL)
        withExtendedLifetime(drafts) {}
    }

    func testATakeDeletedWhileThePressingSettlesGetsNoCover() async throws {
        let (track, context) = try take()
        let studio = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet()), coverEngine: coverEngine)
        await studio.refresh()
        studio.followRender(state: .preparing, take: nil, brief: renderBrief, enabled: true, in: context)
        studio.followRender(state: .completed, take: track, brief: renderBrief, enabled: true, in: context)
        try HistoryService(context: context).delete(track)
        try await Task.sleep(for: .milliseconds(1_600))
        XCTAssertNil(studio.autoCover)
        XCTAssertTrue(coverFiles.isEmpty, "Nothing is written for a take that's gone")
    }

    func testCoverUndoKeepsTheBytesAndDoesNothingOnceTheTakeIsGone() async throws {
        let (track, context) = try take()
        let studio = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet()), coverEngine: coverEngine)
        await studio.refresh()
        let undo = UndoManager()
        undo.groupsByEvent = false
        studio.makeCover(for: track, in: context, undoManager: undo)
        await until { !studio.artist.isWorking }
        undo.beginUndoGrouping()
        studio.use(studio.artist.candidates[0])
        studio.use(studio.artist.candidates[1])
        undo.endUndoGrouping()
        XCTAssertEqual(coverFiles.count, 1, "A second Use while the first develops is ignored")
        let original = try Data(contentsOf: XCTUnwrap(track.coverURL))

        for round in 1...3 {
            undo.undo()
            XCTAssertNil(track.coverURL, "round \(round): undo takes it off")
            undo.redo()
            let restored = try Data(contentsOf: XCTUnwrap(track.coverURL))
            XCTAssertEqual(restored, original, "round \(round): redo puts back the same bytes, never re-encoded")
        }

        try HistoryService(context: context).delete(track)
        undo.undo()
        XCTAssertFalse(undo.canRedo, "A step that couldn't happen registers no redo")
        XCTAssertTrue(coverFiles.isEmpty, "and writes nothing")
    }

    func testStatusIsCheckedAgainWhileAppleIntelligenceGetsReady() async {
        let ready = Flag(false)
        let engine = CoverEngine(prepare: { ready.value ? .playground : .unavailable(IntelligenceIssue(.modelNotReady)) },
                                 direct: { _, _ in StudioIntelligenceTests.direction },
                                 generate: { _, _, limit in StudioIntelligenceTests.drawing(limit: limit) })
        let studio = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet()), coverEngine: engine)
        await studio.refresh()
        XCTAssertTrue(studio.awaitsReadiness)
        let following = Task { await studio.followReadiness(every: .milliseconds(20)) }
        ready.value = true
        await following.value
        XCTAssertEqual(studio.coverCapability, .playground, "Caught up without the app being reactivated")
        XCTAssertFalse(studio.awaitsReadiness, "and stopped checking once it cleared up")

        let off = StudioIntelligence(lyricEngine: lyricEngine(LyricSheet()), coverEngine: CoverEngine(
            prepare: { .unavailable(IntelligenceIssue(.appleIntelligenceOff)) }, direct: { _, _ in StudioIntelligenceTests.direction },
            generate: { _, _, limit in StudioIntelligenceTests.drawing(limit: limit) }))
        await off.refresh()
        XCTAssertFalse(off.awaitsReadiness, "Off waits for the musician, not a timer")
    }

    func testCoverEachTakeIsRemembered() throws {
        // Named by absolute path, so the suite's file stays in the test's temporary folder.
        let defaults = try XCTUnwrap(UserDefaults(suiteName: folder.appending(path: "Preferences").path))
        XCTAssertFalse(SettingsViewModel(defaults: defaults).coverEachTake, "Off by default")
        SettingsViewModel(defaults: defaults).coverEachTake = true
        XCTAssertTrue(SettingsViewModel(defaults: defaults).coverEachTake)
    }
}

/// A lyric engine the test feeds by hand, one stream per request.
private final class HandFedLyrics: @unchecked Sendable {
    private let lock = NSLock()
    private var continuations: [AsyncThrowingStream<LyricSheet, Error>.Continuation] = []
    private var warmed = 0

    var requests: Int { lock.withLock { continuations.count } }
    var prewarms: Int { lock.withLock { warmed } }

    var engine: LyricEngine {
        LyricEngine(availability: { .available },
                    stream: { [self] _, _ in
                        let (stream, continuation) = AsyncThrowingStream<LyricSheet, Error>.makeStream()
                        lock.withLock { continuations.append(continuation) }
                        return stream
                    },
                    prewarm: { [self] in lock.withLock { warmed += 1 } })
    }

    func feed(_ sheet: LyricSheet, request index: Int, finish: Bool) {
        let continuation = lock.withLock { continuations[index] }
        continuation.yield(sheet)
        if finish { continuation.finish() }
    }
}

@MainActor
final class LyricDeskTests: XCTestCase {
    private let sheet = LyricSheet(sections: [.init(kind: .verse, lines: ["Rain draws maps along the glass", "The kettle sings"])])

    private func draft(_ lyrics: String = "") -> GenerationViewModel {
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.prompt = "a rainy Sunday"
        draft.lyrics = lyrics
        return draft
    }

    private func until(_ condition: () -> Bool) async {
        for _ in 0..<500 where !condition() { try? await Task.sleep(for: .milliseconds(10)) }
    }

    func testAFieldAlreadyOnScreenGetsTheHandOff() async {
        let fed = HandFedLyrics()
        let desk = LyricDesk(writer: LyricWriter(engine: fed.engine))
        let compose = draft()
        desk.fieldShown(true, for: compose)  // On screen before anything was written for it.
        desk.write(for: compose)
        XCTAssertEqual(desk.inkPhase, .writing)
        fed.feed(sheet, request: 0, finish: true)
        await until { !desk.isWriting }
        XCTAssertEqual(compose.lyrics, sheet.rendered)
        XCTAssertEqual(desk.inkPhase, .finished, "The ink rests, returns to the top and dissolves into the field")
        desk.handedOff()
        XCTAssertNil(desk.inkPhase)

        desk.fieldShown(false, for: compose)
        desk.write(for: compose)
        fed.feed(sheet, request: 1, finish: true)
        await until { !desk.isWriting }
        XCTAssertNil(desk.inkPhase, "With no field on screen the lyrics land without the hand-off")
    }

    func testAnotherDraftWaitsAndEachRequestLandsOnce() async {
        let fed = HandFedLyrics()
        let desk = LyricDesk(writer: LyricWriter(engine: fed.engine))
        let compose = draft("[verse]\nmine")
        let mix = draft("[verse]\nmix words")
        desk.fieldShown(true, for: mix)
        let undo = UndoManager()
        undo.groupsByEvent = false
        undo.beginUndoGrouping()
        desk.write(for: compose, undoManager: undo)
        XCTAssertFalse(desk.canStart(for: mix))
        XCTAssertTrue(desk.canStart(for: compose))
        desk.write(for: mix, undoManager: undo)
        desk.refine(.simpler, for: mix, undoManager: undo)
        XCTAssertEqual(fed.requests, 1, "The Mix sheet's pen waits; Compose keeps writing")
        XCTAssertTrue(desk.serves(compose))

        // Asking again for the same draft replaces the request: the first stream's chain stops.
        desk.write(for: compose, undoManager: undo)
        XCTAssertEqual(fed.requests, 2)
        fed.feed(sheet, request: 1, finish: true)
        await until { !desk.isWriting }
        fed.feed(LyricSheet(sections: [.init(kind: .verse, lines: ["a stale line", "and another"])]), request: 0, finish: true)
        try? await Task.sleep(for: .milliseconds(80))
        undo.endUndoGrouping()
        XCTAssertEqual(compose.lyrics, sheet.rendered, "Only the latest request lands")
        XCTAssertEqual(mix.lyrics, "[verse]\nmix words")
        XCTAssertTrue(desk.canUndo(in: compose), "Landed once, so the bar's Undo still offers the step")
        XCTAssertEqual(undo.undoActionName, "Rewrite Lyrics")
        undo.undo()
        XCTAssertEqual(compose.lyrics, "[verse]\nmine")
        XCTAssertTrue(desk.canStart(for: mix), "and the Mix sheet's pen is free again")
    }

    func testStopKeepsTheLinesWrittenSoFar() async {
        let fed = HandFedLyrics()
        let desk = LyricDesk(writer: LyricWriter(engine: fed.engine))
        let compose = draft()
        let undo = UndoManager()
        undo.groupsByEvent = false
        undo.beginUndoGrouping()
        desk.write(for: compose, undoManager: undo)
        fed.feed(LyricSheet(sections: [.init(kind: .verse, lines: ["One line done", "Two lines done", "Three li"])]),
                 request: 0, finish: false)
        await until { desk.writer.sheet.lineCount == 2 }
        desk.stop()
        await until { desk.inkPhase == nil }
        undo.endUndoGrouping()
        let kept = LyricSheet(sections: [.init(kind: .verse, lines: ["One line done", "Two lines done"])]).rendered
        XCTAssertEqual(compose.lyrics, kept, "The finished lines stay; the line still being written goes")
        undo.undo()
        XCTAssertEqual(compose.lyrics, "")
    }

    func testANewBriefStopsTheWritingForTheOldOne() async {
        let fed = HandFedLyrics()
        let desk = LyricDesk(writer: LyricWriter(engine: fed.engine))
        let compose = draft()
        desk.write(for: compose)
        desk.briefReplaced(in: compose)
        compose.lyrics = "[verse]\npreset template"
        fed.feed(sheet, request: 0, finish: true)
        try? await Task.sleep(for: .milliseconds(80))
        XCTAssertEqual(compose.lyrics, "[verse]\npreset template", "The preset's lyrics stand")
        XCTAssertFalse(desk.isWriting)
        XCTAssertNil(desk.inkPhase)
        XCTAssertFalse(desk.canUndo(in: compose))
    }

    func testRefiningLyricsTooLongToReadIsDeclinedNotCut() async {
        let fed = HandFedLyrics()
        let desk = LyricDesk(writer: LyricWriter(engine: fed.engine))
        let long = "[verse]\n" + String(repeating: "a line that goes on and on and on\n", count: 150)
        let compose = draft(long)
        desk.refine(.simpler, for: compose)
        await until { !desk.isWriting }
        XCTAssertEqual(desk.issue?.kind, .tooLong)
        XCTAssertEqual(compose.lyrics, long)
        XCTAssertEqual(fed.requests, 0, "Nothing is sent to the model")
    }

    func testPrewarmWaitsForTheMusiciansReachAndStaysOutOfTheRendersWay() {
        let fed = HandFedLyrics()
        let desk = LyricDesk(writer: LyricWriter(engine: fed.engine))
        let compose = draft()
        desk.prewarm(for: compose, lowMemory: true)
        XCTAssertEqual(fed.prewarms, 0, "Not in low-memory mode")
        compose.state = .generating
        desk.prewarm(for: compose, lowMemory: false)
        XCTAssertEqual(fed.prewarms, 0, "Not while the take renders")
        compose.state = .idle
        desk.prewarm(for: compose, lowMemory: false)
        XCTAssertEqual(fed.prewarms, 1)
    }
}

final class IntelligenceIssueMappingTests: XCTestCase {
    #if canImport(FoundationModels)
    func testLanguageModelErrorsBecomeIssues() {
        func kind(_ error: any Error) -> IntelligenceIssue.Kind? { IntelligenceIssue.from(languageModelError: error)?.kind }
        #if compiler(>=6.4) // `LanguageModelError` is in the 27 SDKs; the macOS 26 toolchain (Swift 6.3) lacks it.
        if #available(macOS 27.0, *) {
            XCTAssertEqual(kind(LanguageModelError.contextSizeExceeded(.init(contextSize: 4096, tokenCount: 5000, debugDescription: "long"))), .tooLong)
            XCTAssertEqual(kind(LanguageModelError.guardrailViolation(.init(debugDescription: "unsafe"))), .guardrail)
            XCTAssertEqual(kind(LanguageModelError.refusal(.init(explanation: "no", debugDescription: "refused"))), .refusal)
            XCTAssertEqual(kind(LanguageModelError.rateLimited(.init(resetDate: nil, debugDescription: "slow down"))), .busy)
            XCTAssertEqual(kind(LanguageModelError.unsupportedLanguageOrLocale(.init(languageCode: .init("tlh"), debugDescription: "?"))),
                           .unsupportedLanguage)
            XCTAssertEqual(kind(LanguageModelError.timeout(.init(debugDescription: "late"))), .busy)
        }
        #endif
        let context = LanguageModelSession.GenerationError.Context(debugDescription: "test")
        XCTAssertEqual(kind(LanguageModelSession.GenerationError.exceededContextWindowSize(context)), .tooLong)
        XCTAssertEqual(kind(LanguageModelSession.GenerationError.guardrailViolation(context)), .guardrail)
        XCTAssertEqual(kind(LanguageModelSession.GenerationError.rateLimited(context)), .busy)
        XCTAssertEqual(kind(LanguageModelSession.GenerationError.concurrentRequests(context)), .busy)
        XCTAssertEqual(kind(LanguageModelSession.GenerationError.assetsUnavailable(context)), .modelNotReady)
        XCTAssertEqual(kind(LanguageModelSession.GenerationError.unsupportedLanguageOrLocale(context)), .unsupportedLanguage)
        XCTAssertNil(IntelligenceIssue.from(languageModelError: CancellationError()), "Stopping isn't an issue")
        XCTAssertEqual(kind(URLError(.cannotConnectToHost)), .failed)
        XCTAssertEqual(kind(IntelligenceIssue(.instrumental)), .instrumental)
    }
    #endif

    func testAnUnsupportedLanguageSaysWhatCanBeDone() {
        let issue = IntelligenceIssue(.unsupportedLanguage)
        XCTAssertFalse(issue.recovery?.localizedCaseInsensitiveContains("choose") ?? true, "There's no language picker to choose from")
        XCTAssertTrue(issue.recovery?.contains("language Apple Intelligence supports") ?? false)
    }
}

final class WriteLyricsIntentTests: XCTestCase {
    func testSiriSaysAShortLineAndTheShortcutGetsTheSheet() {
        XCTAssertEqual(String(localized: IntentLyrics.summary(of: "[verse]\na\n\n[chorus]\nb\n\n[verse]\nc")),
                       "Wrote a verse and a chorus.")
        XCTAssertEqual(String(localized: IntentLyrics.summary(of: "[outro]\nfade")), "Wrote an outro.")
        XCTAssertEqual(String(localized: IntentLyrics.summary(of: "just words")), "Your lyrics are ready.")
    }

    func testWritesTheBracketedLyricsOrSaysWhyNot() async throws {
        let sheet = LyricSheet(sections: [.init(kind: .hook, lines: ["We run where the wires glow"])])
        let engine = LyricEngine(availability: { .available }, stream: { _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(sheet)
                continuation.finish()
            }
        })
        let lyrics = try await IntentLyrics.write(LyricBrief(description: "a night drive", seconds: 15), engine: engine)
        XCTAssertEqual(lyrics, "[hook]\nWe run where the wires glow")

        do {
            _ = try await IntentLyrics.write(LyricBrief(description: "instrumental only"), engine: engine)
            XCTFail("An instrumental brief has no words")
        } catch let failure as IntentLyrics.Failure {
            XCTAssertEqual(failure.issue.kind, .instrumental)
        }
        let off = LyricEngine(availability: { .unavailable(IntelligenceIssue(.appleIntelligenceOff)) },
                              stream: { _, _ in AsyncThrowingStream { $0.finish() } })
        do {
            _ = try await IntentLyrics.write(LyricBrief(description: "a love song"), engine: off)
            XCTFail("Unavailable says why")
        } catch let failure as IntentLyrics.Failure {
            XCTAssertEqual(failure.issue.kind, .appleIntelligenceOff)
        }
    }
}
