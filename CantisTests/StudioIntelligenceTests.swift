import CoreGraphics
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
        let spec = CoverSpec.fallback(for: CoverBrief(description: "", tags: ["synth"]))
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
        let treated = CoverPress.treat(try XCTUnwrap(context.makeImage()), with: CoverSpec.fallback(for: CoverBrief(description: "")))
        XCTAssertEqual(treated?.width, CoverPress.side)
        XCTAssertEqual(treated?.height, CoverPress.side)
    }

    func testGuidanceWinsOverTheDirection() {
        let spec = CoverSpec(motif: .city, composition: .horizon, palette: .neonDusk, texture: .grain, mood: .nocturnal)
        let steered = spec.applying(CoverGuidance(mood: .golden, palette: .moss, motif: .bloom))
        XCTAssertEqual(steered.mood, .golden)
        XCTAssertEqual(steered.palette, .moss)
        XCTAssertEqual(steered.motif, .bloom)
        XCTAssertEqual(steered.composition, .radial, "A motif chosen by hand brings a composition that suits it")
        XCTAssertEqual(spec.applying(CoverGuidance(motif: .bloom, composition: .grid)).composition, .grid)
        XCTAssertEqual(spec.applying(.none), spec)
        XCTAssertEqual(steered.caption, CoverSpec.Motif.bloom.caption, "A new motif brings a caption that describes it")
        let captioned = CoverSpec(motif: .city, composition: .horizon, palette: .neonDusk, texture: .grain,
                                  mood: .nocturnal, caption: "neon over wet streets")
        XCTAssertEqual(captioned.applying(CoverGuidance(palette: .rust, motif: .city)).caption, "neon over wet streets",
                       "The same motif keeps Apple Intelligence's caption")
        XCTAssertEqual(spec.guidance.palette, .neonDusk, "The chips start from the direction")
    }

    func testFallbackDirectionFollowsTheStyle() {
        func spec(_ tags: [String]) -> CoverSpec { .fallback(for: CoverBrief(description: "", tags: tags)) }
        XCTAssertEqual(spec(["synth"]).composition, .horizon)
        XCTAssertEqual(spec(["lofi"]).motif, .rain)
        XCTAssertEqual(spec(["rock"]).texture, .riso)
        XCTAssertEqual(spec(["ambient"]).palette, .haze)
        XCTAssertEqual(spec(["folk"]).palette, .moss)
        XCTAssertEqual(spec([]), spec([]), "Stable for a brief")
        XCTAssertEqual(CoverSpec.fallback(for: CoverBrief(description: "a rainy piano night")).motif, .rain, "Words count too")
    }

    func testDirectionPromptCarriesTheBriefChipsAndNudge() {
        let brief = CoverBrief(description: "night bus", tags: ["lofi"], lyrics: "[verse]\nRain on glass", title: "Bus")
        let prompt = CoverSpecPrompt.make(brief, guidance: CoverGuidance(palette: .tide, nudge: "  more like a postcard  "))
        XCTAssertTrue(prompt.contains("Song description: night bus"))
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

    private let coverEngine = CoverEngine(prepare: { .pressed },
                                          direct: { brief, _ in CoverSpec.fallback(for: brief) },
                                          paint: { _, _ in AsyncThrowingStream { $0.finish() } })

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
        XCTAssertEqual(TakeCoverAction.offered(for: .pressed, hasCover: false), [.make, .chooseImage, .choosePhoto])
        XCTAssertEqual(TakeCoverAction.offered(for: .pressedAndPainted, hasCover: true), [.replace, .chooseImage, .choosePhoto, .remove])
        XCTAssertEqual(TakeCoverAction.offered(for: .unavailable(IntelligenceIssue(.appleIntelligenceOff)), hasCover: true),
                       [.chooseImage, .choosePhoto, .remove], "Your own image works without Apple Intelligence")
        XCTAssertEqual(TakeCoverAction.offered(for: .unknown, hasCover: false), [.chooseImage, .choosePhoto])
    }

    func testANewTakesCoverWaitsForItsTakeThePressingAndItsImage() {
        XCTAssertTrue(AutoCoverRun.shouldStart(enabled: true, capability: .pressed))
        XCTAssertFalse(AutoCoverRun.shouldStart(enabled: false, capability: .pressed))
        XCTAssertFalse(AutoCoverRun.shouldStart(enabled: true, capability: .unavailable(IntelligenceIssue(.appleIntelligenceOff))))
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
        XCTAssertEqual(studio.coverCapability, .pressed)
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

    func testCoverEachTakeIsRemembered() throws {
        // Named by absolute path, so the suite's file stays in the test's temporary folder.
        let defaults = try XCTUnwrap(UserDefaults(suiteName: folder.appending(path: "Preferences").path))
        XCTAssertFalse(SettingsViewModel(defaults: defaults).coverEachTake, "Off by default")
        SettingsViewModel(defaults: defaults).coverEachTake = true
        XCTAssertTrue(SettingsViewModel(defaults: defaults).coverEachTake)
    }
}

final class WriteLyricsIntentTests: XCTestCase {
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
