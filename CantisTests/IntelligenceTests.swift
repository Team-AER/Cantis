import CoreGraphics
import SwiftData
import XCTest
@testable import Cantis

/// The pure parts of lyric writing and cover making. No test calls Apple's models: writers and artists run on test
/// engines.
final class LyricSheetTests: XCTestCase {
    func testStructureFollowsLength() {
        XCTAssertEqual(LyricPlan.forLength(seconds: 15).kinds, [.hook])
        XCTAssertEqual(LyricPlan.forLength(seconds: 22).kinds, [.hook])
        XCTAssertEqual(LyricPlan.forLength(seconds: 30).kinds, [.verse, .chorus])
        XCTAssertEqual(LyricPlan.forLength(seconds: 60).kinds, [.verse, .chorus, .verse, .chorus])
        let twoMinutes = LyricPlan.forLength(seconds: 120).kinds
        XCTAssertEqual(twoMinutes, [.verse, .preChorus, .chorus, .verse, .preChorus, .chorus, .bridge, .chorus])
        XCTAssertEqual(LyricPlan.forLength(seconds: 240).kinds.last, .outro)
        XCTAssertEqual(LyricPlan.forLength(seconds: .nan).kinds, [.verse, .chorus], "A broken length writes a short song")
        // Longer takes never hold fewer lines.
        let lengths: [Double] = [10, 15, 30, 45, 60, 90, 120, 180, 300]
        let lines = lengths.map { LyricPlan.forLength(seconds: $0).maximumLines }
        XCTAssertEqual(lines, lines.sorted())
    }

    func testOutlineNamesEachPartInOrder() {
        let outline = LyricPlan.forLength(seconds: 30).outline
        XCTAssertEqual(outline, "1. verse: 4 lines\n2. chorus: 4 lines")
        XCTAssertTrue(LyricPlan.forLength(seconds: 15).outline.contains("hook: 2 to 4 lines"))
    }

    func testRendersTheBracketedFormTheMusicModelReads() {
        let sheet = LyricSheet(sections: [
            .init(kind: .verse, lines: ["Sunlight through the window pane", "Coffee steam and soft refrain"]),
            .init(kind: .preChorus, lines: []),
            .init(kind: .chorus, lines: ["Drifting slow through golden haze"]),
        ])
        XCTAssertEqual(sheet.rendered, """
            [verse]
            Sunlight through the window pane
            Coffee steam and soft refrain

            [chorus]
            Drifting slow through golden haze
            """)
        // The same tags as the default draft and the renderer's fallback.
        XCTAssertTrue(GenerationParameters.default.lyrics.contains(LyricSheet.Kind.verse.tag))
        XCTAssertTrue(GenerationParameters.default.lyrics.contains(LyricSheet.Kind.chorus.tag))
        XCTAssertEqual(LyricSheet.Kind.allCases.map(\.tag), ["[verse]", "[pre-chorus]", "[chorus]", "[bridge]", "[outro]", "[hook]"])
    }

    func testParsesWhatMusiciansType() {
        let sheet = LyricSheet(parsing: """
            Opening words before any tag
            [Verse 2]
            First line

            [Pre-Chorus]
            Rising
            [Intro]
            Unknown tag keeps its words
            [Chorus]
            """)
        XCTAssertEqual(sheet.sections.map(\.kind), [.verse, .verse, .preChorus, .verse])
        XCTAssertEqual(sheet.sections[1].lines, ["First line"])
        XCTAssertEqual(sheet.lineCount, 4, "An empty chorus is dropped; nothing written is lost")
        XCTAssertEqual(LyricSheet(parsing: GenerationParameters.default.lyrics).rendered,
                       GenerationParameters.default.lyrics.split(separator: "\n", omittingEmptySubsequences: false)
                           .map { $0.trimmingCharacters(in: .whitespaces) }.joined(separator: "\n"),
                       "The default lyrics round-trip")
        XCTAssertEqual(LyricSheet.Kind(label: "PreChorus"), .preChorus)
        XCTAssertEqual(LyricSheet.Kind(label: "refrain"), .chorus)
        XCTAssertNil(LyricSheet.Kind(label: "spoken word"))
    }

    func testCleansModelLines() {
        XCTAssertEqual(LyricSheet.clean("  [Chorus] Hold on tight "), "Hold on tight")
        XCTAssertEqual(LyricSheet.clean("1. Streetlights hum"), "Streetlights hum")
        XCTAssertEqual(LyricSheet.clean("- Rain on glass"), "Rain on glass")
        XCTAssertEqual(LyricSheet.clean("“Every quiet sounds like you”"), "Every quiet sounds like you")
        XCTAssertEqual(LyricSheet.clean("A line with [brackets]"), "A line with brackets")
        XCTAssertEqual(LyricSheet.clean("99 red lights"), "99 red lights", "Numbers that are words stay")
    }

    func testInstrumentalBriefsAreRecognised() {
        XCTAssertTrue(LyricBrief(description: "warm pads", tags: ["ambient", "Instrumental"]).isInstrumental)
        XCTAssertTrue(LyricBrief(description: "A groove with no vocals at all").isInstrumental)
        XCTAssertTrue(LyricBrief(description: "beats", tags: ["no-vocals"]).isInstrumental)
        XCTAssertFalse(LyricBrief(description: "A vocal ballad about the sea", tags: ["vocal", "pop"]).isInstrumental)
    }

    func testPromptsCarryTheBriefPlanAndLanguage() {
        let brief = LyricBrief(description: "a late train home", tags: ["lofi", "jazz"], seconds: 30, language: "es")
        let write = LyricPrompt.write(brief)
        XCTAssertTrue(write.contains("a late train home"))
        XCTAssertTrue(write.contains("Style: lofi, jazz"))
        XCTAssertTrue(write.contains("Length: 30 seconds"))
        XCTAssertTrue(write.contains("Write every line in Spanish."))
        XCTAssertTrue(write.contains(brief.plan.outline))
        XCTAssertNil(LyricPrompt.languageName(for: "unknown"))
        XCTAssertNil(LyricPrompt.languageName(for: nil))

        var existing = brief
        existing.existingLyrics = "[verse]\nOld line\n" + String(repeating: "x", count: 9_000)
        let refine = LyricPrompt.refine(existing, .tighterRhymes)
        XCTAssertTrue(refine.hasPrefix("Rework"))
        XCTAssertTrue(refine.contains(LyricRefinement.tighterRhymes.instruction))
        XCTAssertTrue(refine.contains("Old line"))
        XCTAssertLessThan(refine.count, 5_500, "Long lyrics are cut so the prompt fits the model's context")
        XCTAssertTrue(LyricPrompt.refine(existing, .fitToLength).contains(brief.plan.outline))
    }

    func testOnlySettledLinesShowWhileWriting() {
        let raw = LyricSheet(sections: [
            .init(kind: .verse, lines: ["Rain draws maps", "The kettle si"]),
        ])
        XCTAssertEqual(LyricWriter.settled(raw, finished: false).sections[0].lines, ["Rain draws maps"])
        XCTAssertEqual(LyricWriter.settled(raw, finished: true).sections[0].lines, ["Rain draws maps", "The kettle si"])
        // A new section settles the last line of the one before.
        let next = LyricSheet(sections: raw.sections + [.init(kind: .chorus, lines: [])])
        let settled = LyricWriter.settled(next, finished: false)
        XCTAssertEqual(settled.sections.map(\.kind), [.verse, .chorus], "A label shows as soon as its kind is known")
        XCTAssertEqual(settled.sections[0].lines.count, 2)
        XCTAssertEqual(LyricWriter.finalized(next).sections.map(\.kind), [.verse], "Empty sections are dropped at the end")
    }
}

@MainActor
final class LyricWriterTests: XCTestCase {
    private func engine(_ snapshots: [LyricSheet], availability: IntelligenceAvailability = .available,
                        failure: Error? = nil, calls: Counter = Counter()) -> LyricEngine {
        LyricEngine(availability: { availability }, stream: { _, _ in
            calls.increment()
            return AsyncThrowingStream { continuation in
                for snapshot in snapshots { continuation.yield(snapshot) }
                if let failure { continuation.finish(throwing: failure) } else { continuation.finish() }
            }
        })
    }

    private func waitWhileWriting(_ writer: LyricWriter) async {
        for _ in 0..<200 where writer.state == .writing { try? await Task.sleep(for: .milliseconds(10)) }
    }

    func testWritesAndFinishesWithCleanSheet() async {
        let partial = LyricSheet(sections: [.init(kind: .hook, lines: ["We run where the wires glow", "Faster than the ra"])])
        let full = LyricSheet(sections: [.init(kind: .hook, lines: ["We run where the wires glow", "Faster than the radio"])])
        let writer = LyricWriter(engine: engine([partial, full]))
        writer.write(LyricBrief(description: "night drive", seconds: 15))
        XCTAssertEqual(writer.state, .writing)
        await waitWhileWriting(writer)
        XCTAssertEqual(writer.state, .finished)
        XCTAssertEqual(writer.rendered, "[hook]\nWe run where the wires glow\nFaster than the radio")
        XCTAssertEqual(writer.action, .write)
    }

    func testInstrumentalIsDeclinedWithoutAskingTheModel() {
        let calls = Counter()
        let writer = LyricWriter(engine: engine([], calls: calls))
        writer.write(LyricBrief(description: "pads", tags: ["instrumental"]))
        XCTAssertEqual(writer.issue?.kind, .instrumental)
        XCTAssertEqual(writer.issue?.isRefusal, true)
        XCTAssertEqual(calls.value, 0)
    }

    func testUnavailableModelReportsItsReason() {
        let calls = Counter()
        let writer = LyricWriter(engine: engine([], availability: .unavailable(IntelligenceIssue(.appleIntelligenceOff)), calls: calls))
        writer.write(LyricBrief(description: "song"))
        XCTAssertEqual(writer.issue?.kind, .appleIntelligenceOff)
        XCTAssertNotNil(writer.issue?.recovery, "The musician is told where to turn it on")
        XCTAssertEqual(calls.value, 0)
    }

    func testModelErrorsBecomeIssues() async {
        let writer = LyricWriter(engine: engine([], failure: IntelligenceIssue(.tooLong)))
        writer.refine(LyricBrief(description: "song", existingLyrics: "[verse]\nline"), .simpler)
        await waitWhileWriting(writer)
        XCTAssertEqual(writer.issue?.kind, .tooLong)
        XCTAssertEqual(writer.action, .refine(.simpler))
    }

    func testRefiningNothingWritesFresh() {
        let writer = LyricWriter(engine: engine([]))
        writer.refine(LyricBrief(description: "song", existingLyrics: "  \n"), .moreVivid)
        XCTAssertEqual(writer.action, .write)
    }

    func testCancelKeepsWhatWasWritten() async {
        let slow = LyricEngine(availability: { .available }, stream: { _, _ in
            AsyncThrowingStream { continuation in
                continuation.yield(LyricSheet(sections: [.init(kind: .verse, lines: ["First line", "Second"])]))
                let task = Task {
                    try? await Task.sleep(for: .seconds(30))
                    continuation.finish()
                }
                continuation.onTermination = { _ in task.cancel() }
            }
        })
        let writer = LyricWriter(engine: slow)
        writer.write(LyricBrief(description: "song"))
        for _ in 0..<100 where writer.sheet.lineCount == 0 { try? await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(writer.sheet.sections.first?.lines, ["First line"])
        writer.cancel()
        XCTAssertEqual(writer.state, .cancelled)
        XCTAssertEqual(writer.sheet.lineCount, 1)
        writer.reset()
        XCTAssertEqual(writer.state, .idle)
        XCTAssertTrue(writer.sheet.isEmpty)
    }

    func testCancellationIsNotAnIssue() {
        XCTAssertNil(LyricWriter.issue(for: CancellationError()))
        XCTAssertEqual(LyricWriter.issue(for: IntelligenceIssue(.busy))?.kind, .busy)
    }

    #if DEBUG
    func testStandInLyricsFollowTheLength() {
        XCTAssertEqual(IntelligenceDemo.cannedLyrics(for: LyricBrief(description: "x", seconds: 15)).sections.map(\.kind), [.hook])
        let minute = IntelligenceDemo.cannedLyrics(for: LyricBrief(description: "x", seconds: 60))
        XCTAssertEqual(minute.sections.map(\.kind), [.verse, .chorus, .verse, .chorus])
        XCTAssertNotEqual(minute.sections[0].lines, minute.sections[2].lines, "Verses differ; choruses repeat")
        XCTAssertEqual(minute.sections[1].lines, minute.sections[3].lines)
    }
    #endif
}

final class CoverConceptTests: XCTestCase {
    func testLyricExcerptDropsSectionTagsAndStaysShort() {
        let excerpt = CoverSpecPrompt.lyricExcerpt("[verse]\nRain draws maps along the glass\n[chorus]\nStay a while")
        XCTAssertEqual(excerpt, "Rain draws maps along the glass\nStay a while", "Section tags are not part of the picture")
        let long = String(repeating: "A line of lyrics here\n", count: 100)
        XCTAssertLessThanOrEqual(CoverSpecPrompt.lyricExcerpt(long).count, 420)
    }

    func testSanitizingRemovesLetteringPeopleAndFiller() {
        let kept = CoverConcept.sanitized([
            "Album cover of a neon city at night",
            "the band name in gold lettering",
            "a woman looking at the sea",
            "Rain on a dark window.",
            "a \"STOP\" sign",
            "rain on a dark window",
            "glowing violet haze",
            "a low magenta sun",
            "one too many",
        ])
        XCTAssertEqual(kept, ["of a neon city at night", "Rain on a dark window", "glowing violet haze", "a low magenta sun"])
    }

}

@MainActor
final class CoverArtistTests: XCTestCase {
    private func image() -> CGImage {
        let context = CGContext(data: nil, width: 64, height: 48, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(CGColor(srgbRed: 0.1, green: 0.4, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 64, height: 48))
        return context.makeImage()!
    }

    private let spec = CoverSpec(motif: .moon, composition: .field, palette: .haze, texture: .clean, mood: .dreamy,
                                 subject: "a pale moon", caption: "a pale moon on still water", phrases: ["mist", "a pale moon"])

    private func engine(capability: CoverArtist.Capability, directions: Counter = Counter(), draws: Bool = true,
                        failure: IntelligenceIssue? = nil, directionFailure: IntelligenceIssue? = nil,
                        failsWhile failing: Flag = Flag(true)) -> CoverEngine {
        let picture = CoverEngine.Image(image: image())
        let spec = spec
        return CoverEngine(prepare: { capability },
                           direct: { _, steering in
                               directions.increment()
                               if let directionFailure, failing.value { throw directionFailure }
                               return steering.trimmedNudge.isEmpty ? spec : CoverSpec(motif: .sea, composition: .horizon, palette: .tide,
                                                                                        texture: .grain, mood: .bright, caption: "the sea")
                           },
                           generate: { _, source, limit in
                               AsyncThrowingStream { continuation in
                                   if let failure { return continuation.finish(throwing: failure) }
                                   // The source sleeve must reach Image Playground.
                                   if draws, source != nil { for _ in 0..<limit { continuation.yield(picture) } }
                                   continuation.finish()
                               }
                           })
    }

    private func waitWhileWorking(_ artist: CoverArtist) async {
        for _ in 0..<1_000 where artist.isWorking { try? await Task.sleep(for: .milliseconds(10)) }
    }

    func testDirectsThenDrawsCandidatesAndTryAgainDrawsAFreshRound() async {
        let directions = Counter()
        let artist = CoverArtist(engine: engine(capability: .automatic, directions: directions))
        await artist.prepare()
        artist.make(CoverBrief(description: "ambient", title: "Still"))
        XCTAssertEqual(artist.state, .directing)
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.state, .finished)
        XCTAssertEqual(artist.spec, spec)
        XCTAssertEqual(artist.candidates.count, CoverArtist.candidateCount)
        XCTAssertTrue(artist.candidates.allSatisfy { $0.source == .generated })
        let firstSource = artist.plan?.source

        artist.tryAgain()
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.candidates.count, CoverArtist.candidateCount)
        XCTAssertNotEqual(artist.plan?.source.seed, firstSource?.seed, "Trying again starts from a fresh sleeve")
        XCTAssertEqual(directions.value, 1, "from the same direction")
    }

    func testSteeringRedrawsAndANudgeDirectsAgain() async {
        let directions = Counter()
        let artist = CoverArtist(engine: engine(capability: .automatic, directions: directions))
        artist.make(CoverBrief(description: "ambient"))
        await waitWhileWorking(artist)
        artist.steer(CoverSteering(palette: .emberGlow, texture: .riso))
        XCTAssertEqual(artist.state, .generating, "Chips draw again at once")
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.spec?.palette, .emberGlow)
        XCTAssertEqual(artist.spec?.texture, .riso)
        XCTAssertEqual(artist.spec?.motif, .moon, "What wasn't steered stays as directed")
        XCTAssertTrue(artist.candidates.allSatisfy { $0.spec.palette == .emberGlow })
        XCTAssertEqual(directions.value, 1)

        artist.steer(CoverSteering(palette: .emberGlow, nudge: "more like the seaside"))
        XCTAssertEqual(artist.state, .directing, "A new nudge asks Apple Intelligence again")
        await waitWhileWorking(artist)
        XCTAssertEqual(directions.value, 2)
        XCTAssertEqual(artist.spec?.motif, .sea)
        XCTAssertEqual(artist.spec?.palette, .emberGlow, "The musician's chips still win")
    }

    func testAutomaticDrawsIntoTheCrateFromTheSourceSleeve() async {
        let artist = CoverArtist(engine: engine(capability: .automatic))
        await artist.prepare()
        XCTAssertEqual(artist.route, .generated, "Image generation is the default where it works")
        artist.make(CoverBrief(description: "ambient", title: "Still"))
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.state, .finished)
        XCTAssertEqual(artist.source?.width, CoverPress.side, "Image Playground starts from a sleeve laid out by the press")
        XCTAssertEqual(artist.candidates.count, CoverArtist.candidateCount)
        XCTAssertTrue(artist.candidates.allSatisfy { $0.source == .generated })
        XCTAssertEqual(artist.candidates.first?.image.width, 64, "Covers arrive as drawn: the studio print finish is off by default")
        XCTAssertNotNil(artist.plan)

        let drawn = artist.candidates.map(\.id)
        artist.steer(CoverSteering(studioPrint: true))
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.candidates.count, CoverArtist.candidateCount, "The finish re-finishes, it doesn't redraw")
        XCTAssertNotEqual(artist.candidates.map(\.id), drawn)
        XCTAssertTrue(artist.candidates.allSatisfy { $0.image.width == CoverPress.side && $0.original?.width == 64 },
                      "Printed in the studio's inks, keeping the drawing to turn the finish off again")
        artist.steer(CoverSteering(studioPrint: false))
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.candidates.first?.image.width, 64)
    }

    func testImageGenerationThatFailsShowsItsIssueWithTryAgain() async {
        for kind in [IntelligenceIssue.Kind.imagesNotSupported, .imagesNeedPerson] {
            let artist = CoverArtist(engine: engine(capability: .automatic, failure: IntelligenceIssue(kind)))
            artist.make(CoverBrief(description: "ambient"))
            await waitWhileWorking(artist)
            XCTAssertEqual(artist.issue?.kind, kind, "Nothing stands in for a drawing that failed")
            XCTAssertEqual(artist.route, .generated)
            XCTAssertTrue(artist.candidates.isEmpty)
            XCTAssertTrue(artist.canTryAgain)
        }
    }

    func testImagePlaygroundIsSeededAndAFreshControllerFollowsSteering() async {
        let artist = CoverArtist(engine: engine(capability: .playground))
        await artist.prepare()
        artist.make(CoverBrief(description: "rain on a night bus", tags: ["lofi"], lyrics: "Neon rain on the window glass",
                               title: "Night bus"))
        for _ in 0..<500 where artist.state != .inPlayground { try? await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(artist.state, .inPlayground)
        XCTAssertEqual(artist.route, .playground)
        XCTAssertTrue(artist.candidates.isEmpty, "Image Playground draws in the desk, not into the crate")
        XCTAssertEqual(artist.source?.width, CoverPress.side)
        XCTAssertEqual(artist.revision, 1)
        XCTAssertEqual(artist.plan?.concepts.first, CoverGuidance.concise(spec.subject))
        XCTAssertLessThanOrEqual(artist.plan?.concepts.count ?? 0, CoverGuidance.maximumConcepts)
        XCTAssertTrue(artist.plan?.concepts.contains("neon rain") ?? false, "Lyrics are a first-class input")
        XCTAssertFalse(artist.isWorking)

        artist.steer(CoverSteering(palette: .emberGlow))
        for _ in 0..<500 where artist.revision == 1 { try? await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(artist.revision, 2, "Image Playground reads concepts once, so steering makes a fresh controller")
        XCTAssertTrue(artist.plan?.concepts.contains(CoverGuidance.concept(for: CoverPalette.emberGlow)) ?? false)
        XCTAssertEqual(artist.plan?.source.spec.palette, .emberGlow, "and a source sleeve in the new inks")

        artist.steer(CoverSteering(palette: .emberGlow, studioPrint: true))
        try? await Task.sleep(for: .milliseconds(100))
        XCTAssertEqual(artist.revision, 2, "The finish applies to the chosen image; Image Playground keeps drawing")

        let chosen = await artist.adopt(playgroundImage: image())
        XCTAssertEqual(chosen?.source, .generated)
        XCTAssertEqual(chosen?.image.width, CoverPress.side, "Studio print on: printed in the inks")
        XCTAssertEqual(artist.state, .finished)
    }

    func testAFailedDirectionShowsItsIssueAndTryAgainDirectsAgain() async {
        let refusal = IntelligenceIssue(.refusal)
        let brief = CoverBrief(description: "rain on a night bus", tags: ["lofi"], title: "Night bus")
        for capability in [CoverArtist.Capability.playground, .automatic] {
            let directions = Counter()
            let failing = Flag(true)
            let artist = CoverArtist(engine: engine(capability: capability, directions: directions, directionFailure: refusal,
                                                    failsWhile: failing))
            await artist.prepare()
            artist.make(brief)
            await waitWhileWorking(artist)
            XCTAssertEqual(artist.issue, refusal, "\(capability): no direction is invented when Apple Intelligence declines")
            XCTAssertNil(artist.spec)
            XCTAssertNil(artist.plan, "Image Playground isn't seeded without a direction")
            XCTAssertTrue(artist.candidates.isEmpty)
            XCTAssertTrue(artist.canTryAgain)

            failing.value = false
            artist.tryAgain()
            XCTAssertEqual(artist.state, .directing, "Try again asks Apple Intelligence again")
            for _ in 0..<500 where artist.isWorking || artist.state == .idle { try? await Task.sleep(for: .milliseconds(10)) }
            XCTAssertEqual(directions.value, 2)
            XCTAssertEqual(artist.spec, spec)
            XCTAssertEqual(artist.state, capability == .playground ? .inPlayground : .finished)
        }
    }

    func testTheTakesOwnWordsSayWhatToChangeRatherThanOfferTryAgain() async {
        for kind in [IntelligenceIssue.Kind.tooLong, .unsupportedLanguage] {
            let artist = CoverArtist(engine: engine(capability: .playground, directionFailure: IntelligenceIssue(kind)))
            await artist.prepare()
            artist.make(CoverBrief(description: "ambient"))
            await waitWhileWorking(artist)
            XCTAssertEqual(artist.issue?.kind, kind)
            XCTAssertFalse(artist.canTryAgain, "\(kind): asking again with the same words can't work")
            XCTAssertTrue(artist.issue?.recovery?.contains("Compose") == true, "and the issue says where to change them")
        }
    }

    func testTryAgainAfterImageGenerationWentAwayChecksTheDeviceAgain() async {
        let creatorGone = Flag(false)
        let spec = spec
        let artist = CoverArtist(engine: CoverEngine(
            prepare: { creatorGone.value ? .playground : .automatic },
            direct: { _, _ in spec },
            generate: { _, _, _ in AsyncThrowingStream { $0.finish(throwing: IntelligenceIssue(.imagesNotSupported)) } }))
        await artist.prepare()
        artist.make(CoverBrief(description: "ambient"))
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.issue?.kind, .imagesNotSupported)
        XCTAssertTrue(artist.canTryAgain)

        creatorGone.value = true
        artist.tryAgain()
        for _ in 0..<500 where artist.state != .inPlayground { try? await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(artist.capability, .playground, "The stale automatic route isn't retried")
        XCTAssertEqual(artist.route, .playground)
        XCTAssertEqual(artist.state, .inPlayground)
    }

    func testTryAgainChecksAgainOnceAppleIntelligenceIsOn() async {
        let off = IntelligenceIssue(.appleIntelligenceOff)
        let available = Flag(false)
        let spec = spec
        let artist = CoverArtist(engine: CoverEngine(prepare: { available.value ? .playground : .unavailable(off) },
                                                     direct: { _, _ in spec },
                                                     generate: { _, _, _ in AsyncThrowingStream { $0.finish() } }))
        await artist.prepare()
        XCTAssertFalse(artist.capability.canMake)
        artist.make(CoverBrief(description: "ambient"))
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.issue, off)
        XCTAssertEqual(off.settingsURL != nil, IntelligenceSettings.url != nil, "Off says where to turn it on")

        available.value = true
        artist.tryAgain()
        for _ in 0..<500 where artist.state != .inPlayground { try? await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(artist.capability, .playground)
        XCTAssertEqual(artist.route, .playground)
        XCTAssertEqual(artist.state, .inPlayground)
    }

    func testAPlaygroundDrawingFinishedAfterSteeringIsDropped() async {
        let artist = CoverArtist(engine: engine(capability: .playground))
        await artist.prepare()
        artist.make(CoverBrief(description: "ambient"), steering: CoverSteering(studioPrint: true))
        for _ in 0..<500 where artist.state != .inPlayground { try? await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(artist.state, .inPlayground)

        // Done, then a steering chip while the studio print finish is still being applied.
        let adopting = Task { await artist.adopt(playgroundImage: image()) }
        await Task.yield()
        artist.steer(CoverSteering(palette: .emberGlow, studioPrint: true))
        let adopted = await adopting.value
        XCTAssertNil(adopted, "The drawing belonged to the controller the chip replaced")
        XCTAssertTrue(artist.candidates.isEmpty)
        for _ in 0..<500 where artist.state != .inPlayground { try? await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(artist.state, .inPlayground, "Image Playground draws again from the steered sleeve")
    }

    func testChosenImagesAreOfferedPlainAndTreated() async {
        let artist = CoverArtist(engine: engine(capability: .unavailable(IntelligenceIssue(.appleIntelligenceOff))))
        let photo = image()
        artist.present(chosen: photo)
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.candidates.count, CoverArtist.candidateCount)
        XCTAssertTrue(artist.candidates.allSatisfy { $0.source == .chosen })
        XCTAssertEqual(artist.route, .treating)
        XCTAssertEqual(artist.controls, [.useCover], "Nothing to steer on the musician's own image")
        XCTAssertTrue(artist.candidates.first?.image === photo, "First as it is")
        XCTAssertEqual(Set(artist.candidates.dropFirst().map(\.spec.palette)).count, CoverArtist.candidateCount - 1)
        XCTAssertFalse(artist.canTryAgain)
    }

    func testUnavailableReportsItsReason() async {
        let artist = CoverArtist(engine: engine(capability: .unavailable(IntelligenceIssue(.deviceNotEligible))))
        artist.make(CoverBrief(description: "ambient"))
        await waitWhileWorking(artist)
        XCTAssertEqual(artist.issue?.kind, .deviceNotEligible)
        XCTAssertNil(artist.spec)
        XCTAssertTrue(artist.candidates.isEmpty)
        XCTAssertFalse(artist.capability.canMake)
        XCTAssertFalse(artist.canTryAgain, "Not a device Cantis is for")
    }

    #if DEBUG
    func testTheStandInDrawsAutomatically() async {
        let spec = try? await IntelligenceDemo.coverEngine.direct(CoverBrief(description: "", tags: ["lofi"]), .none)
        XCTAssertEqual(spec?.motif, .rain)
        XCTAssertEqual(IntelligenceDemo.nudged(IntelligenceDemo.cannedSpec(for: CoverBrief(description: "")), by: "warm seaside").motif, .sea)
        let capability = await IntelligenceDemo.coverEngine.prepare()
        XCTAssertEqual(capability, .automatic, "The stand-in draws; it never stands in with prints")
    }
    #endif
}

@MainActor
final class TakeCoverTests: XCTestCase {
    private var folder: URL!

    override func setUp() async throws {
        folder = FileManager.default.temporaryDirectory.appending(path: "CantisTests-Covers-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: folder)
    }

    private func image(side: Int = 40) -> CGImage {
        let context = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0,
                                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        context.setFillColor(CGColor(srgbRed: 1, green: 0.36, blue: 0.6, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: side, height: side))
        return context.makeImage()!
    }

    func testCoverIsWrittenBesideTheAudioAndReplacedSafely() throws {
        let first = try TakeCoverFile.write(image(), in: folder, besideAudioNamed: "generated-ABC.wav")
        XCTAssertEqual(first.deletingLastPathComponent().standardizedFileURL, folder.standardizedFileURL)
        XCTAssertTrue(first.lastPathComponent.hasPrefix("generated-ABC.cover-"))
        XCTAssertEqual(first.pathExtension, TakeCoverFile.canEncodeHEIC ? "heic" : "jpg")
        XCTAssertNotNil(TakeCoverFile.load(first))
        XCTAssertEqual(TakeCoverFile.load(first, maxPixelSize: 16)?.width, 16)

        let second = try TakeCoverFile.write(image(), in: folder, besideAudioNamed: "generated-ABC.wav", replacing: first)
        XCTAssertNotEqual(first, second, "Each cover has a fresh name, so caches never show the old one")
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: second.path))
        let leftovers = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        XCTAssertEqual(leftovers, [second.lastPathComponent], "No staging file is left behind")

        let folderCover = try TakeCoverFile.write(image(), in: folder)
        XCTAssertTrue(folderCover.lastPathComponent.hasPrefix("cover-"))
        XCTAssertTrue(TakeCoverFile.isCover(named: folderCover.lastPathComponent))
    }

    func testLargeCoversAreStoredAtAModestSize() throws {
        let efficient = try TakeCoverFile.write(image(side: 2_000), in: folder, quality: .efficient)
        XCTAssertEqual(TakeCoverFile.load(efficient)?.width, 1024)
        let high = try TakeCoverFile.write(image(side: 2_000), in: folder, quality: .high)
        XCTAssertEqual(TakeCoverFile.load(high)?.width, TakeCoverFile.maximumSide)
    }

    func testRemovingOnlyEverTouchesCoverFiles() throws {
        let audio = folder.appending(path: "generated-ABC.wav")
        try Data("RIFF".utf8).write(to: audio)
        TakeCoverFile.remove(audio)
        XCTAssertTrue(FileManager.default.fileExists(atPath: audio.path))
        TakeCoverFile.remove(folder.appending(path: "cover-missing.jpg"))
    }

    func testStoredPathFollowsTheAudioPath() {
        XCTAssertEqual(TakeCoverFile.storedPath(forCoverNamed: "generated-A.cover-1.jpg", besideStoredAudioPath: "generated-A.wav"),
                       "generated-A.cover-1.jpg")
        XCTAssertEqual(TakeCoverFile.storedPath(forCoverNamed: "x.cover-1.jpg", besideStoredAudioPath: "/Users/me/Takes/x.wav"),
                       "/Users/me/Takes/x.cover-1.jpg")
    }

    func testHistoryServiceKeepsOneCoverAndDeletesItWithTheTake() throws {
        let container = try ModelContainer(for: GeneratedTrack.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let service = HistoryService(context: container.mainContext)
        // An absolute path keeps the test away from the musician's Generated folder.
        let audio = folder.appending(path: "generated-take.wav")
        try Data("RIFF".utf8).write(to: audio)
        let track = GeneratedTrack(title: "Take", prompt: "", lyrics: "", tags: [], duration: 30, variance: 0.5,
                                   seed: nil, generationID: UUID().uuidString, audioFilePath: audio.path)
        try service.insert(track)
        XCTAssertNil(track.coverURL)

        try service.setCover(image(), for: track)
        let first = try XCTUnwrap(track.coverURL)
        XCTAssertEqual(first.deletingLastPathComponent().resolvingSymlinksInPath(), folder.resolvingSymlinksInPath())
        XCTAssertTrue(track.coverFilePath?.hasPrefix("/") == true, "An absolute audio path gives an absolute cover path")

        try service.setCover(image(), for: track)
        let second = try XCTUnwrap(track.coverURL)
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.path), "The earlier cover is removed")

        try service.removeCover(from: track)
        XCTAssertNil(track.coverFilePath)
        XCTAssertFalse(FileManager.default.fileExists(atPath: second.path))

        try service.setCover(image(), for: track)
        let third = try XCTUnwrap(track.coverURL)
        try service.delete(track)
        XCTAssertFalse(FileManager.default.fileExists(atPath: third.path), "Deleting a take deletes its cover")
        XCTAssertFalse(FileManager.default.fileExists(atPath: audio.path))
    }

    func testCoverCacheDecodesOnce() async throws {
        let url = try TakeCoverFile.write(image(side: 300), in: folder)
        let cache = TakeCoverImages()
        XCTAssertNil(cache.cached(url, side: 100))
        let decoded = await cache.image(url, side: 100)
        XCTAssertEqual(decoded?.width, 128, "Sizes round up to shared buckets")
        XCTAssertNotNil(cache.cached(url, side: 120))
    }
}

/// A store written before takes had covers opens with the cover property empty.
final class GeneratedTrackMigrationTests: XCTestCase {
    enum SchemaV1: VersionedSchema {
        static let versionIdentifier = Schema.Version(1, 0, 0)
        static var models: [any PersistentModel.Type] { [GeneratedTrack.self] }

        @Model
        final class GeneratedTrack {
            @Attribute(.unique) var id: UUID
            var title: String
            var prompt: String
            var lyrics: String
            var tags: [String]
            var duration: TimeInterval
            var variance: Double
            var seed: Int?
            @Attribute(.unique) var generationID: String
            var audioFilePath: String?
            var format: String
            var soundID: UUID?
            var soundName: String?
            var soundVersionID: UUID?
            var soundVersionName: String?
            var isFavorite: Bool
            var createdAt: Date

            init(title: String) {
                id = UUID()
                self.title = title
                prompt = "rain"
                lyrics = "[verse]\nline"
                tags = ["lofi"]
                duration = 30
                variance = 0.5
                seed = 7
                generationID = UUID().uuidString
                audioFilePath = "generated-old.wav"
                format = "wav"
                isFavorite = true
                createdAt = .now
            }
        }
    }

    @MainActor
    func testExistingStoreGainsAnEmptyCover() throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "CantisTests-Migration-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let url = folder.appending(path: "default.store")

        do {
            let old = try ModelContainer(for: Schema(versionedSchema: SchemaV1.self), configurations: ModelConfiguration(url: url))
            old.mainContext.insert(SchemaV1.GeneratedTrack(title: "Before covers"))
            try old.mainContext.save()
        }

        let current = try ModelContainer(for: Cantis.GeneratedTrack.self, configurations: ModelConfiguration(url: url))
        let tracks = try current.mainContext.fetch(FetchDescriptor<Cantis.GeneratedTrack>())
        XCTAssertEqual(tracks.count, 1)
        let track = try XCTUnwrap(tracks.first)
        XCTAssertEqual(track.title, "Before covers")
        XCTAssertEqual(track.audioFilePath, "generated-old.wav")
        XCTAssertTrue(track.isFavorite)
        XCTAssertNil(track.coverFilePath)

        track.coverFilePath = "generated-old.cover-12345678.jpg"
        try current.mainContext.save()
        let reread = try ModelContainer(for: Cantis.GeneratedTrack.self, configurations: ModelConfiguration(url: url))
        XCTAssertEqual(try reread.mainContext.fetch(FetchDescriptor<Cantis.GeneratedTrack>()).first?.coverFilePath,
                       "generated-old.cover-12345678.jpg")
    }
}

/// Counts calls from any thread.
final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    var value: Int { lock.withLock { count } }
    func increment() { lock.withLock { count += 1 } }
}

/// A switch a test flips while an engine reads it from any thread.
final class Flag: @unchecked Sendable {
    private let lock = NSLock()
    private var on: Bool
    init(_ on: Bool) { self.on = on }
    var value: Bool {
        get { lock.withLock { on } }
        set { lock.withLock { on = newValue } }
    }
}
