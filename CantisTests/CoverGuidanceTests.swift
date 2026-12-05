import XCTest
@testable import Cantis

/// The guidance Cantis gives Apple Intelligence's image generation, the capability routing and the desk's controls.
/// No model is called: the guidance is plain code, and the routes are exercised with canned capabilities.
final class CoverGuidanceTests: XCTestCase {
    private let spec = CoverSpec(motif: .sun, composition: .horizon, palette: .neonDusk, texture: .grain, mood: .nocturnal,
                                 subject: "a low sun over a neon grid", caption: "a low sun sinking into a neon grid",
                                 phrases: ["a neon grid to the horizon", "violet haze", "a lone palm tree"])

    private func words(_ text: String) -> Set<String> {
        Set(text.lowercased().split(whereSeparator: { !$0.isLetter }).map(String.init))
    }

    // MARK: Inputs

    func testGuidanceIsBuiltFromTheLyricsTagsAndTitle() {
        let brief = CoverBrief(description: "a late drive home", tags: ["synthwave", "driving"],
                               lyrics: "[verse]\nI keep your echo in my coat\nNeon rain on the window glass\n[chorus]\nWe run where the wires glow",
                               title: "Night Drive")
        let plan = CoverGuidance.plan(brief: brief, spec: spec)
        XCTAssertEqual(plan.concepts.first, "a low sun over a neon grid", "The focal subject leads")
        XCTAssertEqual(plan.subject, plan.concepts.first)
        XCTAssertTrue(plan.concepts.contains("neon rain on the window glass"), "A vivid lyric line becomes a concept")
        XCTAssertTrue(plan.concepts.contains("a neon grid to the horizon"), "Apple Intelligence's concepts come next")
        XCTAssertTrue(plan.concepts.contains(CoverGuidance.Genre.synthwave.scene), "The genre's scene")
        XCTAssertEqual(plan.concepts.last, CoverGuidance.recordCover, "How records look closes the list")
        XCTAssertLessThanOrEqual(plan.concepts.count, CoverGuidance.maximumConcepts)
        XCTAssertEqual(Set(plan.concepts.map { $0.lowercased() }).count, plan.concepts.count, "No repeats")
        XCTAssertEqual(plan.caption, spec.caption, "The desk's caption is the concept phrase")
        XCTAssertEqual(plan.genre, .synthwave)
        for concept in plan.concepts {
            XCTAssertTrue(words(concept).isDisjoint(with: CoverConcept.personWords), "No people: \(concept)")
            XCTAssertTrue(words(concept).isDisjoint(with: CoverConcept.textWords), "No lettering: \(concept)")
        }
        XCTAssertFalse(plan.concepts.contains { $0.localizedCaseInsensitiveContains("Night Drive") },
                       "The title shapes the direction and the seed, but is never drawn")
    }

    func testASubjectThatWouldDrawPeopleGivesWayToTheMotif() {
        var choir = spec
        choir.subject = "cinematic strings choir"
        let plan = CoverGuidance.plan(brief: CoverBrief(description: "", tags: ["orchestral"]), spec: choir)
        XCTAssertEqual(plan.concepts.first, CoverSpec.Motif.sun.subject, "Image Playground drew a choir of people from this")
        XCTAssertFalse(plan.concepts.contains { $0.contains("choir") })
    }

    func testTheArtDirectionPromptCarriesEveryInput() {
        let brief = CoverBrief(description: "slow piano at 70 bpm", tags: ["lofi"],
                               lyrics: "Rain draws maps along the glass\nThe kettle sings", title: "Sunday", sound: "Velvet tape · v2")
        let prompt = CoverSpecPrompt.make(brief, steering: CoverSteering(mood: .hushed))
        XCTAssertTrue(prompt.contains("Title: Sunday"))
        XCTAssertTrue(prompt.contains("Style: lofi"))
        XCTAssertTrue(prompt.contains("Tempo: slow and unhurried"))
        XCTAssertTrue(prompt.contains("Velvet tape · v2"), "The personal sound colours the mood")
        XCTAssertTrue(prompt.contains("Vivid images in the lyrics: rain draws maps along the glass"))
        XCTAssertTrue(prompt.contains("mood hushed"))
        XCTAssertTrue(CoverSpecPrompt.instructions.contains("concrete visual concepts"))
    }

    func testLyricImagesPickVisibleThingsAndNobody() {
        let lyrics = """
            [verse]
            I love you baby
            She walks into the light
            Neon rain on the window glass
            Neon rain on the window glass
            The moon
            [chorus]
            Streetlights hum over the empty river road
            """
        let images = CoverGuidance.lyricImages(in: lyrics)
        XCTAssertEqual(images, ["neon rain on the window glass", "streetlights hum over the empty river road"])
        XCTAssertEqual(CoverGuidance.lyricImages(in: "Oh oh oh\nYeah yeah yeah"), [], "Nothing visible, nothing drawn")
        XCTAssertEqual(CoverGuidance.lyricImages(in: lyrics, limit: 1).count, 1)
    }

    // MARK: Genre defaults

    func testGenreDefaults() {
        func genre(_ tags: [String], _ description: String = "") -> CoverGuidance.Genre {
            CoverGuidance.genre(tags: tags, description: description)
        }
        XCTAssertEqual(genre(["lofi", "jazz"]), .lofi, "Tags in order")
        XCTAssertEqual(genre(["Lo-Fi"]), .lofi, "Spelled any way")
        XCTAssertEqual(genre(["dark synthwave"]), .synthwave)
        XCTAssertEqual(genre(["cinematic"]), .orchestral)
        XCTAssertEqual(genre(["ambient"]), .ambient)
        XCTAssertEqual(genre(["punk"]), .rock)
        XCTAssertEqual(genre(["acoustic"]), .folk)
        XCTAssertEqual(genre(["hip-hop"]), .hipHop)
        XCTAssertEqual(genre([], "a dusty jazz club"), .jazz, "Words in the brief count too")
        XCTAssertEqual(genre([], "something new"), .open)

        XCTAssertTrue(CoverGuidance.Genre.lofi.scene.contains("warm, grainy, intimate"))
        XCTAssertTrue(CoverGuidance.Genre.synthwave.scene.contains("neon horizon"))
        XCTAssertTrue(CoverGuidance.Genre.orchestral.scene.contains("vast, dramatic"))
        XCTAssertTrue(CoverGuidance.Genre.ambient.scene.contains("soft open fields"))
        XCTAssertTrue(CoverGuidance.Genre.rock.scene.contains("raw, high-contrast"))
        XCTAssertTrue(CoverGuidance.Genre.folk.scene.contains("natural, textural"))
        XCTAssertEqual(CoverGuidance.Genre.folk.style, .sketch)
        XCTAssertEqual(CoverGuidance.Genre.lofi.style, .illustration)
        for genre in CoverGuidance.Genre.allCases {
            XCTAssertFalse(CoverConcept.sanitized([genre.scene]).isEmpty, "\(genre) scene survives the sanitizer")
        }
    }

    func testTheRecordCoverDirection() {
        let direction = words(CoverGuidance.recordCover)
        XCTAssertTrue(direction.isSuperset(of: ["wordless", "full", "bleed", "bold", "focal", "subject", "thumbnail", "limited", "palette", "negative", "space"]))
        XCTAssertTrue(direction.isDisjoint(with: CoverConcept.personWords))
        XCTAssertTrue(direction.isDisjoint(with: CoverConcept.textWords), "Positive phrasing: nothing names lettering to avoid")
        XCTAssertEqual(CoverGuidance.recordRules.count, 7)
    }

    func testTempoWhenTheBriefSaysIt() {
        XCTAssertEqual(CoverGuidance.tempo(tags: ["124 bpm"], description: ""), .fast)
        XCTAssertEqual(CoverGuidance.tempo(tags: [], description: "a ballad at 70bpm"), .slow)
        XCTAssertNil(CoverGuidance.tempo(tags: [], description: "100 bpm"))
        XCTAssertEqual(CoverGuidance.tempo(tags: ["driving"], description: ""), .fast)
        XCTAssertEqual(CoverGuidance.tempo(tags: [], description: "slow and warm"), .slow)
        XCTAssertNil(CoverGuidance.tempo(tags: ["pop"], description: "summer"))
        let plan = CoverGuidance.plan(brief: CoverBrief(description: "fast", tags: []), spec: spec)
        XCTAssertTrue(plan.concepts.contains(CoverGuidance.Tempo.fast.concept))
    }

    func testSteeringBecomesConcepts() {
        let brief = CoverBrief(description: "", tags: ["ambient"])
        let steering = CoverSteering(mood: .golden, palette: .moss, texture: .riso, nudge: "a postcard from the seaside")
        let plan = CoverGuidance.plan(brief: brief, spec: spec.applying(steering), steering: steering)
        XCTAssertTrue(plan.concepts.contains(CoverGuidance.concept(for: CoverSpec.Mood.golden)))
        XCTAssertTrue(plan.concepts.contains(CoverGuidance.concept(for: CoverPalette.moss)))
        XCTAssertTrue(plan.concepts.contains(CoverGuidance.concept(for: CoverSpec.Texture.riso)))
        XCTAssertTrue(plan.concepts.contains("a postcard from the seaside"), "More like… reaches Image Playground in the musician's words")

        let motif = CoverSteering(motif: .sea)
        let resteered = CoverGuidance.plan(brief: brief, spec: spec.applying(motif), steering: motif)
        XCTAssertEqual(resteered.concepts.first, CoverSpec.Motif.sea.subject, "A chosen motif becomes the focal subject")
        XCTAssertFalse(resteered.concepts.contains("a neon grid to the horizon"), "and the directed picture gives way")

        let person = CoverSteering(nudge: "a portrait of the singer")
        XCTAssertFalse(CoverGuidance.plan(brief: brief, spec: spec, steering: person).concepts.contains { $0.contains("singer") })
    }

    // MARK: Routing

    func testCapabilityRouting() {
        typealias Capability = CoverArtist.Capability
        let off = IntelligenceIssue(.appleIntelligenceOff)
        XCTAssertEqual(Capability.route(languageModel: .available, creatorWorks: true, playgroundAvailable: true), .automatic)
        XCTAssertEqual(Capability.route(languageModel: .available, creatorWorks: false, playgroundAvailable: true), .playground,
                       "ImageCreator notSupported but the view controller available: the 27 releases")
        XCTAssertEqual(Capability.route(languageModel: .unavailable(off), creatorWorks: false, playgroundAvailable: true), .playground,
                       "Image generation works without the language model; the guidance comes from the take")
        XCTAssertEqual(Capability.route(languageModel: .available, creatorWorks: false, playgroundAvailable: false), .pressed)
        XCTAssertEqual(Capability.route(languageModel: .unavailable(off), creatorWorks: false, playgroundAvailable: false), .unavailable(off))

        XCTAssertEqual(Capability.automatic.route, .generated)
        XCTAssertEqual(Capability.playground.route, .playground)
        XCTAssertEqual(Capability.pressed.route, .pressed)
        XCTAssertNil(Capability.unknown.route)
        XCTAssertFalse(Capability.unavailable(off).canMake)
        XCTAssertEqual(Capability.automatic.unattendedRoute, .generated)
        XCTAssertEqual(Capability.playground.unattendedRoute, .pressed, "Image Playground's view controller can't run unattended")
        XCTAssertEqual(Capability.pressed.unattendedRoute, .pressed)
    }

    // MARK: Seeds and the source sleeve

    func testSourceSleeveSelection() {
        let brief = CoverBrief(description: "a late drive home", tags: ["synthwave"], title: "Night Drive")
        let first = CoverGuidance.source(for: spec, brief: brief, round: 0)
        XCTAssertEqual(first.seed, CoverArtist.seed(for: brief, round: 0), "Seeds follow the take")
        XCTAssertEqual(first.variant, 0)
        XCTAssertEqual(first, CoverGuidance.source(for: spec, brief: brief, round: 0), "Reproducible")
        let again = CoverGuidance.source(for: spec, brief: brief, round: 1)
        XCTAssertNotEqual(again.seed, first.seed, "Try again starts from a fresh sleeve")
        XCTAssertEqual(again.variant, 1, "in a new composition")
        XCTAssertEqual(CoverGuidance.source(for: spec, brief: brief, round: UInt64(CoverPress.variants)).variant, 0)
        var other = brief
        other.title = "Morning Drive"
        XCTAssertNotEqual(CoverGuidance.source(for: spec, brief: other, round: 0).seed, first.seed, "Each take its own")

        let steered = spec.applying(CoverSteering(palette: .emberGlow))
        XCTAssertEqual(CoverGuidance.plan(brief: brief, spec: steered).source.spec.palette, .emberGlow,
                       "The sleeve is pressed in the musician's inks")
        XCTAssertEqual(CoverGuidance.plan(brief: brief, spec: spec, round: 2).source.variant, 2)
        XCTAssertNotNil(CoverPress.render(first.spec, seed: first.seed, variant: first.variant), "The press can print it")
    }

    // MARK: Controls

    func testNoDeadControlsPerRoute() {
        XCTAssertEqual(CoverControl.offered(for: .generated), [.mood, .inks, .motif, .finish, .studioPrint, .moreLike, .tryAgain, .useCover])
        XCTAssertFalse(CoverControl.offered(for: .generated).contains(.remix), "Remix varies a pressing; there is none")
        XCTAssertFalse(CoverControl.offered(for: .playground).contains(.useCover), "Image Playground's Done uses the cover")
        XCTAssertFalse(CoverControl.offered(for: .playground).contains(.remix))
        XCTAssertTrue(CoverControl.offered(for: .playground).contains(.studioPrint))
        XCTAssertFalse(CoverControl.offered(for: .pressed).contains(.studioPrint), "A pressing is already a print")
        XCTAssertTrue(CoverControl.offered(for: .pressed).contains(.remix))
        XCTAssertEqual(CoverControl.offered(for: .treating), [.useCover])
        for capability in [CoverArtist.Capability.automatic, .playground, .pressed] {
            guard let route = capability.route else { return XCTFail("\(capability) makes covers") }
            let controls = CoverControl.offered(for: route)
            XCTAssertTrue(controls.contains(.mood) && controls.contains(.moreLike), "\(capability) can be steered")
            XCTAssertTrue(controls.contains(.useCover) || route == .playground, "\(capability) has a way to use a cover")
        }
    }
}
