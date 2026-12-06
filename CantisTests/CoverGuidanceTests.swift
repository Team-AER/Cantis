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
        XCTAssertEqual(plan.concepts, ["low sun", "neon rain", "neon grid to the horizon", "neon horizon"],
                       "The subject, a lyric image, Apple Intelligence's first concept and the genre's scene")
        XCTAssertEqual(plan.subject, plan.concepts.first)
        XCTAssertTrue((2...CoverGuidance.maximumConcepts).contains(plan.concepts.count))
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
        XCTAssertEqual(plan.concepts.first, "low sun", "Image Playground drew a choir of people from this")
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
        XCTAssertTrue(CoverSpecPrompt.instructions.contains("1 to 3 words"))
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
        XCTAssertEqual(CoverGuidance.lyricLines(in: lyrics), ["neon rain on the window glass", "streetlights hum over the empty river road"],
                       "Whole lines for the language model")
        XCTAssertEqual(CoverGuidance.lyricImages(in: lyrics, limit: 2), ["neon rain", "empty river road"],
                       "Short images for Image Playground: the most visible stretch of each line")
        XCTAssertEqual(CoverGuidance.lyricImages(in: "Oh oh oh\nYeah yeah yeah"), [], "Nothing visible, nothing drawn")
        XCTAssertEqual(CoverGuidance.lyricImages(in: lyrics).count, 1)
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

        XCTAssertEqual(CoverGuidance.Genre.lofi.scene, "lamplit room")
        XCTAssertEqual(CoverGuidance.Genre.synthwave.scene, "neon horizon")
        XCTAssertEqual(CoverGuidance.Genre.orchestral.scene, "vast mountains")
        XCTAssertEqual(CoverGuidance.Genre.ambient.scene, "misty fields")
        XCTAssertEqual(CoverGuidance.Genre.rock.scene, "hard light")
        XCTAssertEqual(CoverGuidance.Genre.folk.scene, "wild meadow")
        XCTAssertEqual(CoverGuidance.Genre.folk.style, .sketch)
        XCTAssertEqual(CoverGuidance.Genre.lofi.style, .illustration)
        for genre in CoverGuidance.Genre.allCases {
            XCTAssertEqual(CoverGuidance.concise(genre.scene), genre.scene, "\(genre) scene is already a short concept")
        }
    }

    func testTheRecordCoverDirection() {
        XCTAssertEqual(CoverGuidance.recordRules.count, 7)
        let brief = CoverBrief(description: "a late drive home", tags: ["synthwave"],
                               lyrics: "Neon rain on the window glass", title: "Night Drive")
        var spec = spec
        spec.phrases = ["bold geometric light cutting through the dark", "a wordless album cover with a strong shape"]
        let plan = CoverGuidance.plan(brief: brief, spec: spec)
        for concept in plan.concepts {
            XCTAssertTrue(words(concept).isDisjoint(with: CoverGuidance.typeWords),
                          "Nothing that makes an image model letter a poster: \(concept)")
            XCTAssertFalse(concept.localizedCaseInsensitiveContains("album"))
        }
        XCTAssertFalse(plan.concepts.contains { $0.localizedCaseInsensitiveContains("Night Drive") },
                       "The title shapes the direction and the seed, but is never drawn")
    }

    func testConceptsAreShortAndDrawable() {
        XCTAssertEqual(CoverGuidance.concise("a low sun sinking over wet neon streets"), "low sun sinking")
        XCTAssertEqual(CoverGuidance.concise("rain on a dark window"), "rain on a dark window",
                       "Three things to draw is short enough; small words don't count")
        XCTAssertEqual(CoverGuidance.concise("bold geometric light cutting through the dark"), "light cutting through the dark")
        XCTAssertEqual(CoverGuidance.concise("pulsing blue light vibrant violet rings hot pink fissures"), "hot pink fissures",
                       "A run-on list keeps its last few words, never the whole line")
        XCTAssertNil(CoverGuidance.concise("a neon sign over the bar"), "Signs carry lettering")
        XCTAssertNil(CoverGuidance.concise("a monogram badge"))
        XCTAssertNil(CoverGuidance.concise("wet neon street"), "Street level is shopfronts, and shopfronts get lettered signs")
        XCTAssertEqual(CoverGuidance.concise("neon skyline"), "neon skyline", "A skyline from a distance stays")
        XCTAssertNil(CoverGuidance.concise("the singer in the rain"), "No people")
        XCTAssertNil(CoverGuidance.concise("bold graphic"), "Nothing left to draw")
        for phrase in ["a ringed planet turning in the dark", "violet haze", "storm clouds over a black monolith"] {
            let short = CoverGuidance.concise(phrase) ?? ""
            let content = words(short).subtracting(["a", "an", "the", "in", "over", "on", "of", "through"])
            XCTAssertLessThanOrEqual(content.count, CoverGuidance.maximumConceptWords, short)
        }
    }

    func testPluralsQuotesAndMoreLetteringPeopleAndSignageAreCaught() {
        for phrase in ["neon billboards", "torn banners", "faded stamps", "old flyers", "stacked magazines", "gold monograms"] {
            XCTAssertNil(CoverGuidance.concise(phrase), "Plurals carry lettering too: \(phrase)")
        }
        for phrase in ["a folded newspaper", "an open book", "flowing calligraphy", "faint handwriting",
                       "glowing numbers", "a rose tattoo"] {
            XCTAssertNil(CoverGuidance.concise(phrase), "Lettering: \(phrase)")
        }
        for phrase in ["a neon 'open' glow", "a ‘quiet’ moon", "a «calm» sea", "a „still“ lake", "rain ”here”"] {
            XCTAssertNil(CoverGuidance.concise(phrase), "Quoted words, any quote marks: \(phrase)")
        }
        XCTAssertEqual(CoverGuidance.concise("the night's last glow"), "night's last glow", "An apostrophe is not a quote")
        XCTAssertEqual(CoverConcept.sanitized(["the dancers' shadows"]), [], "but the people still are")
        for phrase in ["a lady in red", "two guys", "my mother's garden", "a ballerina", "an angel", "flowing hair",
                       "open arms", "three ladies"] {
            XCTAssertNil(CoverGuidance.concise(phrase), "People: \(phrase)")
        }
        XCTAssertEqual(CoverGuidance.concise("a dusty record player"), "dusty turntable",
                       "A record player is drawn as a turntable, never as a player")
        XCTAssertEqual(CoverConcept.sanitized(["record players spinning"]), ["turntables spinning"])
        for phrase in ["a corner cafe", "a quiet pub", "an old hotel", "a late restaurant", "humming streetlights",
                       "wet backstreets"] {
            XCTAssertNil(CoverGuidance.concise(phrase), "Signage: \(phrase)")
        }
        for phrase in ["misty fields", "storm clouds", "candy skies", "glass towers", "night rooftops"] {
            XCTAssertNotNil(CoverGuidance.concise(phrase), "Plain plurals still pass: \(phrase)")
        }
        XCTAssertEqual(CoverConcept.stem("ladies"), "lady")
        XCTAssertEqual(CoverConcept.stem("glasses"), "glass")
        XCTAssertEqual(CoverConcept.stem("glass"), "glass")
        XCTAssertEqual(CoverConcept.stem("billboards"), "billboard")
    }

    func testAtLeastTwoConceptsAlwaysRemain() {
        var hostile = spec
        hostile.subject = "a lady reading 'hello' on billboards"
        hostile.phrases = ["two guys outside a cafe", "a «stop» sign", "flowing handwriting"]
        for genre in CoverGuidance.Genre.allCases {
            let tags = genre.keywords.first.map { [$0] } ?? []
            for motif in CoverSpec.Motif.allCases {
                hostile.motif = motif
                let plan = CoverGuidance.plan(brief: CoverBrief(description: "", tags: tags,
                                                                lyrics: "A lady on the hotel stairs\nNumbers on the old cafe door"),
                                              spec: hostile)
                XCTAssertGreaterThanOrEqual(plan.concepts.count, 2, "\(genre) \(motif): \(plan.concepts)")
                for concept in plan.concepts {
                    XCTAssertFalse(CoverConcept.names(words(concept), in: CoverConcept.personStems), concept)
                    XCTAssertFalse(CoverConcept.names(words(concept), in: CoverConcept.textStems), concept)
                }
            }
        }
    }

    func testTempoWhenTheBriefSaysIt() {
        XCTAssertEqual(CoverGuidance.tempo(tags: ["124 bpm"], description: ""), .fast)
        XCTAssertEqual(CoverGuidance.tempo(tags: [], description: "a ballad at 70bpm"), .slow)
        XCTAssertNil(CoverGuidance.tempo(tags: [], description: "100 bpm"))
        XCTAssertEqual(CoverGuidance.tempo(tags: ["driving"], description: ""), .fast)
        XCTAssertEqual(CoverGuidance.tempo(tags: [], description: "slow and warm"), .slow)
        XCTAssertNil(CoverGuidance.tempo(tags: ["pop"], description: "summer"))
    }

    func testSteeringBecomesConcepts() {
        let brief = CoverBrief(description: "", tags: ["ambient"])
        let steering = CoverSteering(mood: .golden, palette: .moss, texture: .riso, nudge: "a postcard from the seaside")
        let plan = CoverGuidance.plan(brief: brief, spec: spec.applying(steering), steering: steering)
        XCTAssertEqual(plan.concepts, ["low sun", "postcard from the seaside", "golden hour", "moss and ochre"],
                       "More like…, mood and inks come straight after the subject, in the musician's words")
        XCTAssertEqual(plan.source.spec.texture, .riso, "The finish reaches Image Playground through the pressed sleeve")

        let motif = CoverSteering(motif: .sea)
        let resteered = CoverGuidance.plan(brief: brief, spec: spec.applying(motif), steering: motif)
        XCTAssertEqual(resteered.concepts.first, "calm sea", "A chosen motif becomes the focal subject")
        XCTAssertFalse(resteered.concepts.contains { $0.contains("grid") }, "and the directed picture gives way")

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
        XCTAssertEqual(Capability.route(languageModel: .unavailable(off), creatorWorks: false, playgroundAvailable: true), .unavailable(off),
                       "Every cover is art-directed first: without the language model, the musician hears why")
        XCTAssertEqual(Capability.route(languageModel: .unavailable(off), creatorWorks: true, playgroundAvailable: true), .unavailable(off))
        XCTAssertEqual(Capability.route(languageModel: .available, creatorWorks: false, playgroundAvailable: false),
                       .unavailable(IntelligenceIssue(.imagesUnavailable)), "No image generation: no covers, and no stand-in")
        XCTAssertEqual(Capability.route(languageModel: .unavailable(off), creatorWorks: false, playgroundAvailable: false), .unavailable(off))

        XCTAssertEqual(Capability.automatic.route, .generated)
        XCTAssertEqual(Capability.playground.route, .playground)
        XCTAssertNil(Capability.unknown.route)
        XCTAssertFalse(Capability.unavailable(off).canMake)
        XCTAssertEqual(Capability.unavailable(off).issue, off)
        XCTAssertTrue(Capability.automatic.drawsUnattended)
        XCTAssertFalse(Capability.playground.drawsUnattended, "Image Playground's view controller can't run unattended")
    }

    func testUnavailableCoversSayWhatToDo() {
        #if os(macOS)
        XCTAssertEqual(IntelligenceIssue(.appleIntelligenceOff).coverLine, "Turn on Apple Intelligence in System Settings to draw covers.")
        XCTAssertEqual(IntelligenceIssue(.appleIntelligenceOff).settingsURL?.scheme, "x-apple.systempreferences")
        #endif
        XCTAssertNil(IntelligenceIssue(.modelNotReady).settingsURL, "A model still downloading needs nothing from the musician")
        XCTAssertTrue(IntelligenceIssue(.modelNotReady).mayClearUp)
        XCTAssertTrue(IntelligenceIssue(.imagesUnavailable).mayClearUp)
        XCTAssertFalse(IntelligenceIssue(.appleIntelligenceOff).mayClearUp)
        XCTAssertTrue(IntelligenceIssue(.imagesUnavailable).coverLine.contains("Screen Time"),
                      "Image Playground's absence may be lasting, so it isn't promised to clear up")
        XCTAssertTrue(IntelligenceIssue(.tooLong).forCovers.recovery?.contains("Compose") == true)
        XCTAssertTrue(IntelligenceIssue(.unsupportedLanguage).forCovers.recovery?.contains("Compose") == true)
        XCTAssertNil(IntelligenceIssue(.refusal).settingsURL, "Only what Settings can fix goes there")
        XCTAssertNil(IntelligenceIssue(.deviceNotEligible).settingsURL)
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
        XCTAssertFalse(CoverControl.offered(for: .playground).contains(.useCover), "Image Playground's Done uses the cover")
        XCTAssertFalse(CoverControl.offered(for: .playground).contains(.tryAgain),
                       "Image Playground draws more images itself; steering is what starts it again")
        XCTAssertTrue(CoverControl.offered(for: .playground).contains(.studioPrint))
        XCTAssertEqual(CoverControl.offered(for: .treating), [.useCover])
        for capability in [CoverArtist.Capability.automatic, .playground] {
            guard let route = capability.route else { return XCTFail("\(capability) makes covers") }
            let controls = CoverControl.offered(for: route)
            XCTAssertTrue(controls.contains(.mood) && controls.contains(.moreLike), "\(capability) can be steered")
            XCTAssertTrue(controls.contains(.useCover) || route == .playground, "\(capability) has a way to use a cover")
        }
    }
}
