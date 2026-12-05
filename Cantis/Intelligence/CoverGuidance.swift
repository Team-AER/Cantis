import Foundation

/// How Cantis guides Apple Intelligence's image generation toward a record cover. Shared by the Mac and iPhone/iPad
/// apps, and kept free of any framework call so every rule here can be tested and tuned in one place.
///
/// A cover's guidance is built in layers, most specific first:
///
/// 1. **The take.** Its title, brief, style tags, tempo (when the brief or tags say it), lyrics and personal sound go to
///    Foundation Models (`CoverSpecPrompt`), which answers with a focal subject and a few concrete visual concepts
///    (`CoverSpec.subject` and `.phrases`). Lyrics are a first-class input: a vivid line or two becomes a concept even
///    when the language model can't answer (`lyricImages(in:)`).
/// 2. **The musician's steering.** Mood, inks, motif, finish and "more like…" (`CoverSteering`) become concepts of
///    their own, so they reach Image Playground as words as well as reaching the press as inks. They are placed
///    right after the subject, so they are never the ones cut when the list is full.
/// 3. **The genre.** Each style family has a default scene (`Genre.scene`): lo-fi is warm, grainy and intimate,
///    synthwave a neon horizon, orchestral vast and dramatic, ambient soft fields, rock high-contrast and raw, folk
///    natural and textural.
/// 4. **How records look.** `recordCover` is the default art direction every cover gets: a square, full-bleed
///    composition with one bold focal subject, a silhouette that reads at thumbnail size, a limited palette with room
///    for contrast, generous negative space and no lettering or borders. It is phrased positively ("wordless",
///    "full-bleed") because image models tend to draw what a negative names.
///
/// Every concept is passed through `CoverConcept.sanitized(_:)`, so nothing asks for lettering or people. Image
/// Playground draws people only from a chosen identity, and Cantis turns personalization off as well.
enum CoverGuidance {
    // MARK: The record-cover layer

    /// The default art direction for any record cover, as one concept. Tune here.
    static let recordCover = "a wordless full-bleed album cover with one bold focal subject, a strong simple shape that reads at thumbnail size, a limited palette and open negative space"

    /// The rules `recordCover` carries, one per line, for documentation and tests.
    static let recordRules = [
        "square album-cover composition",
        "one bold focal subject",
        "strong silhouette readable at thumbnail size",
        "limited palette with room for contrast",
        "no typography, frames or borders",
        "generous negative space",
        "genre-appropriate mood",
    ]

    /// The most concepts one cover sends. Image Playground shows them as one line above the image, so a few strong
    /// ones read better than many.
    static let maximumConcepts = 8

    // MARK: Genre defaults

    /// A style family with its default scene. Tags are matched first, then words in the brief.
    enum Genre: String, CaseIterable, Sendable {
        case lofi, synthwave, ambient, orchestral, classical, rock, folk, hipHop, jazz, electronic, pop, open

        /// Words that name the family, in tags or the brief. Compared after lowercasing and removing hyphens and
        /// spaces, so "lo-fi" and "Lo Fi" both read as lofi.
        var keywords: Set<String> {
            switch self {
            case .lofi: ["lofi", "chillhop", "bedroom", "tape", "cassette"]
            case .synthwave: ["synthwave", "retrowave", "outrun", "vaporwave", "neon", "80s"]
            case .ambient: ["ambient", "drone", "meditative", "pad", "pads", "newage", "soundscape"]
            case .orchestral: ["orchestral", "cinematic", "epic", "score", "strings", "choir", "soundtrack", "trailer"]
            case .classical: ["classical", "piano", "chamber", "baroque", "sonata", "nocturne"]
            case .rock: ["rock", "metal", "punk", "grunge", "guitar", "garage", "hardcore", "postpunk"]
            case .folk: ["folk", "acoustic", "country", "americana", "bluegrass", "singersongwriter"]
            case .hipHop: ["hiphop", "rap", "trap", "boombap", "rnb", "r&b", "soul", "drill"]
            case .jazz: ["jazz", "swing", "bebop", "bossa", "bossanova", "blues"]
            case .electronic: ["electronic", "techno", "house", "edm", "trance", "dance", "synth", "dubstep", "dnb", "idm"]
            case .pop: ["pop", "dreampop", "kpop", "indiepop", "shoegaze", "disco"]
            case .open: []
            }
        }

        /// The genre's default scene, as a concept.
        var scene: String {
            switch self {
            case .lofi: "a warm, grainy, intimate scene in lamp light"
            case .synthwave: "a neon horizon under a low sun"
            case .ambient: "soft open fields of colour fading into mist"
            case .orchestral: "a vast, dramatic landscape under towering sky"
            case .classical: "an elegant, still scene in moonlight"
            case .rock: "a raw, high-contrast scene in hard light"
            case .folk: "a natural, textural landscape of wood, grass and weather"
            case .hipHop: "a city at night seen from the rooftops"
            case .jazz: "a smoky late-night scene in low amber light"
            case .electronic: "bold geometric light cutting through the dark"
            case .pop: "a bright, playful scene in saturated colour"
            case .open: "an evocative, atmospheric scene in soft cinematic light"
            }
        }

        /// The Image Playground style that suits the genre best. The musician can still change it in Image
        /// Playground's own controls.
        var style: CoverImageStyle {
            switch self {
            case .folk, .classical: .sketch
            case .pop: .animation
            default: .illustration
            }
        }

        /// The studio inks a sleeve in this genre starts from, where nothing else chose.
        var palette: CoverPalette {
            switch self {
            case .lofi: .tide
            case .synthwave: .neonDusk
            case .ambient: .haze
            case .orchestral: .emberGlow
            case .classical: .paperInk
            case .rock: .rust
            case .folk: .moss
            case .hipHop, .electronic: .cobaltNight
            case .jazz: .emberGlow
            case .pop: .haze
            case .open: .paperInk
            }
        }
    }

    /// The genre a take reads as: its tags first, in their order, then the words of its brief.
    static func genre(tags: [String], description: String) -> Genre {
        let families = Genre.allCases.filter { $0 != .open }
        let tagWords = tags.map(normalized)
        for tag in tagWords {
            if let family = families.first(where: { $0.keywords.contains(tag) }) { return family }
        }
        // A tag such as "dark synthwave" still names its family.
        for tag in tagWords {
            if let family = families.first(where: { family in family.keywords.contains { tag.contains($0) && $0.count > 3 } }) {
                return family
            }
        }
        let words = description.lowercased().split(whereSeparator: { !$0.isLetter && $0 != "&" }).map { normalized(String($0)) }
        for family in families where words.contains(where: family.keywords.contains) { return family }
        return .open
    }

    private static func normalized(_ word: String) -> String {
        word.lowercased().filter { !$0.isWhitespace && $0 != "-" && $0 != "_" }
    }

    // MARK: Tempo

    /// How a take moves, when its brief or tags say so.
    enum Tempo: Equatable, Sendable {
        case slow, fast

        var concept: String {
            switch self {
            case .slow: "a feeling of stillness and slow drift"
            case .fast: "a feeling of speed and motion"
            }
        }
    }

    /// The tempo a brief or its tags give: a BPM ("124 bpm") or a word such as "slow" or "driving". Nil when they
    /// don't say.
    static func tempo(tags: [String], description: String) -> Tempo? {
        let text = (tags + [description]).joined(separator: " ").lowercased()
        if let match = text.firstMatch(of: /(\d{2,3})\s*bpm/), let bpm = Int(match.1) {
            if bpm >= 118 { return .fast }
            if bpm <= 85 { return .slow }
            return nil
        }
        let words = Set(text.split(whereSeparator: { !$0.isLetter }).map(String.init))
        if !words.isDisjoint(with: ["fast", "driving", "upbeat", "frantic", "energetic", "uptempo", "racing", "pounding"]) { return .fast }
        if !words.isDisjoint(with: ["slow", "ballad", "downtempo", "lullaby", "calm", "gentle", "drifting", "unhurried"]) { return .slow }
        return nil
    }

    // MARK: Lyrics

    /// Words that make a lyric line worth drawing: things, places, weather and light.
    static let visualWords: Set<String> = [
        "rain", "sun", "moon", "star", "stars", "sky", "sea", "ocean", "river", "city", "street", "streets", "neon", "light",
        "lights", "fire", "flame", "glass", "window", "snow", "storm", "cloud", "clouds", "night", "dawn", "dusk", "road",
        "highway", "mountain", "mountains", "valley", "forest", "tree", "trees", "garden", "flower", "flowers", "bloom",
        "wave", "waves", "shore", "desert", "smoke", "mirror", "candle", "lamp", "train", "car", "bridge", "tower", "field",
        "fields", "wind", "ice", "gold", "silver", "shadow", "shadows", "ember", "embers", "stone", "lake", "harbor",
        "harbour", "lighthouse", "rooftop", "rooftops", "avenue", "satellite", "planet", "horizon", "sunset", "sunrise",
    ]

    /// Up to `limit` vivid lines from the lyrics, cleaned into concepts: lines of three to nine words that name
    /// something visible and nobody in particular, the most visual first. Section tags and repeats are skipped.
    static func lyricImages(in lyrics: String, limit: Int = 2) -> [String] {
        var scored: [(score: Int, order: Int, line: String)] = []
        var seen: Set<String> = []
        for (order, raw) in LyricSheet(parsing: lyrics).sections.flatMap(\.lines).enumerated() {
            let line = raw.trimmingCharacters(in: .whitespacesAndNewlines.union(.punctuationCharacters))
            let key = line.lowercased()
            guard seen.insert(key).inserted else { continue }
            let words = key.split(whereSeparator: { !$0.isLetter && $0 != "'" && $0 != "’" }).map(String.init)
            guard (3...9).contains(words.count) else { continue }
            let score = words.filter(visualWords.contains).count
            guard score > 0, let clean = CoverConcept.sanitized([line]).first else { continue }
            scored.append((score, order, clean.prefix(1).lowercased() + clean.dropFirst()))
        }
        return scored.sorted { $0.score != $1.score ? $0.score > $1.score : $0.order < $1.order }
            .prefix(limit).map(\.line)
    }

    // MARK: Steering

    static func concept(for mood: CoverSpec.Mood) -> String {
        switch mood {
        case .nocturnal: "deep nocturnal blue light"
        case .golden: "warm golden-hour light"
        case .bright: "bright, clear daylight"
        case .hushed: "hushed, muted light"
        case .stormy: "a stormy, dramatic sky"
        case .dreamy: "a dreamy soft haze"
        }
    }

    static func concept(for palette: CoverPalette) -> String {
        switch palette {
        case .cobaltNight: "cobalt blue and hot pink on black"
        case .neonDusk: "violet and hot pink dusk colours"
        case .paperInk: "black ink on cream paper"
        case .emberGlow: "ember orange and gold against night blue"
        case .tide: "deep sea blues and pale mist"
        case .moss: "moss green and ochre on sand"
        case .haze: "pale mist and blush pink"
        case .rust: "rust red, sand and charcoal"
        }
    }

    static func concept(for texture: CoverSpec.Texture) -> String {
        switch texture {
        case .halftone: "printed halftone dot texture"
        case .grain: "fine film grain"
        case .riso: "two-ink risograph print texture"
        case .clean: "clean flat colour"
        }
    }

    // MARK: The plan

    /// Everything Image Playground is given for one cover, and what the desk says about it.
    struct Plan: Equatable, Sendable {
        /// The focal subject: the first concept.
        var subject: String
        /// The text concepts, focal subject first and the record-cover direction last.
        var concepts: [String]
        /// The concept phrase the desk shows in its serif italic caption.
        var caption: String
        var genre: Genre
        var style: CoverImageStyle
        /// The pressed sleeve that seeds Image Playground's composition (`sourceImage`).
        var source: Source
    }

    /// The Cantis sleeve Image Playground starts from: a pressing of the cover's art direction in the studio's inks.
    /// Image Playground keeps a source image's composition and colours and redraws it from the concepts, so a pressed
    /// sleeve gives it a record cover's layout to begin with. The take's current cover is not used: a photo or an
    /// earlier generation would anchor every new cover to the old one.
    struct Source: Equatable, Sendable {
        var spec: CoverSpec
        var seed: UInt64
        var variant: Int
    }

    /// The source sleeve for `spec`: its seed follows the take, and each Try again moves both the seed and the
    /// press's composition variant, so a fresh round starts from a fresh layout.
    static func source(for spec: CoverSpec, brief: CoverBrief?, round: UInt64) -> Source {
        Source(spec: spec, seed: CoverArtist.seed(for: brief, round: round), variant: Int(round % UInt64(CoverPress.variants)))
    }

    /// The plan for a take: the art direction (already steered), the take's own words and the musician's steering,
    /// layered over the genre's scene and the record-cover direction.
    static func plan(brief: CoverBrief, spec: CoverSpec, steering: CoverSteering = .none, round: UInt64 = 0) -> Plan {
        let genre = genre(tags: brief.tags, description: brief.description)
        // The subject leads, so it passes the same sanitizer as every other concept; one that would draw people or
        // lettering gives way to the motif's own subject.
        let subject = CoverConcept.sanitized([spec.subject]).first ?? spec.motif.subject
        var concepts: [String] = [subject]
        func add(_ phrase: String?) {
            guard let phrase, let clean = CoverConcept.sanitized([phrase]).first,
                  !concepts.contains(where: { $0.caseInsensitiveCompare(clean) == .orderedSame }) else { return }
            concepts.append(clean)
        }
        // The musician's own words and chips come first after the subject, so they survive when the list is full.
        add(steering.trimmedNudge.isEmpty ? nil : String(steering.trimmedNudge.prefix(70)))
        if steering.mood != nil { add(concept(for: spec.mood)) }
        if steering.palette != nil { add(concept(for: spec.palette)) }
        if steering.texture != nil { add(concept(for: spec.texture)) }
        // Then the take: a vivid lyric line, Apple Intelligence's concepts and the genre's scene. A chosen motif
        // replaces the directed picture, so the directed phrases that described it give way.
        add(lyricImages(in: brief.lyrics, limit: 1).first)
        let motifSteered = steering.motif != nil && spec.subject == spec.motif.subject
        if !motifSteered { spec.phrases.prefix(2).forEach(add) }
        add(genre.scene)
        // Then what nobody chose by hand: the tempo, and the direction's light, inks and finish.
        if let tempo = tempo(tags: brief.tags, description: brief.description) { add(tempo.concept) }
        add(concept(for: spec.mood))
        add(concept(for: spec.palette))
        add(concept(for: spec.texture))
        // The record-cover direction always closes the list, even when the take's own concepts fill it.
        let room = maximumConcepts - 1
        if concepts.count > room { concepts = Array(concepts.prefix(room)) }
        concepts.append(recordCover)
        let caption = spec.caption.isEmpty ? subject : spec.caption
        return Plan(subject: subject, concepts: concepts, caption: caption, genre: genre, style: genre.style,
                    source: source(for: spec, brief: brief, round: round))
    }
}

/// The Image Playground styles a cover may use, named apart from the framework so the guidance stays testable.
enum CoverImageStyle: String, CaseIterable, Sendable {
    case illustration, animation, sketch
}

/// A control the cover desk can show. Each one is offered only where it changes what the musician gets.
enum CoverControl: String, CaseIterable, Sendable {
    case mood, inks, motif, finish
    /// The press's ink treatment over a generated image. Off by default.
    case studioPrint
    case moreLike
    case tryAgain
    /// Keep a pressed candidate's composition and vary it. Pressed covers only.
    case remix
    /// Cantis's own Use cover button. Image Playground has its own Done, which uses the cover, so the embedded path
    /// has none.
    case useCover

    /// What the desk offers on each route.
    static func offered(for route: CoverArtist.Route) -> [CoverControl] {
        switch route {
        case .generated: [.mood, .inks, .motif, .finish, .studioPrint, .moreLike, .tryAgain, .useCover]
        case .playground: [.mood, .inks, .motif, .finish, .studioPrint, .moreLike, .tryAgain]
        case .pressed: [.mood, .inks, .motif, .finish, .moreLike, .tryAgain, .remix, .useCover]
        // An image of the musician's own is offered plain and in a few inks: there is nothing to steer.
        case .treating: [.useCover]
        }
    }
}
