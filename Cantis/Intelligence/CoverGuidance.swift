import Foundation

/// How Cantis guides Apple Intelligence's image generation toward a record cover. Shared by the Mac and iPhone/iPad
/// apps, and kept free of any framework call so every rule here can be tested and tuned in one place.
///
/// Image Playground shows the concepts it is given as one line above the image, and an image model reads a long list
/// of long phrases as a poster brief: it starts drawing type. So a cover gets **two to four concepts of one to three
/// words each** (`concise(_:)`), chosen in layers, most specific first:
///
/// 1. **The take.** Its title, brief, style tags, tempo, lyrics and personal sound go to Foundation Models
///    (`CoverSpecPrompt`), which answers with a focal subject and a few concrete visual concepts (`CoverSpec.subject`
///    and `.phrases`). Lyrics are a first-class input: a vivid image from them becomes a concept even when the
///    language model can't answer (`lyricImages(in:)`).
/// 2. **The musician's steering.** "More like…", mood and inks become concepts placed right after the subject, so
///    they are never the ones cut. Motif and finish change the pressed source sleeve instead.
/// 3. **The genre.** Each style family has a short default scene (`Genre.scene`): lo-fi a lamplit room, synthwave a
///    neon horizon, orchestral vast mountains, ambient misty fields, rock hard light, folk a wild meadow.
/// 4. **How records look.** The record-cover direction (`recordRules`) is carried by everything except words: the
///    source image is a Cantis pressing (one focal subject, open negative space, a few inks, square and full-bleed),
///    the subject always leads, the size is square and personalization is off. It is never written out as a concept:
///    naming "album cover", "poster", "bold" or "graphic" is what makes an image model draw a title or an initial.
///
/// Every concept is passed through `CoverConcept.sanitized(_:)`, `typeWords` and `signageWords`, so nothing asks
/// for lettering, type, signs or people.
enum CoverGuidance {
    // MARK: The record-cover layer

    /// How a record cover looks, and how Cantis gets there without saying so to the image model.
    static let recordRules = [
        "square album-cover composition: a square size and a square pressed source",
        "one focal subject: the subject is always the first concept",
        "strong silhouette readable at thumbnail size: the pressed source's one large shape",
        "limited palette with room for contrast: the source's few inks and at most one colour concept",
        "no typography, frames or borders: no type-suggesting words reach the image model",
        "generous negative space: the source's open ground",
        "genre-appropriate mood: the genre's scene",
    ]

    /// The most concepts one cover sends. Image Playground shows them as one line above the image, and fewer, shorter
    /// concepts keep it from drawing type.
    static let maximumConcepts = 4
    /// The most content words (not counting articles and prepositions) one concept may have.
    static let maximumConceptWords = 3

    /// Words that steer an image model toward type, posters, logos or badges even when no lettering is named. A
    /// concept loses these words, plural or singular (`CoverConcept.stem(_:)`); phrases that name lettering outright are dropped by `CoverConcept.sanitized(_:)`.
    static let typeWords: Set<String> = [
        "bold", "geometric", "graphic", "graphics", "poster", "posters", "print", "printed", "halftone", "risograph",
        "riso", "typographic", "album", "cover", "covers", "record", "records", "sleeve", "sleeves", "vinyl", "artwork",
        "design", "minimalist", "iconic", "emblematic", "retro", "vintage", "illustration", "flat", "vector",
    ]

    /// Words that put the picture at street level among shopfronts, where an image model hangs signs and lettering
    /// (on macOS 27.2, "wet neon street" drew lettered neon signs in two of three tries). A concept naming one is
    /// dropped, plural or singular; a skyline, rooftops or a road seen from a distance stay.
    static let signageWords: Set<String> = [
        "street", "streets", "avenue", "avenues", "alley", "alleys", "alleyway", "downtown", "boulevard", "storefront",
        "storefronts", "shop", "shops", "shopfront", "store", "stores", "bar", "bars", "diner", "motel", "arcade",
        "casino", "cinema", "theatre", "theater", "marquee", "market", "station", "subway", "mall",
        "backstreet", "sidestreet", "streetlight", "streetlamp", "sidewalk", "pavement", "crosswalk", "cafe", "café",
        "coffeehouse", "bistro", "bakery", "restaurant", "pub", "tavern", "saloon", "inn", "hotel", "hostel", "club",
        "nightclub", "kiosk", "laundromat", "pharmacy", "bodega", "parlor", "parlour", "boutique", "pawnshop",
    ]

    private static let typeStems = Set(typeWords.map(CoverConcept.stem))
    private static let signageStems = Set(signageWords.map(CoverConcept.stem))

    private static let articles: Set<String> = ["a", "an", "the", "my", "your", "our", "their", "its", "this", "that"]
    private static let linkWords: Set<String> = [
        "over", "on", "in", "under", "through", "of", "across", "into", "beneath", "above", "with", "against", "from",
        "at", "by", "and", "to", "along", "past", "behind", "below", "around", "toward", "towards", "between", "after",
        "before", "inside", "near", "upon", "onto", "like", "as", "while", "for", "where", "when", "is", "are", "was",
    ]

    /// A concept cut down to what an image model should draw: no type-suggesting words, no leading article, and at most
    /// `maximumConceptWords` content words. A longer phrase keeps its head (the words before its first preposition), so
    /// "a low sun sinking over wet neon streets" becomes "low sun sinking". Nil when nothing drawable is left.
    static func concise(_ phrase: String) -> String? {
        guard let clean = CoverConcept.sanitized([phrase]).first else { return nil }
        var words = clean.lowercased()
            .replacingOccurrences(of: "-", with: " ")
            .split(whereSeparator: { $0.isWhitespace || $0 == "," || $0 == ";" })
            .map { String($0).trimmingCharacters(in: .punctuationCharacters) }
            .filter { !$0.isEmpty && !typeStems.contains(CoverConcept.stem($0)) }
        func trimEnds() {
            while let first = words.first, articles.contains(first) || linkWords.contains(first) { words.removeFirst() }
            while let last = words.last, articles.contains(last) || linkWords.contains(last) { words.removeLast() }
        }
        trimEnds()
        let content = words.filter { !articles.contains($0) && !linkWords.contains($0) }
        if content.count > maximumConceptWords {
            let head = words.prefix { !linkWords.contains($0) }.filter { !articles.contains($0) }
            words = Array(head.suffix(maximumConceptWords))
            trimEnds()
        }
        guard !CoverConcept.names(words, in: signageStems) else { return nil }
        let text = words.joined(separator: " ")
        return text.count >= 3 ? text : nil
    }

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
            case .lofi: "lamplit room"
            case .synthwave: "neon horizon"
            case .ambient: "misty fields"
            case .orchestral: "vast mountains"
            case .classical: "moonlit stillness"
            case .rock: "hard light"
            case .folk: "wild meadow"
            case .hipHop: "night rooftops"
            case .jazz: "amber smoke"
            case .electronic: "electric light"
            case .pop: "candy skies"
            case .open: "soft dusk light"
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

    /// How a take moves, when its brief or tags say so. It goes to the language model's art direction, which turns it
    /// into the subject and light rather than a concept of its own.
    enum Tempo: Equatable, Sendable {
        case slow, fast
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
        "rain", "sun", "moon", "star", "stars", "sky", "sea", "ocean", "river", "city", "neon", "light",
        "lights", "fire", "flame", "glass", "window", "snow", "storm", "cloud", "clouds", "night", "dawn", "dusk", "road",
        "highway", "mountain", "mountains", "valley", "forest", "tree", "trees", "garden", "flower", "flowers", "bloom",
        "wave", "waves", "shore", "desert", "smoke", "mirror", "candle", "lamp", "train", "car", "bridge", "tower", "field",
        "fields", "wind", "ice", "gold", "silver", "shadow", "shadows", "ember", "embers", "stone", "lake", "harbor",
        "harbour", "lighthouse", "rooftop", "rooftops", "avenue", "satellite", "planet", "horizon", "sunset", "sunrise",
    ]

    /// Up to `limit` vivid lines from the lyrics: lines of three to nine words that name something visible and nobody
    /// in particular, the most visual first. Section tags and repeats are skipped. For the language model's prompt.
    static func lyricLines(in lyrics: String, limit: Int = 2) -> [String] {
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

    /// Up to `limit` short images from the lyrics' most vivid lines, as concepts: from each line, the stretch between
    /// prepositions that names the most visible things, cut to `maximumConceptWords`. "Neon glow on wet black glass"
    /// gives "neon glow".
    static func lyricImages(in lyrics: String, limit: Int = 1) -> [String] {
        var images: [String] = []
        for line in lyricLines(in: lyrics, limit: 6) {
            let words = line.lowercased().split(whereSeparator: { !$0.isLetter && $0 != "'" && $0 != "’" }).map(String.init)
            var chunks: [[String]] = [[]]
            for word in words {
                if linkWords.contains(word) { chunks.append([]) } else { chunks[chunks.count - 1].append(word) }
            }
            // The stretch naming the most visible things; the earlier one when two name as many.
            var best: [String] = []
            for chunk in chunks.map({ $0.filter { !articles.contains($0) } }) where chunk.count <= maximumConceptWords {
                if chunk.filter(visualWords.contains).count > best.filter(visualWords.contains).count { best = chunk }
            }
            guard best.contains(where: visualWords.contains), let image = concise(best.joined(separator: " ")),
                  !images.contains(image) else { continue }
            images.append(image)
            if images.count == limit { break }
        }
        return images
    }

    // MARK: Steering

    static func concept(for mood: CoverSpec.Mood) -> String {
        switch mood {
        case .nocturnal: "midnight blue"
        case .golden: "golden hour"
        case .bright: "clear daylight"
        case .hushed: "muted light"
        case .stormy: "storm clouds"
        case .dreamy: "dreamy haze"
        }
    }

    static func concept(for palette: CoverPalette) -> String {
        switch palette {
        case .cobaltNight: "cobalt and pink"
        case .neonDusk: "violet dusk"
        case .paperInk: "ink on cream"
        case .emberGlow: "ember and gold"
        case .tide: "sea blue mist"
        case .moss: "moss and ochre"
        case .haze: "blush mist"
        case .rust: "rust and sand"
        }
    }

    // MARK: The plan

    /// Everything Image Playground is given for one cover, and what the desk says about it.
    struct Plan: Equatable, Sendable {
        /// The focal subject: the first concept.
        var subject: String
        /// Two to four short text concepts, focal subject first. Image Playground shows them above the image.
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

    /// The plan for a take: the subject, then the musician's steering, the take's own images and the genre's scene,
    /// each cut to a few words, at most `maximumConcepts` in all.
    static func plan(brief: CoverBrief, spec: CoverSpec, steering: CoverSteering = .none, round: UInt64 = 0) -> Plan {
        let genre = genre(tags: brief.tags, description: brief.description)
        // The subject leads, so it passes the same rules as every other concept; one that would draw people or
        // lettering gives way to the motif's own subject.
        let subject = concise(spec.subject) ?? concise(spec.motif.subject) ?? spec.motif.rawValue
        var concepts: [String] = [subject]
        func add(_ phrase: String?) {
            guard concepts.count < maximumConcepts, let phrase, let clean = concise(phrase),
                  !concepts.contains(where: { $0.caseInsensitiveCompare(clean) == .orderedSame }) else { return }
            concepts.append(clean)
        }
        // The musician's own words and chips come first after the subject, so they survive when the list is full.
        add(steering.trimmedNudge.isEmpty ? nil : steering.trimmedNudge)
        if steering.mood != nil { add(concept(for: spec.mood)) }
        if steering.palette != nil { add(concept(for: spec.palette)) }
        // Then the take: a vivid lyric image, Apple Intelligence's first concept and the genre's scene. A chosen motif
        // replaces the directed picture, so the directed phrase that described it gives way.
        add(lyricImages(in: brief.lyrics).first)
        let motifSteered = steering.motif != nil && spec.subject == spec.motif.subject
        if !motifSteered { add(spec.phrases.first) }
        add(genre.scene)
        // Then what nobody chose by hand, if there is room: the light and the inks.
        add(concept(for: spec.mood))
        add(concept(for: spec.palette))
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
        // Image Playground has its own Done, Cancel and more-images controls; Cantis keeps only the steering that
        // rebuilds it from a fresh sleeve, and the studio print finish applied when its drawing arrives.
        case .playground: [.mood, .inks, .motif, .finish, .studioPrint, .moreLike]
        case .pressed: [.mood, .inks, .motif, .finish, .moreLike, .tryAgain, .remix, .useCover]
        // An image of the musician's own is offered plain and in a few inks: there is nothing to steer.
        case .treating: [.useCover]
        }
    }
}
