import Foundation

/// What the musician has given the cover artist: the same brief, tags and lyrics the take was made from, its title
/// and the personal sound it was rendered with, if any. `CoverGuidance` turns these into Image Playground's concepts.
struct CoverBrief: Equatable, Sendable {
    var description: String
    var tags: [String]
    var lyrics: String
    /// The take's title, which seeds the covers so each take keeps its own.
    var title: String
    /// The personal sound or version the take used, such as "Velvet tape · v2". Empty for none.
    var sound: String

    init(description: String, tags: [String] = [], lyrics: String = "", title: String = "", sound: String = "") {
        self.description = description
        self.tags = tags
        self.lyrics = lyrics
        self.title = title
        self.sound = sound
    }
}

/// A cover's visual idea: a few short, concrete phrases (a subject, a setting, the light and colour) that Image
/// Playground draws from. Phrases that would put lettering or people in the image are removed, because a cover
/// should carry no text and Image Playground only draws people from a chosen identity.
struct CoverConcept: Equatable, Sendable {
    let phrases: [String]

    /// Already sanitized phrases. Use `init(sanitizing:brief:)` for model output.
    init(phrases: [String]) {
        self.phrases = phrases
    }

    /// Cleans the model's phrases and tops them up from the brief when too few survive.
    init(sanitizing raw: [String], brief: CoverBrief) {
        var kept = Self.sanitized(raw)
        if kept.count < 2 {
            for phrase in Self.fallback(for: brief).phrases where !kept.contains(phrase) && kept.count < 3 {
                kept.append(phrase)
            }
        }
        phrases = kept
    }

    /// A caption for the UI: "rain on a dark window · warm lamp light · deep blue dusk".
    var summary: String { phrases.joined(separator: " · ") }

    static let maximumPhrases = 4

    /// Words that ask for lettering in the image.
    static let textWords: Set<String> = [
        "text", "texts", "lettering", "letter", "letters", "word", "words", "title", "titles", "typography", "typeface",
        "font", "fonts", "logo", "logos", "caption", "captions", "signature", "sign", "signs", "signage", "slogan",
        "headline", "label", "labels", "writing", "written", "inscription", "banner", "poster", "credits", "name", "names",
        // Things that carry type, which image models letter even when no words are named.
        "posters", "emblem", "emblems", "symbol", "symbols", "badge", "badges", "icon", "icons", "glyph", "glyphs",
        "initial", "initials", "monogram", "alphabet", "sticker", "stickers", "stamp", "billboard", "marquee",
        "magazine", "flyer", "brand", "logotype", "numeral", "numerals", "digits", "graffiti", "crest", "insignia",
    ]

    /// Words that put a person in the image.
    static let personWords: Set<String> = [
        "person", "people", "man", "men", "woman", "women", "girl", "girls", "boy", "boys", "child", "children", "kid",
        "kids", "baby", "face", "faces", "portrait", "portraits", "singer", "singers", "band", "musician", "musicians",
        "crowd", "dancer", "dancers", "couple", "lover", "lovers", "figure", "figures", "silhouette", "silhouettes",
        "hand", "hands", "eye", "eyes", "lips", "body", "bodies", "he", "she", "his", "her", "him", "they", "self",
        "artist", "guitarist", "drummer", "pianist", "rapper", "dj", "selfie", "human", "humans", "someone", "friends",
        // Players and singers in groups, which image models draw as rows of people.
        "choir", "choirs", "orchestra", "orchestras", "ensemble", "quartet", "audience", "performer", "performers",
        "vocalist", "vocalists", "violinist", "cellist", "conductor", "players", "crew", "family", "children's",
    ]

    /// Phrases that merely restate the job.
    private static let fillerPhrases = ["album cover", "cover art", "album art", "record sleeve", "vinyl cover"]

    static func sanitized(_ raw: [String]) -> [String] {
        var kept: [String] = []
        for phrase in raw {
            var text = phrase.trimmingCharacters(in: .whitespacesAndNewlines)
            for filler in fillerPhrases {
                text = text.replacingOccurrences(of: filler, with: "", options: .caseInsensitive)
            }
            text = text.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(.punctuationCharacters))
            guard text.count >= 3 else { continue }
            let words = Set(text.lowercased().split(whereSeparator: { !$0.isLetter }).map(String.init))
            guard words.isDisjoint(with: textWords), words.isDisjoint(with: personWords) else { continue }
            // Quoted words would be drawn as lettering.
            guard !text.contains("\""), !text.contains("“") else { continue }
            let clipped = String(text.prefix(70))
            if !kept.contains(where: { $0.caseInsensitiveCompare(clipped) == .orderedSame }) { kept.append(clipped) }
            if kept.count == maximumPhrases { break }
        }
        return kept
    }

    /// A concept from the tags and description alone, for when the language model can't help and for the Debug
    /// stand-in. Deterministic, so the same brief keeps the same idea.
    static func fallback(for brief: CoverBrief) -> CoverConcept {
        let tags = Set(brief.tags.map { $0.lowercased() })
        let motifs: [(Set<String>, [String])] = [
            (["electronic", "synth", "driving", "dance", "synthwave"], ["a neon grid running to the horizon", "a low magenta sun", "glowing violet haze"]),
            (["lofi", "jazz", "intimate", "chill"], ["rain on a dark window", "a warm desk lamp glow", "deep blue dusk"]),
            (["cinematic", "orchestral", "uplifting", "epic"], ["a vast mountain valley at dawn", "light breaking through clouds", "gold and slate blue"]),
            (["ambient", "drone", "meditative"], ["mist over still water", "a pale moon", "soft grey-green light"]),
            (["rock", "metal", "punk"], ["storm clouds over a desert road", "a single burning streetlight", "rust red and charcoal"]),
            (["folk", "acoustic", "country"], ["a wooden porch above golden fields", "late afternoon sun", "warm ochre tones"]),
            (["hip-hop", "r&b", "soul"], ["city rooftops at night", "a glowing water tower", "violet and amber lights"]),
            (["classical", "piano"], ["an open grand piano in an empty hall", "moonlight through tall windows", "ivory and midnight blue"]),
            (["pop"], ["a pastel sky full of balloons", "a bright summer sun", "peach and sky blue"]),
            (["latin", "reggae", "world"], ["palm leaves against a coral sky", "a warm ocean horizon", "tangerine and teal"]),
        ]
        for (keys, phrases) in motifs where !keys.isDisjoint(with: tags) {
            return CoverConcept(phrases: phrases)
        }
        let described = sanitized([brief.description]).first.map { [$0] } ?? []
        return CoverConcept(phrases: (described + ["a quiet horizon at dusk", "soft cobalt light", "drifting clouds"])
            .prefix(3).map { $0 })
    }
}

/// The text Cantis gives Apple's on-device language model to imagine a cover. Kept apart from the model call so it
/// can be tested.
enum CoverConceptPrompt {
    static let instructions = """
        You are an art director imagining paintings for album covers. You describe only what can be seen: \
        objects, places, weather, light and colour.
        Never describe people, faces, hands or bodies, and never include text, lettering, titles, signs or logos.
        """

    /// The prompt for one cover concept.
    static func make(_ brief: CoverBrief) -> String {
        var lines = ["Imagine the cover painting for this song. Give 3 or 4 short visual phrases of 2 to 7 words: the main subject, the setting, the light and the colours."]
        let description = brief.description.trimmingCharacters(in: .whitespacesAndNewlines)
        if !description.isEmpty { lines.append("Song description: \(description.prefix(500))") }
        let tags = brief.tags.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        if !tags.isEmpty { lines.append("Style: \(tags.prefix(10).joined(separator: ", "))") }
        let lyrics = lyricExcerpt(brief.lyrics)
        if !lyrics.isEmpty { lines.append("Lyrics (excerpt):\n\(lyrics)") }
        return lines.joined(separator: "\n\n")
    }

    /// The lyrics without section tags, cut to a few hundred characters at a line boundary.
    static func lyricExcerpt(_ lyrics: String, limit: Int = 420) -> String {
        var kept: [String] = []
        var count = 0
        for line in LyricSheet(parsing: lyrics).sections.flatMap(\.lines) {
            guard count + line.count <= limit else { break }
            kept.append(line)
            count += line.count + 1
        }
        return kept.joined(separator: "\n")
    }
}
