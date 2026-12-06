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

/// The rules that keep lettering and people out of a cover's concepts. Phrases that would put lettering or people in
/// the image are removed, because a cover should carry no text and Image Playground only draws people from a chosen
/// identity.
enum CoverConcept {
    static let maximumPhrases = 4

    /// Words that ask for lettering in the image. Matched after `stem(_:)`, so plurals count too ("billboards").
    static let textWords: Set<String> = [
        "text", "texts", "lettering", "letter", "letters", "word", "words", "title", "titles", "typography", "typeface",
        "font", "fonts", "logo", "logos", "caption", "captions", "signature", "sign", "signs", "signage", "slogan",
        "headline", "label", "labels", "writing", "written", "inscription", "banner", "poster", "credits", "name", "names",
        // Things that carry type, which image models letter even when no words are named.
        "posters", "emblem", "emblems", "symbol", "symbols", "badge", "badges", "icon", "icons", "glyph", "glyphs",
        "initial", "initials", "monogram", "alphabet", "sticker", "stickers", "stamp", "billboard", "marquee",
        "magazine", "flyer", "brand", "logotype", "numeral", "numerals", "digits", "graffiti", "crest", "insignia",
        "newspaper", "book", "notebook", "page", "calligraphy", "handwriting", "handwritten", "script", "number",
        "tattoo", "placard", "plaque", "menu", "ticket", "receipt", "pennant", "scoreboard",
    ]

    /// Words that put a person in the image. Matched after `stem(_:)`, so plurals count too ("ladies").
    static let personWords: Set<String> = [
        "person", "people", "man", "men", "woman", "women", "girl", "girls", "boy", "boys", "child", "children", "kid",
        "kids", "baby", "face", "faces", "portrait", "portraits", "singer", "singers", "band", "musician", "musicians",
        "crowd", "dancer", "dancers", "couple", "lover", "lovers", "figure", "figures", "silhouette", "silhouettes",
        "hand", "hands", "eye", "eyes", "lips", "body", "bodies", "he", "she", "his", "her", "him", "they", "self",
        "artist", "guitarist", "drummer", "pianist", "rapper", "dj", "selfie", "human", "humans", "someone", "friends",
        // Players and singers in groups, which image models draw as rows of people.
        "choir", "choirs", "orchestra", "orchestras", "ensemble", "quartet", "audience", "performer", "performers",
        "vocalist", "vocalists", "violinist", "cellist", "conductor", "player", "players", "crew", "family", "children's",
        // Who someone is, and the parts of a body an image model grows a person from.
        "lady", "ladies", "guy", "gentleman", "gentlemen", "mother", "father", "mom", "mum", "dad", "sister", "brother",
        "daughter", "wife", "husband", "bride", "groom", "boyfriend", "girlfriend", "teenager", "stranger", "king",
        "queen", "prince", "princess", "ballerina", "angel", "cherub", "mermaid", "witch", "cowboy", "soldier", "sailor",
        "hair", "arm", "arms", "leg", "legs", "finger", "fingers", "shoulder", "shoulders",
    ]

    /// Words compared by their stem, so a plural meets its singular: "billboards" and "billboard", "ladies" and
    /// "lady", "glasses" and "glass". Deliberately simple: it only has to agree with itself.
    static func stem(_ word: String) -> String {
        let word = word.lowercased()
        guard word.count > 3, word.hasSuffix("s"), !word.hasSuffix("ss") else { return word }
        if word.hasSuffix("ies"), word.count > 4 { return String(word.dropLast(3)) + "y" }
        if word.hasSuffix("es") {
            let base = word.dropLast(2)
            if base.hasSuffix("s") || base.hasSuffix("x") || base.hasSuffix("z") || base.hasSuffix("ch") || base.hasSuffix("sh") {
                return String(base)
            }
        }
        return String(word.dropLast())
    }

    /// Whether any of `words` is one of `stems` (a list passed through `stem(_:)`), plural or singular.
    static func names(_ words: some Sequence<String>, in stems: Set<String>) -> Bool {
        words.contains { stems.contains(stem($0)) }
    }

    static let textStems = Set(textWords.map(stem))
    static let personStems = Set(personWords.map(stem))

    /// Quote marks that set words apart to be read, which an image model draws as lettering. Straight and curly
    /// single quotes are also apostrophes, so they count only around a quoted span (`quotes(_:)`).
    private static let quoteMarks: Set<Character> = [
        "\"", "“", "”", "„", "‟", "«", "»", "‹", "›", "「", "」", "『", "』", "〝", "〞", "＂", "‘", "‚", "‛",
    ]

    /// Whether the text quotes something: any double quote or guillemet, or a word or words between single quotes
    /// ('stop', 'stop’). An apostrophe inside or at the end of a word ("night's", "dancers'") is not a quote.
    static func quotes(_ text: String) -> Bool {
        if text.contains(where: quoteMarks.contains) { return true }
        return text.contains(/(?:^|[^\p{L}\p{N}])'[^']*\p{L}[^']*['’](?:[^\p{L}\p{N}]|$)/)
    }

    /// A record player is a thing to draw, not a player: it becomes a turntable before any word is matched.
    private static func turntables(_ text: String) -> String {
        text.replacing(/(?i)record[\s-]+player/) { _ in "turntable" }
    }

    /// Phrases that merely restate the job.
    private static let fillerPhrases = ["album cover", "cover art", "album art", "record sleeve", "vinyl cover"]

    static func sanitized(_ raw: [String]) -> [String] {
        var kept: [String] = []
        for phrase in raw {
            var text = turntables(phrase.trimmingCharacters(in: .whitespacesAndNewlines))
            // Quoted words would be drawn as lettering, whatever the quote marks. Checked before the ends are
            // trimmed, so a phrase quoted whole is caught too.
            guard !quotes(text) else { continue }
            for filler in fillerPhrases {
                text = text.replacingOccurrences(of: filler, with: "", options: .caseInsensitive)
            }
            text = text.trimmingCharacters(in: CharacterSet.whitespacesAndNewlines.union(.punctuationCharacters))
            guard text.count >= 3 else { continue }
            let words = text.lowercased().split(whereSeparator: { !$0.isLetter }).map(String.init)
            guard !names(words, in: textStems), !names(words, in: personStems) else { continue }
            let clipped = String(text.prefix(70))
            if !kept.contains(where: { $0.caseInsensitiveCompare(clipped) == .orderedSame }) { kept.append(clipped) }
            if kept.count == maximumPhrases { break }
        }
        return kept
    }
}
