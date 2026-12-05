import Foundation

/// Song lyrics as sections of sung lines, in the bracketed form the music model reads.
///
/// `rendered` is what goes in a draft's lyrics: lowercase section tags on their own line (`[verse]`, `[pre-chorus]`,
/// `[chorus]`, `[bridge]`, `[outro]`, `[hook]`), the section's lines beneath, and a blank line between sections. This
/// matches `GenerationParameters.default`, the starter presets and the renderer's fallback `[verse]\n\n[chorus]`.
/// `LyricSheet(parsing:)` reads lyrics the musician typed, in any capitalisation and with numbered tags
/// (`[Verse 2]`), so existing lyrics can be refined or shown in lyric ink.
struct LyricSheet: Equatable, Sendable {
    enum Kind: String, CaseIterable, Sendable {
        case verse
        case preChorus = "pre-chorus"
        case chorus
        case bridge
        case outro
        case hook

        /// The tag the music model reads.
        var tag: String { "[\(rawValue)]" }

        /// The label lyric ink sets above the section.
        var title: String {
            switch self {
            case .verse: "Verse"
            case .preChorus: "Pre-chorus"
            case .chorus: "Chorus"
            case .bridge: "Bridge"
            case .outro: "Outro"
            case .hook: "Hook"
            }
        }

        /// Reads a section name in any common spelling: `Pre-Chorus`, `prechorus`, `Verse 2`, `refrain`.
        init?(label: String) {
            let words = label.lowercased()
                .replacing("-", with: " ").replacing("_", with: " ")
                .split(whereSeparator: { $0 == " " || $0.isNumber })
                .joined(separator: " ")
            switch words {
            case "verse": self = .verse
            case "pre chorus", "prechorus": self = .preChorus
            case "chorus", "refrain": self = .chorus
            case "bridge", "middle eight": self = .bridge
            case "outro", "coda", "ending": self = .outro
            case "hook", "post chorus", "postchorus", "tag": self = .hook
            default: return nil
            }
        }
    }

    struct Section: Equatable, Sendable {
        var kind: Kind
        var lines: [String]
    }

    var sections: [Section]

    init(sections: [Section] = []) {
        self.sections = sections
    }

    var isEmpty: Bool { sections.allSatisfy { $0.lines.isEmpty } }
    var lineCount: Int { sections.reduce(0) { $0 + $1.lines.count } }

    /// The bracketed text the music model reads.
    var rendered: String {
        sections
            .filter { !$0.lines.isEmpty }
            .map { ([$0.kind.tag] + $0.lines).joined(separator: "\n") }
            .joined(separator: "\n\n")
    }

    /// Reads bracketed lyrics. Lines before the first tag form a verse; unknown tags (`[intro]`, `[spoken]`) keep
    /// their lines as a verse so nothing the musician wrote is dropped.
    init(parsing text: String) {
        var sections: [Section] = []
        for raw in text.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline) {
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("["), line.hasSuffix("]"), line.count > 2 {
                sections.append(Section(kind: Kind(label: String(line.dropFirst().dropLast())) ?? .verse, lines: []))
            } else if !line.isEmpty {
                if sections.isEmpty { sections.append(Section(kind: .verse, lines: [])) }
                sections[sections.count - 1].lines.append(line)
            }
        }
        self.sections = sections.filter { !$0.lines.isEmpty }
    }

    /// Cleans one line the language model wrote: no tags, numbering, quotation marks or stage directions.
    static func clean(_ line: String) -> String {
        var text = line.trimmingCharacters(in: .whitespacesAndNewlines)
        // A tag written into a line, such as "[Chorus] Hold on", keeps only the words.
        if text.hasPrefix("["), let close = text.firstIndex(of: "]") {
            text = String(text[text.index(after: close)...]).trimmingCharacters(in: .whitespaces)
        }
        // Leading list marks: "1.", "2)", "-", "•". Numbers that are words, such as "99 red lights", stay.
        if let numbering = text.prefixMatch(of: /^\d+[.)]\s*/) { text.removeSubrange(numbering.range) }
        while let first = text.first, "-•*–—".contains(first) {
            text = String(text.dropFirst()).trimmingCharacters(in: .whitespaces)
        }
        let quotes = CharacterSet(charactersIn: "\"“”‘’'`")
        if let first = text.unicodeScalars.first, let last = text.unicodeScalars.last,
           quotes.contains(first), quotes.contains(last), text.count > 1 {
            text = String(text.dropFirst().dropLast())
        }
        // Brackets left anywhere would read as tags to the music model.
        text = text.replacing("[", with: "").replacing("]", with: "")
        return text.trimmingCharacters(in: .whitespaces)
    }
}

/// How much song a take's length holds: a hook for a sting, verse and chorus for half a minute, and a fuller song
/// beyond a minute. Line counts keep the words singable at the model's pace of about one line every two to three
/// seconds.
struct LyricPlan: Equatable, Sendable {
    struct Part: Equatable, Sendable {
        let kind: LyricSheet.Kind
        let lines: ClosedRange<Int>
    }

    let parts: [Part]

    var kinds: [LyricSheet.Kind] { parts.map(\.kind) }
    var maximumLines: Int { parts.reduce(0) { $0 + $1.lines.upperBound } }

    static func forLength(seconds: Double) -> LyricPlan {
        let seconds = seconds.isFinite ? max(0, seconds) : 30
        let verse = Part(kind: .verse, lines: 4...4)
        let chorus = Part(kind: .chorus, lines: 4...4)
        let pre = Part(kind: .preChorus, lines: 2...2)
        switch seconds {
        case ..<23:
            return LyricPlan(parts: [Part(kind: .hook, lines: 2...4)])
        case ..<46:
            return LyricPlan(parts: [verse, chorus])
        case ..<80:
            return LyricPlan(parts: [verse, chorus, verse, chorus])
        case ..<150:
            return LyricPlan(parts: [verse, pre, chorus, verse, pre, chorus, Part(kind: .bridge, lines: 2...4), chorus])
        default:
            return LyricPlan(parts: [verse, pre, chorus, verse, pre, chorus, Part(kind: .bridge, lines: 2...4), chorus,
                                     Part(kind: .outro, lines: 2...2)])
        }
    }

    /// The structure as the language model is asked for it, one part per line.
    var outline: String {
        parts.enumerated().map { index, part in
            let count = part.lines.lowerBound == part.lines.upperBound
                ? "\(part.lines.lowerBound) lines" : "\(part.lines.lowerBound) to \(part.lines.upperBound) lines"
            return "\(index + 1). \(part.kind.rawValue): \(count)"
        }.joined(separator: "\n")
    }
}

/// What the musician has given the lyric writer.
struct LyricBrief: Equatable, Sendable {
    /// The musician's description of the music.
    var description: String
    var tags: [String]
    /// The take's length.
    var seconds: Double
    /// An ISO 639-1 code such as `en` or `es`, or nil for the musician's own language.
    var language: String?
    /// Lyrics already in the draft, refined by `LyricWriter.refine`.
    var existingLyrics: String

    init(description: String, tags: [String] = [], seconds: Double = 30, language: String? = nil, existingLyrics: String = "") {
        self.description = description
        self.tags = tags
        self.seconds = seconds
        self.language = language
        self.existingLyrics = existingLyrics
    }

    var plan: LyricPlan { .forLength(seconds: seconds) }

    /// True when the brief asks for music without singing. Lyric writing politely declines.
    var isInstrumental: Bool {
        let markers = ["instrumental", "no vocals", "no vocal", "without vocals", "without vocal", "no singing",
                       "no lyrics", "vocal-free", "vocal free", "novocals"]
        let tagged = tags.contains { tag in
            let tag = tag.lowercased().replacing("_", with: " ").replacing("-", with: " ")
            return markers.contains(tag) || tag == "instrumentals"
        }
        let description = description.lowercased()
        return tagged || markers.contains { description.contains($0) }
    }
}

/// The ways `LyricWriter.refine` reworks existing lyrics.
enum LyricRefinement: String, CaseIterable, Identifiable, Sendable {
    case tighterRhymes, simpler, moreVivid, fitToLength

    var id: String { rawValue }

    var title: String {
        switch self {
        case .tighterRhymes: "Tighter rhymes"
        case .simpler: "Simpler"
        case .moreVivid: "More vivid"
        case .fitToLength: "Fit to length"
        }
    }

    var systemImage: String {
        switch self {
        case .tighterRhymes: "music.note.list"
        case .simpler: "text.word.spacing"
        case .moreVivid: "sparkles"
        case .fitToLength: "clock"
        }
    }

    var instruction: String {
        switch self {
        case .tighterRhymes:
            "Rework the lines so line endings rhyme cleanly within each section (perfect or strong slant rhymes), keeping the meaning and imagery."
        case .simpler:
            "Make the words plainer and easier to sing: shorter lines, everyday words, one clear image per line."
        case .moreVivid:
            "Make the imagery more vivid and concrete: specific objects, colours, places and sensations instead of abstractions."
        case .fitToLength:
            "Restructure the lyrics to fit the length exactly, keeping the strongest lines and the chorus idea."
        }
    }
}

/// The text Cantis gives Apple's on-device language model. Kept apart from the model call so it can be tested.
enum LyricPrompt {
    static let instructions = """
        You are a lyricist writing words for an AI music model to sing. Write original, singable lyrics.
        Each line is a short sung phrase of 3 to 9 words. Use concrete images and natural rhythm.
        Never include section labels, numbering, stage directions, parentheses, emoji or quotation marks in a line.
        Never quote or imitate existing songs, and never name real artists, brands or people.
        """

    /// The language named for the model, in English, or nil for the musician's own language.
    static func languageName(for code: String?) -> String? {
        guard let code = code?.trimmingCharacters(in: .whitespaces).lowercased(), !code.isEmpty, code != "unknown" else {
            return nil
        }
        return Locale(identifier: "en").localizedString(forLanguageCode: code) ?? code
    }

    /// The prompt for fresh lyrics.
    static func write(_ brief: LyricBrief) -> String {
        var parts = ["Write lyrics for this song."]
        parts.append(context(brief))
        parts.append("Use exactly these sections, in this order:\n\(brief.plan.outline)")
        return parts.joined(separator: "\n\n")
    }

    /// The longest lyrics a refinement reads. Longer lyrics are declined as too long rather than cut short.
    static let refineCharacterLimit = 4_000

    /// The prompt for reworking the draft's lyrics.
    static func refine(_ brief: LyricBrief, _ refinement: LyricRefinement, characterLimit: Int = refineCharacterLimit) -> String {
        var parts = ["Rework the existing lyrics below. \(refinement.instruction)"]
        parts.append(context(brief))
        let existing = brief.existingLyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        parts.append("Existing lyrics:\n\(String(existing.prefix(characterLimit)))")
        if refinement == .fitToLength {
            parts.append("Use exactly these sections, in this order:\n\(brief.plan.outline)")
        } else {
            parts.append("Keep the same sections in the same order, with no more than \(brief.plan.maximumLines + 4) lines in all.")
        }
        return parts.joined(separator: "\n\n")
    }

    private static func context(_ brief: LyricBrief) -> String {
        var lines: [String] = []
        let description = brief.description.trimmingCharacters(in: .whitespacesAndNewlines)
        lines.append("Song description: \(description.isEmpty ? "an original song" : String(description.prefix(600)))")
        let tags = brief.tags.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        if !tags.isEmpty { lines.append("Style: \(tags.prefix(12).joined(separator: ", "))") }
        lines.append("Length: \(Int(brief.seconds.rounded())) seconds")
        if let language = languageName(for: brief.language) { lines.append("Write every line in \(language).") }
        return lines.joined(separator: "\n")
    }
}
