import CoreGraphics
import Foundation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// The art direction for a take's cover: what Apple Intelligence decides about a sleeve before anything is drawn, and
/// what Cantis's own press (`CoverPress`) renders. Shared by the Mac and iPhone/iPad apps.
///
/// Every value is one the press knows how to draw: a `motif` (the subject), a `composition` (how it sits on the
/// sleeve), a `palette` of studio inks, a print `texture` and a `mood` that sets the light. `caption` is the evocative
/// line shown beneath the jacket in the studio's serif italic, and `phrases` are short visual phrases for painted
/// covers where Image Playground can draw. Covers never carry lettering or people, so neither field may ask for them.
struct CoverSpec: Equatable, Hashable, Sendable {
    /// What the sleeve shows.
    enum Motif: String, CaseIterable, Sendable, Identifiable {
        case sun, moon, mountains, sea, city, bloom, planet, stars, rain, monolith
        var id: String { rawValue }

        var title: String {
            switch self {
            case .sun: "Sun"
            case .moon: "Moon"
            case .mountains: "Mountains"
            case .sea: "Sea"
            case .city: "City"
            case .bloom: "Bloom"
            case .planet: "Planet"
            case .stars: "Stars"
            case .rain: "Rain"
            case .monolith: "Monolith"
            }
        }
    }

    /// How the motif is laid out on the sleeve.
    enum Composition: String, CaseIterable, Sendable, Identifiable {
        /// Sky over layered ground, with the light low on the horizon.
        case horizon
        /// Rings around a centre, like grooves or orbits.
        case concentric
        /// Rays or petals from a single point.
        case radial
        /// Folded planes of paper catching the light.
        case fold
        /// Soft bands of colour with particles drifting through them.
        case field
        /// A modular grid of shapes, set like a poster.
        case grid
        var id: String { rawValue }
    }

    /// The print finish over the art.
    enum Texture: String, CaseIterable, Sendable, Identifiable {
        case halftone, grain, riso, clean
        var id: String { rawValue }

        var title: String {
            switch self {
            case .halftone: "Halftone"
            case .grain: "Grain"
            case .riso: "Riso"
            case .clean: "Clean"
            }
        }
    }

    /// The light the sleeve is printed in.
    enum Mood: String, CaseIterable, Sendable, Identifiable {
        case nocturnal, golden, bright, hushed, stormy, dreamy
        var id: String { rawValue }

        var title: String {
            switch self {
            case .nocturnal: "Nocturnal"
            case .golden: "Golden"
            case .bright: "Bright"
            case .hushed: "Hushed"
            case .stormy: "Stormy"
            case .dreamy: "Dreamy"
            }
        }
    }

    var motif: Motif
    var composition: Composition
    var palette: CoverPalette
    var texture: Texture
    var mood: Mood
    /// One to three words naming the subject, such as "low sun" or "rain on glass".
    var subject: String
    /// The line under the jacket, in the serif italic.
    var caption: String
    /// Visual phrases for painted covers.
    var phrases: [String]

    init(motif: Motif, composition: Composition, palette: CoverPalette, texture: Texture, mood: Mood,
         subject: String = "", caption: String = "", phrases: [String] = []) {
        self.motif = motif
        self.composition = composition
        self.palette = palette
        self.texture = texture
        self.mood = mood
        self.subject = subject
        self.caption = caption
        self.phrases = phrases
    }

    /// The spec with the musician's steering applied over what Apple Intelligence chose.
    func applying(_ guidance: CoverSteering) -> CoverSpec {
        var spec = self
        if let mood = guidance.mood { spec.mood = mood }
        if let palette = guidance.palette { spec.palette = palette }
        if let motif = guidance.motif, motif != spec.motif {
            spec.motif = motif
            // The directed caption described another picture; the motif's own line keeps words and image together.
            spec.subject = motif.subject
            spec.caption = motif.caption
            // A motif chosen by hand brings the composition that suits it, unless that was chosen too.
            if guidance.composition == nil, !motif.suits(spec.composition) { spec.composition = motif.naturalComposition }
        }
        if let composition = guidance.composition { spec.composition = composition }
        if let texture = guidance.texture { spec.texture = texture }
        return spec
    }

    /// The steering chips as Apple Intelligence filled them, for the crate to start from.
    var steering: CoverSteering {
        CoverSteering(mood: mood, palette: palette, motif: motif, composition: composition, texture: texture)
    }

    /// A spec from the tags and description alone: for the Debug stand-in, for tests and wherever the language model
    /// can't answer. Deterministic, so the same brief keeps the same direction.
    static func fallback(for brief: CoverBrief) -> CoverSpec {
        let tags = Set(brief.tags.map { $0.lowercased() })
        let words = Set(brief.description.lowercased().split(whereSeparator: { !$0.isLetter }).map(String.init))
        let known: [(Set<String>, CoverSpec)] = [
            (["electronic", "synth", "synthwave", "driving", "dance", "neon"],
             CoverSpec(motif: .sun, composition: .horizon, palette: .neonDusk, texture: .grain, mood: .nocturnal,
                       subject: "a low sun over a neon grid", caption: "a low sun sinking into a neon grid",
                       phrases: ["a neon grid running to the horizon", "a low magenta sun", "violet haze"])),
            (["lofi", "jazz", "intimate", "chill", "piano", "rainy"],
             CoverSpec(motif: .rain, composition: .field, palette: .tide, texture: .halftone, mood: .hushed,
                       subject: "rain on a dark window", caption: "rain drawing maps on a dark window",
                       phrases: ["rain on a dark window", "a warm lamp glow", "deep blue dusk"])),
            (["cinematic", "orchestral", "uplifting", "epic", "strings", "choir"],
             CoverSpec(motif: .mountains, composition: .radial, palette: .emberGlow, texture: .grain, mood: .golden,
                       subject: "light breaking over a valley", caption: "light breaking over a sleeping valley",
                       phrases: ["a vast valley at dawn", "light breaking through cloud", "gold and slate"])),
            (["ambient", "drone", "meditative", "pad"],
             CoverSpec(motif: .moon, composition: .field, palette: .haze, texture: .clean, mood: .dreamy,
                       subject: "a pale moon over still water", caption: "a pale moon resting on still water",
                       phrases: ["mist over still water", "a pale moon", "soft grey-green light"])),
            (["rock", "metal", "punk", "guitar", "grunge"],
             CoverSpec(motif: .monolith, composition: .fold, palette: .rust, texture: .riso, mood: .stormy,
                       subject: "a monolith under storm light", caption: "a black monolith under storm light",
                       phrases: ["a monolith on a desert road", "storm clouds", "rust red and charcoal"])),
            (["folk", "acoustic", "country", "americana"],
             CoverSpec(motif: .sun, composition: .concentric, palette: .moss, texture: .riso, mood: .golden,
                       subject: "a late sun over fields", caption: "a late sun ringing the hayfields",
                       phrases: ["a porch above golden fields", "late afternoon sun", "ochre and moss"])),
            (["hip-hop", "r&b", "soul", "trap"],
             CoverSpec(motif: .city, composition: .horizon, palette: .cobaltNight, texture: .halftone, mood: .nocturnal,
                       subject: "rooftops after midnight", caption: "rooftops humming after midnight",
                       phrases: ["city rooftops at night", "a glowing water tower", "violet and amber lights"])),
            (["pop", "dream", "shoegaze"],
             CoverSpec(motif: .bloom, composition: .radial, palette: .haze, texture: .grain, mood: .bright,
                       subject: "a bloom opening in pastel light", caption: "a bloom opening into pastel light",
                       phrases: ["a bloom opening", "pastel sky", "peach and sky blue"])),
            (["space", "cosmic", "sci-fi", "techno"],
             CoverSpec(motif: .planet, composition: .concentric, palette: .cobaltNight, texture: .halftone, mood: .nocturnal,
                       subject: "a ringed planet in the dark", caption: "a ringed planet turning in the dark",
                       phrases: ["a ringed planet", "deep space", "cobalt light"])),
        ]
        for (keys, spec) in known where !keys.isDisjoint(with: tags) { return spec }
        for (keys, spec) in known where !keys.isDisjoint(with: words) { return spec }
        return CoverSpec(motif: .stars, composition: .grid, palette: .paperInk, texture: .halftone, mood: .hushed,
                         subject: "a quiet constellation", caption: "a quiet constellation pressed in ink",
                         phrases: ["a quiet night sky", "soft cobalt light", "drifting clouds"])
    }
}

extension CoverSpec.Motif {
    /// The composition this motif reads best in.
    /// A quiet line for a motif picked by hand, in the caption's voice.
    var caption: String {
        switch self {
        case .sun: "a low sun over quiet ground"
        case .moon: "a pale moon over still water"
        case .mountains: "ridges folding into the distance"
        case .sea: "a calm sea holding the light"
        case .city: "rooftops humming after midnight"
        case .bloom: "a bloom opening into the light"
        case .planet: "a ringed planet turning in the dark"
        case .stars: "stars scattered over a quiet field"
        case .rain: "rain drawing maps on a dark window"
        case .monolith: "a dark monolith under open sky"
        }
    }

    /// The motif as a subject, for painted covers.
    var subject: String {
        switch self {
        case .sun: "a low sun"
        case .moon: "a pale moon"
        case .mountains: "folded mountain ridges"
        case .sea: "a calm sea"
        case .city: "city rooftops at night"
        case .bloom: "an opening bloom"
        case .planet: "a ringed planet"
        case .stars: "a field of stars"
        case .rain: "rain on a window"
        case .monolith: "a dark monolith"
        }
    }

    var naturalComposition: CoverSpec.Composition {
        switch self {
        case .sun, .moon, .mountains, .sea, .city: .horizon
        case .planet: .concentric
        case .bloom: .radial
        case .stars, .rain: .field
        case .monolith: .fold
        }
    }

    /// Whether the press draws this motif well in `composition`.
    func suits(_ composition: CoverSpec.Composition) -> Bool {
        switch composition {
        case .horizon: [.sun, .moon, .mountains, .sea, .city, .monolith, .planet].contains(self)
        case .concentric: [.sun, .moon, .planet, .sea, .bloom].contains(self)
        case .radial: [.sun, .bloom, .mountains, .stars, .city].contains(self)
        case .fold: [.mountains, .monolith, .sun, .moon, .city].contains(self)
        case .field: [.stars, .rain, .moon, .sea, .sun].contains(self)
        case .grid: true
        }
    }
}

/// A sleeve's inks: the studio's cobalt, pink, ink and paper, with a few tones derived to sit beside them. Each palette
/// names a sky (top and bottom), the main ink, an accent, a light and a deep shade.
enum CoverPalette: String, CaseIterable, Sendable, Identifiable {
    case cobaltNight, neonDusk, paperInk, emberGlow, tide, moss, haze, rust
    var id: String { rawValue }

    struct Inks: Sendable {
        let top: CoverInk
        let bottom: CoverInk
        let main: CoverInk
        let accent: CoverInk
        let light: CoverInk
        let deep: CoverInk
    }

    var title: String {
        switch self {
        case .cobaltNight: "Cobalt night"
        case .neonDusk: "Neon dusk"
        case .paperInk: "Paper and ink"
        case .emberGlow: "Ember"
        case .tide: "Tide"
        case .moss: "Moss"
        case .haze: "Haze"
        case .rust: "Rust"
        }
    }

    var inks: Inks {
        switch self {
        case .cobaltNight: Inks(top: .black, bottom: .cobalt, main: .ink, accent: .pink, light: .paper, deep: .night)
        case .neonDusk: Inks(top: .night, bottom: .pink, main: .dusk, accent: .ember, light: .sand, deep: .black)
        case .paperInk: Inks(top: .paper, bottom: .sand, main: .black, accent: .cobalt, light: .paper, deep: .black)
        case .emberGlow: Inks(top: .night, bottom: .ember, main: .rust, accent: .gold, light: .sand, deep: .black)
        case .tide: Inks(top: .night, bottom: .ink, main: .cobalt, accent: .mist, light: .paper, deep: .black)
        case .moss: Inks(top: .mist, bottom: .sand, main: .moss, accent: .rust, light: .paper, deep: .forest)
        case .haze: Inks(top: .mist, bottom: .blush, main: .ink, accent: .pink, light: .paper, deep: .dusk)
        case .rust: Inks(top: .black, bottom: .rust, main: .sand, accent: .paper, light: .gold, deep: .black)
        }
    }

    /// The palette as the press prints it: four flat spot inks from the studio's family (a paper, a dark, a hero ink
    /// and an accent). The mood decides which of them is the ground and which draws the motif.
    struct Spot: Sendable {
        let light: CoverInk
        let dark: CoverInk
        let hero: CoverInk
        let accent: CoverInk
    }

    var spot: Spot {
        switch self {
        case .cobaltNight: Spot(light: .paper, dark: .black, hero: .cobalt, accent: .pink)
        case .neonDusk: Spot(light: .sand, dark: .night, hero: .pink, accent: .dusk)
        case .paperInk: Spot(light: .paper, dark: .black, hero: .black, accent: .cobalt)
        case .emberGlow: Spot(light: .sand, dark: .black, hero: .ember, accent: .gold)
        case .tide: Spot(light: .paper, dark: .night, hero: .cobalt, accent: .ink)
        case .moss: Spot(light: .paper, dark: .forest, hero: .moss, accent: .rust)
        case .haze: Spot(light: .paper, dark: .cobalt, hero: .blush, accent: .ink)
        case .rust: Spot(light: .paper, dark: .black, hero: .rust, accent: .gold)
        }
    }

    /// Three inks that show the palette on a swatch, as the press prints it.
    var swatch: [CoverInk] {
        let spot = spot
        return spot.hero == spot.dark ? [spot.light, spot.hero, spot.accent] : [spot.dark, spot.hero, spot.accent]
    }
}

/// One ink, in sRGB.
struct CoverInk: Equatable, Hashable, Sendable {
    let red: Double
    let green: Double
    let blue: Double

    // The studio's own inks (StudioPalette).
    static let cobalt = CoverInk(red: 31 / 255, green: 92 / 255, blue: 1)
    static let pink = CoverInk(red: 1, green: 91 / 255, blue: 156 / 255)
    static let ink = CoverInk(red: 107 / 255, green: 149 / 255, blue: 1)
    static let paper = CoverInk(red: 0.93, green: 0.92, blue: 0.89)
    static let black = CoverInk(red: 8 / 255, green: 8 / 255, blue: 10 / 255)
    // Tones derived to sit beside them.
    static let night = CoverInk(red: 0.035, green: 0.06, blue: 0.2)
    static let dusk = CoverInk(red: 0.38, green: 0.18, blue: 0.58)
    static let ember = CoverInk(red: 1, green: 0.47, blue: 0.24)
    static let gold = CoverInk(red: 0.98, green: 0.76, blue: 0.36)
    static let sand = CoverInk(red: 0.94, green: 0.83, blue: 0.64)
    static let rust = CoverInk(red: 0.66, green: 0.22, blue: 0.16)
    static let moss = CoverInk(red: 0.33, green: 0.47, blue: 0.38)
    static let forest = CoverInk(red: 0.1, green: 0.15, blue: 0.13)
    static let mist = CoverInk(red: 0.72, green: 0.79, blue: 0.84)
    static let blush = CoverInk(red: 0.98, green: 0.74, blue: 0.8)

    var cgColor: CGColor { CGColor(srgbRed: red, green: green, blue: blue, alpha: 1) }

    func cgColor(alpha: Double) -> CGColor { CGColor(srgbRed: red, green: green, blue: blue, alpha: alpha) }

    func mixed(with other: CoverInk, _ amount: Double) -> CoverInk {
        let t = min(max(amount, 0), 1)
        return CoverInk(red: red + (other.red - red) * t, green: green + (other.green - green) * t,
                        blue: blue + (other.blue - blue) * t)
    }

    var luminance: Double { 0.2126 * red + 0.7152 * green + 0.0722 * blue }
}

/// The musician's steering over the art direction: any chip they set wins over what Apple Intelligence chose, and
/// `nudge` ("more like…") asks it to think again. `CoverGuidance` turns each choice into a concept for Image
/// Playground as well.
struct CoverSteering: Equatable, Hashable, Sendable {
    var mood: CoverSpec.Mood?
    var palette: CoverPalette?
    var motif: CoverSpec.Motif?
    var composition: CoverSpec.Composition?
    var texture: CoverSpec.Texture?
    /// Free words such as "more like a postcard from the seaside". Empty for none.
    var nudge: String
    /// The "Studio print" finish: the press's ink treatment over an image Apple Intelligence drew. Off by default, so
    /// generated covers arrive as drawn.
    var studioPrint: Bool

    init(mood: CoverSpec.Mood? = nil, palette: CoverPalette? = nil, motif: CoverSpec.Motif? = nil,
         composition: CoverSpec.Composition? = nil, texture: CoverSpec.Texture? = nil, nudge: String = "",
         studioPrint: Bool = false) {
        self.mood = mood
        self.palette = palette
        self.motif = motif
        self.composition = composition
        self.texture = texture
        self.nudge = nudge
        self.studioPrint = studioPrint
    }

    static let none = CoverSteering()

    var trimmedNudge: String { nudge.trimmingCharacters(in: .whitespacesAndNewlines) }
}

// MARK: Art direction with Foundation Models

/// The text Cantis gives Apple's on-device language model to art-direct a cover. Kept apart from the model call so it
/// can be tested. Instructions stay separate from the musician's words.
enum CoverSpecPrompt {
    static let instructions = """
        You are the art director of a record label known for printed sleeves: simple shapes, a few inks, \
        visible print texture. You choose how a song's sleeve should look from a fixed set of motifs, compositions, \
        palettes, textures and moods.
        Palettes: cobaltNight is a black sky into cobalt blue with a pink accent, for electronic nights. neonDusk is \
        violet into hot pink, for synthwave and retro dusk. paperInk is black ink on cream paper, for acoustic, folk \
        and minimal songs. emberGlow is night into orange fire and gold, for cinematic, soulful and warm songs. tide \
        is sea blues and mist, for chill, lofi and water. moss is greens on sand, for folk, nature and organic songs. \
        haze is pale mist and blush, for dreamy pop and ambient. rust is black, rust red and sand, for rock, blues \
        and grit. Choose the palette from the song's genre and feeling; each suits different music, so never default \
        to one.
        Compositions: horizon is sky over land, sea or a skyline. concentric is rings around a planet, moon, sun or \
        bloom. radial is rays or petals. fold is faceted folded paper, for mountains and monoliths. field is bands of \
        colour, rain on a window or stars. grid is a Swiss grid of modules.
        Textures: halftone is printed dots, for lofi and retro. grain is film grain. riso is two-ink offset print, \
        for punk and indie. clean is smooth, for ambient and electronic.
        The subject is the one thing the picture shows: a physical object, place or phenomenon, never a genre, an \
        instrument section, musicians or singers. The subject and phrases are concrete visual concepts an image \
        generator will draw: short noun phrases of 1 to 3 words naming things that can be seen, such as objects, \
        places, weather, light and colour ("rain on glass", "low moon", "storm clouds"). Never use style words such \
        as bold, geometric, graphic, minimalist or poster, and never streets, shops or signs: show a city as a \
        skyline, rooftops or a distant road. When the song has lyrics, take one or two of their most \
        vivid images.
        Never describe people, faces, hands or bodies, and never ask for text, lettering, titles, signs or logos.
        """

    static func make(_ brief: CoverBrief, steering guidance: CoverSteering) -> String {
        var lines = ["Art-direct the sleeve for this song."]
        let title = brief.title.trimmingCharacters(in: .whitespacesAndNewlines)
        let description = brief.description.trimmingCharacters(in: .whitespacesAndNewlines)
        if !title.isEmpty, title != description { lines.append("Title: \(title.prefix(120))") }
        if !description.isEmpty { lines.append("Song description: \(description.prefix(500))") }
        let tags = brief.tags.map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        if !tags.isEmpty { lines.append("Style: \(tags.prefix(10).joined(separator: ", "))") }
        switch CoverGuidance.tempo(tags: brief.tags, description: brief.description) {
        case .fast?: lines.append("Tempo: fast and driving")
        case .slow?: lines.append("Tempo: slow and unhurried")
        case nil: break
        }
        let sound = brief.sound.trimmingCharacters(in: .whitespacesAndNewlines)
        if !sound.isEmpty { lines.append("Rendered with the musician's own sound \"\(sound.prefix(60))\"; let its name colour the mood, never draw it.") }
        let lyrics = CoverConceptPrompt.lyricExcerpt(brief.lyrics)
        if !lyrics.isEmpty { lines.append("Lyrics (excerpt):\n\(lyrics)") }
        let images = CoverGuidance.lyricLines(in: brief.lyrics)
        if !images.isEmpty { lines.append("Vivid images in the lyrics: \(images.joined(separator: "; "))") }
        var wishes: [String] = []
        if let mood = guidance.mood { wishes.append("mood \(mood.rawValue)") }
        if let palette = guidance.palette { wishes.append("palette \(palette.rawValue)") }
        if let motif = guidance.motif { wishes.append("motif \(motif.rawValue)") }
        if let texture = guidance.texture { wishes.append("texture \(texture.rawValue)") }
        if !wishes.isEmpty { lines.append("The musician has chosen: \(wishes.joined(separator: ", ")).") }
        let nudge = guidance.trimmedNudge
        if !nudge.isEmpty { lines.append("The musician asks for it to be more like: \(nudge.prefix(200))") }
        lines.append("The caption is one evocative line of 4 to 9 words, lowercase, describing the image.")
        return lines.joined(separator: "\n\n")
    }
}

#if canImport(FoundationModels)
/// The structured art direction Cantis asks Apple's model for. Every choice is limited to what the press draws.
@available(macOS 26.0, iOS 26.0, *)
@Generable(description: "The art direction for a printed record sleeve")
struct GeneratedCoverSpec {
    @Guide(description: "The subject in one to three words, a concrete thing that can be seen, with no people and no text")
    var subject: String
    @Guide(description: "What the sleeve shows", .anyOf(CoverSpec.Motif.allCases.map(\.rawValue)))
    var motif: String
    @Guide(description: "How the motif is laid out", .anyOf(CoverSpec.Composition.allCases.map(\.rawValue)))
    var composition: String
    @Guide(description: "The inks", .anyOf(CoverPalette.allCases.map(\.rawValue)))
    var palette: String
    @Guide(description: "The print finish", .anyOf(CoverSpec.Texture.allCases.map(\.rawValue)))
    var texture: String
    @Guide(description: "The light", .anyOf(CoverSpec.Mood.allCases.map(\.rawValue)))
    var mood: String
    @Guide(description: "One evocative lowercase line of 4 to 9 words describing the image")
    var caption: String
    @Guide(description: "Concrete visual concepts for an image generator: noun phrases of 1 to 3 words for the setting, details, light and colours, with no people, no text and no style words", .count(2...3))
    var phrases: [String]
}

@available(macOS 26.0, iOS 26.0, *)
extension CoverSpec {
    /// The model's art direction, kept within what the press draws, cleaned of lettering and people, and topped up
    /// from the brief where it falls short.
    init(generated: GeneratedCoverSpec, brief: CoverBrief) {
        let fallback = CoverSpec.fallback(for: brief)
        let caption = CoverConcept.sanitized([generated.caption]).first?.lowercased()
        let subject = CoverConcept.sanitized([generated.subject]).first
        let motif = Motif(rawValue: generated.motif) ?? fallback.motif
        // A composition the press can't draw the motif in would lose the motif, so it gives way to one that can.
        let composition = Composition(rawValue: generated.composition).flatMap { motif.suits($0) ? $0 : nil }
            ?? motif.naturalComposition
        self.init(motif: motif,
                  composition: composition,
                  palette: CoverPalette(rawValue: generated.palette) ?? fallback.palette,
                  texture: Texture(rawValue: generated.texture) ?? fallback.texture,
                  mood: Mood(rawValue: generated.mood) ?? fallback.mood,
                  subject: subject ?? fallback.subject,
                  caption: caption ?? subject ?? fallback.caption,
                  phrases: CoverConcept(sanitizing: generated.phrases, brief: brief).phrases)
    }
}
#endif
