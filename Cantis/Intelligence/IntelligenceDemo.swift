#if DEBUG
import CoreGraphics
import Foundation

/// Debug-only stand-ins for Apple Intelligence, so the lyric ink and cover develop can be seen on simulators and Macs
/// without it. Launch with `--ui-demo-intelligence` (always with `--ui-layout-audit` on the Mac). `LyricWriter` then
/// streams canned lyrics shaped by the take's length at about the pace of the on-device model, and `CoverArtist`
/// imagines a concept from the tags and draws procedural covers, one every two seconds or so. Nothing here ships:
/// Release builds compile it out, and without the argument the real path runs.
///
/// `--ui-demo-intelligence-issue <kind>` makes lyrics and covers report that `IntelligenceIssue.Kind` instead (for
/// example `appleIntelligenceOff` or `modelNotReady`), with or without the stand-ins, to check the unavailable states
/// on a Mac or device where Apple Intelligence is on.
///
/// `--ui-cover-capability <automatic|playground>` makes the cover desk take that path, with or without the stand-ins:
/// `playground` embeds the real Image Playground (where the device has it), and `automatic` draws stand-in covers into
/// the crate under `--ui-demo-intelligence` (or the real `ImageCreator`, whose failure shows as the session's issue).
enum IntelligenceDemo {
    static var isEnabled: Bool { ProcessInfo.processInfo.arguments.contains("--ui-demo-intelligence") }

    /// The cover capability `--ui-cover-capability` asks for.
    static var forcedCoverCapability: CoverArtist.Capability? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--ui-cover-capability"), index + 1 < arguments.count else { return nil }
        return switch arguments[index + 1] {
        case "automatic": .automatic
        case "playground": .playground
        default: nil
        }
    }

    /// The issue a launch argument asks lyrics and covers to report.
    static var forcedIssue: IntelligenceIssue? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--ui-demo-intelligence-issue"), index + 1 < arguments.count,
              let kind = IntelligenceIssue.Kind(rawValue: arguments[index + 1]) else { return nil }
        return IntelligenceIssue(kind)
    }

    // MARK: Lyrics

    static let lyricEngine = LyricEngine(
        availability: { .available },
        stream: { prompt, brief in
            let isRefinement = prompt.hasPrefix("Rework")
            let sheet = isRefinement && !brief.existingLyrics.isEmpty
                ? refined(LyricSheet(parsing: brief.existingLyrics), to: brief.plan, fit: prompt.contains("fit the length"))
                : cannedLyrics(for: brief)
            return stream(sheet)
        })

    /// Canned, original lyrics in the shape of the plan, varied by the brief.
    static func cannedLyrics(for brief: LyricBrief) -> LyricSheet {
        let seed = abs(brief.description.utf8.reduce(7) { ($0 &* 31 &+ Int($1)) % 10_007 })
        let book = books[seed % books.count]
        var verses = book.verses.makeIterator()
        var sections: [LyricSheet.Section] = []
        for part in brief.plan.parts {
            let lines: [String]
            switch part.kind {
            case .verse: lines = verses.next() ?? book.verses[0]
            case .preChorus: lines = book.preChorus
            case .chorus: lines = book.chorus
            case .bridge: lines = book.bridge
            case .outro: lines = book.outro
            case .hook: lines = book.hook
            }
            sections.append(LyricSheet.Section(kind: part.kind, lines: Array(lines.prefix(part.lines.upperBound))))
        }
        return LyricSheet(sections: sections)
    }

    private static func refined(_ sheet: LyricSheet, to plan: LyricPlan, fit: Bool) -> LyricSheet {
        guard fit else { return sheet }
        let lines = sheet.sections.flatMap(\.lines)
        var pool = lines.makeIterator()
        return LyricSheet(sections: plan.parts.map { part in
            LyricSheet.Section(kind: part.kind, lines: (0..<part.lines.upperBound).compactMap { _ in pool.next() })
        }.filter { !$0.lines.isEmpty })
    }

    /// Streams the sheet a few characters at a time with the rhythm of the real model: a pause before the first
    /// words, a steady run within a line and a breath between sections.
    private static func stream(_ sheet: LyricSheet) -> AsyncThrowingStream<LyricSheet, Error> {
        let (stream, continuation) = AsyncThrowingStream<LyricSheet, Error>.makeStream()
        let task = Task.detached {
            do {
                try await Task.sleep(for: .milliseconds(1_050))
                var written = LyricSheet()
                for section in sheet.sections {
                    written.sections.append(LyricSheet.Section(kind: section.kind, lines: []))
                    continuation.yield(written)
                    try await Task.sleep(for: .milliseconds(260))
                    for line in section.lines {
                        written.sections[written.sections.count - 1].lines.append("")
                        var index = line.startIndex
                        while index < line.endIndex {
                            let next = line.index(index, offsetBy: 3, limitedBy: line.endIndex) ?? line.endIndex
                            written.sections[written.sections.count - 1].lines[written.sections[written.sections.count - 1].lines.count - 1]
                                += line[index..<next]
                            index = next
                            continuation.yield(written)
                            try await Task.sleep(for: .milliseconds(42))
                        }
                        try await Task.sleep(for: .milliseconds(120))
                    }
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { _ in task.cancel() }
        return stream
    }

    private struct Book {
        let verses: [[String]]
        let preChorus: [String]
        let chorus: [String]
        let bridge: [String]
        let outro: [String]
        let hook: [String]
    }

    private static let books = [
        Book(verses: [["Streetlights hum a borrowed tune", "Neon pooling on the avenue",
                       "I keep your echo in my coat", "A spark I never quite let go"],
                      ["Taxis paint the rain in gold", "Every window holds a story told",
                       "The bassline shivers through the floor", "And pulls me further than before"]],
             preChorus: ["Hold on, the night is turning", "Every signal says it’s burning"],
             chorus: ["We run where the wires glow", "Faster than the radio",
                      "Call my name and I will follow", "Through the city into tomorrow"],
             bridge: ["Static on the overpass", "Moments made of light and glass",
                      "If the morning finds us here", "Let it find us without fear"],
             outro: ["Fading out on the avenue", "Still humming that borrowed tune"],
             hook: ["We run where the wires glow", "Faster than the radio", "Call my name and I will follow"]),
        Book(verses: [["Rain draws maps along the glass", "The kettle sings and the hours pass",
                       "A paperback with folded leaves", "A sweater pulled down past my sleeves"],
                      ["The record skips on the second side", "I let it play, I let it slide",
                       "The streetlamp flickers into blue", "And every quiet sounds like you"]],
             preChorus: ["Slow down, the clouds are drifting", "Something soft is shifting"],
             chorus: ["Stay a while in the amber light", "Let the Sunday settle into night",
                      "Nothing waiting, nowhere to be", "Just the rain, the room and me"],
             bridge: ["Fold the hours like a letter", "Keep the warmth, forget the weather",
                      "If the window fogs again", "Write your name and let it rain"],
             outro: ["Rain is drawing maps again", "Slow and soft, the way it’s been"],
             hook: ["Stay a while in the amber light", "Let the Sunday settle into night", "Just the rain, the room and me"]),
        Book(verses: [["Morning breaks along the ridge", "Fire catching on the bridge",
                       "Every step a drum of stone", "Carrying the long way home"],
                      ["Rivers rise to meet the sky", "Wings of silver passing by",
                       "Ancient voices in the pine", "Calling out across the line"]],
             preChorus: ["Higher, the light is climbing", "Somewhere a bell is chiming"],
             chorus: ["Lift me over the valley floor", "Show me the shore I was searching for",
                      "Let the thunder carry my name", "I will never be the same"],
             bridge: ["Hold the silence, hold the flame", "Every echo knows my name",
                      "When the dust has settled down", "We will stand on higher ground"],
             outro: ["Morning settles on the ridge", "Quiet now beyond the bridge"],
             hook: ["Lift me over the valley floor", "Show me the shore I was searching for", "I will never be the same"]),
    ]

    // MARK: Covers

    /// The art direction comes from canned specs shaped by the tags (and nudged by the musician's words). Covers are
    /// drawn automatically by a stand-in for `ImageCreator`: the source sleeve re-pressed in the plan's inks with a
    /// clean finish, one every second or so, so the crate fills as it would.
    static let coverEngine = CoverEngine(
        prepare: {
            try? await Task.sleep(for: .milliseconds(300))
            return .automatic
        },
        direct: { brief, steering in
            try await Task.sleep(for: .milliseconds(1_100))
            return nudged(cannedSpec(for: brief), by: steering.trimmedNudge)
        },
        generate: { plan, _, limit in
            let (stream, continuation) = AsyncThrowingStream<CoverEngine.Image, Error>.makeStream()
            let task = Task.detached {
                for index in 0..<limit {
                    try? await Task.sleep(for: .milliseconds(900))
                    guard !Task.isCancelled else { break }
                    var spec = plan.source.spec
                    spec.texture = .clean
                    if let image = CoverPress.render(spec, seed: plan.source.seed &+ UInt64(index + 1), variant: (index + 1) % CoverPress.variants) {
                        continuation.yield(CoverEngine.Image(image: image))
                    }
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
            return stream
        })

    /// A canned direction from the tags and description alone, for the stand-in and tests. Deterministic, so the same
    /// brief keeps the same direction.
    static func cannedSpec(for brief: CoverBrief) -> CoverSpec {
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

    /// A "more like…" nudge read the simple way: words naming a motif, palette, mood or texture choose it.
    static func nudged(_ spec: CoverSpec, by nudge: String) -> CoverSpec {
        guard !nudge.isEmpty else { return spec }
        var spec = spec
        let words = Set(nudge.lowercased().split(whereSeparator: { !$0.isLetter }).map(String.init))
        let motifWords: [(Set<String>, CoverSpec.Motif)] = [
            (["sea", "ocean", "seaside", "waves", "beach"], .sea), (["city", "street", "streets", "neon"], .city),
            (["mountain", "mountains", "valley", "hills"], .mountains), (["flower", "flowers", "bloom", "garden"], .bloom),
            (["space", "planet", "cosmic"], .planet), (["rain", "storm"], .rain), (["moon", "night"], .moon),
            (["sun", "sunset", "sunrise"], .sun), (["stars", "constellation"], .stars),
        ]
        for (keys, motif) in motifWords where !keys.isDisjoint(with: words) {
            spec.motif = motif
            if !motif.suits(spec.composition) { spec.composition = motif.naturalComposition }
            break
        }
        let paletteWords: [(Set<String>, CoverPalette)] = [
            (["warm", "fire", "ember", "orange", "gold"], .emberGlow), (["green", "forest", "moss"], .moss),
            (["paper", "ink", "minimal", "white"], .paperInk), (["pink", "pastel", "soft"], .haze),
            (["blue", "cold", "cobalt"], .cobaltNight), (["red", "rust", "desert"], .rust),
        ]
        for (keys, palette) in paletteWords where !keys.isDisjoint(with: words) {
            spec.palette = palette
            break
        }
        spec.caption = spec.subject.isEmpty ? spec.caption : "\(spec.subject), \(nudge.lowercased().prefix(40))"
        return spec
    }
}
#endif
