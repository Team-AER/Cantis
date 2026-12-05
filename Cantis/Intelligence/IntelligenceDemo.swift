#if DEBUG
import CoreGraphics
import Foundation

/// Debug-only stand-ins for Apple Intelligence, so the lyric ink and cover develop can be seen on simulators and Macs
/// without it. Launch with `--ui-demo-intelligence` (always with `--ui-layout-audit` on the Mac). `LyricWriter` then
/// streams canned lyrics shaped by the take's length at about the pace of the on-device model, and `CoverArtist`
/// imagines a concept from the tags and draws procedural covers, one every two seconds or so. Nothing here ships:
/// Release builds compile it out, and without the argument the real path runs.
///
/// `--ui-demo-intelligence-issue <kind>` makes both report that `IntelligenceIssue.Kind` instead (for example
/// `appleIntelligenceOff` or `imagesNotSupported`), to check the unavailable states.
enum IntelligenceDemo {
    static var isEnabled: Bool { ProcessInfo.processInfo.arguments.contains("--ui-demo-intelligence") }

    /// The issue a launch argument asks the stand-ins to report.
    static var forcedIssue: IntelligenceIssue? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--ui-demo-intelligence-issue"), index + 1 < arguments.count,
              let kind = IntelligenceIssue.Kind(rawValue: arguments[index + 1]) else { return nil }
        return IntelligenceIssue(kind)
    }

    // MARK: Lyrics

    static let lyricEngine = LyricEngine(
        availability: {
            if let issue = forcedIssue, ![.imagesNotSupported, .imagesUnavailable, .imagesNeedPerson].contains(issue.kind) {
                return .unavailable(issue)
            }
            return .available
        },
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

    static let coverEngine = CoverEngine(
        prepare: {
            try? await Task.sleep(for: .milliseconds(300))
            if let issue = forcedIssue {
                switch issue.kind {
                case .imagesNotSupported: return (.playgroundOnly(issue), CoverArtist.Style.all)
                default: return (.unavailable(issue), CoverArtist.Style.all)
                }
            }
            return (.automatic, CoverArtist.Style.all)
        },
        concept: { brief in
            try await Task.sleep(for: .milliseconds(1_150))
            return CoverConcept.fallback(for: brief)
        },
        images: { concept, brief, style, limit in
            let (stream, continuation) = AsyncThrowingStream<CoverEngine.Image, Error>.makeStream()
            let seed = UInt64(truncatingIfNeeded: (brief.title + concept.summary).utf8.reduce(1469598103934665603 as UInt64) {
                ($0 ^ UInt64($1)) &* 1099511628211
            })
            let task = Task.detached {
                do {
                    try await Task.sleep(for: .milliseconds(900))
                    for index in 0..<limit {
                        try await Task.sleep(for: .milliseconds(1_500 + (index % 2) * 650))
                        let image = DemoCover.draw(seed: seed &+ UInt64(index) &* 0x9E3779B97F4A7C15, index: index,
                                                   tags: brief.tags, style: style)
                        if let image { continuation.yield(CoverEngine.Image(image: image)) }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
            return stream
        })
}

/// Procedural stand-in covers: painterly gradient scenes in a palette chosen by the tags, varied by the candidate.
/// Drawn with Core Graphics, no bundled art.
enum DemoCover {
    struct Palette {
        let top: (Double, Double, Double)
        let bottom: (Double, Double, Double)
        let sun: (Double, Double, Double)
        let far: (Double, Double, Double)
        let near: (Double, Double, Double)
    }

    static func palette(for tags: [String]) -> Palette {
        let tags = Set(tags.map { $0.lowercased() })
        if !tags.isDisjoint(with: ["electronic", "synth", "driving", "dance"]) {
            return Palette(top: (0.10, 0.05, 0.28), bottom: (0.86, 0.24, 0.52), sun: (1.0, 0.62, 0.36),
                           far: (0.42, 0.16, 0.50), near: (0.08, 0.05, 0.20))
        }
        if !tags.isDisjoint(with: ["lofi", "jazz", "intimate", "chill"]) {
            return Palette(top: (0.06, 0.11, 0.22), bottom: (0.33, 0.48, 0.55), sun: (1.0, 0.76, 0.42),
                           far: (0.22, 0.31, 0.40), near: (0.07, 0.10, 0.16))
        }
        if !tags.isDisjoint(with: ["cinematic", "orchestral", "uplifting"]) {
            return Palette(top: (0.17, 0.24, 0.40), bottom: (0.95, 0.76, 0.48), sun: (1.0, 0.93, 0.74),
                           far: (0.45, 0.50, 0.62), near: (0.13, 0.16, 0.24))
        }
        if !tags.isDisjoint(with: ["ambient", "meditative"]) {
            return Palette(top: (0.38, 0.47, 0.46), bottom: (0.83, 0.88, 0.82), sun: (0.98, 0.97, 0.90),
                           far: (0.58, 0.66, 0.63), near: (0.27, 0.34, 0.33))
        }
        // Cantis's own inks.
        return Palette(top: (0.03, 0.06, 0.20), bottom: (0.12, 0.36, 1.0), sun: (1.0, 0.36, 0.61),
                       far: (0.16, 0.25, 0.62), near: (0.03, 0.04, 0.09))
    }

    static func draw(seed: UInt64, index: Int, tags: [String], style: CoverArtist.Style, side: Int = 768) -> CGImage? {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        var random = SeededRandom(seed: seed)
        let base = palette(for: tags)
        // Each candidate leans the palette a little warmer or cooler.
        let lean = (Double(index) - 1.5) * 0.06
        let palette = Palette(top: shift(base.top, lean), bottom: shift(base.bottom, -lean), sun: base.sun,
                              far: shift(base.far, lean), near: base.near)
        let size = CGFloat(side)
        context.interpolationQuality = .high
        // Core Graphics draws with y up; flip so compositions read top-down.
        context.translateBy(x: 0, y: size)
        context.scaleBy(x: 1, y: -1)

        let sketch = style == .sketch
        let flat = style == .animation
        if sketch {
            context.setFillColor(rgb((0.93, 0.91, 0.86)))
            context.fill(CGRect(x: 0, y: 0, width: size, height: size))
        } else {
            fillGradient(context, from: palette.top, to: palette.bottom, rect: CGRect(x: 0, y: 0, width: size, height: size), flat: flat)
        }

        switch index % 4 {
        case 0: horizon(context, size: size, palette: palette, random: &random, sketch: sketch, flat: flat)
        case 1: orbit(context, size: size, palette: palette, random: &random, sketch: sketch, flat: flat)
        case 2: dunes(context, size: size, palette: palette, random: &random, sketch: sketch, flat: flat)
        default: bloom(context, size: size, palette: palette, random: &random, sketch: sketch, flat: flat)
        }

        grain(context, size: size, random: &random, amount: sketch ? 9_000 : 6_500, dark: sketch)
        return context.makeImage()
    }

    // MARK: Compositions

    private static func horizon(_ c: CGContext, size: CGFloat, palette: Palette, random: inout SeededRandom, sketch: Bool, flat: Bool) {
        let sunCenter = CGPoint(x: size * (0.35 + 0.3 * random.unit()), y: size * 0.42)
        let radius = size * (0.15 + 0.05 * random.unit())
        disc(c, center: sunCenter, radius: radius, color: palette.sun, glow: !sketch, sketch: sketch)
        for layer in 0..<4 {
            let depth = Double(layer) / 3
            let color = mix(palette.far, palette.near, depth)
            let baseline = size * (0.52 + 0.11 * CGFloat(layer))
            let path = CGMutablePath()
            path.move(to: CGPoint(x: 0, y: size))
            path.addLine(to: CGPoint(x: 0, y: baseline))
            var x: CGFloat = 0
            while x <= size {
                let peak = size * (0.04 + 0.08 * CGFloat(random.unit())) * CGFloat(1 - depth * 0.3)
                let next = x + size * (0.12 + 0.14 * CGFloat(random.unit()))
                path.addQuadCurve(to: CGPoint(x: next, y: baseline - peak * 0.2),
                                  control: CGPoint(x: (x + next) / 2, y: baseline - peak))
                x = next
            }
            path.addLine(to: CGPoint(x: size, y: size))
            path.closeSubpath()
            shape(c, path: path, color: color, sketch: sketch, flat: flat, light: palette.sun)
        }
        if !sketch {
            // The sun's path on still water at the foot.
            c.setBlendMode(.screen)
            for line in 0..<9 {
                let y = size * (0.86 + 0.014 * CGFloat(line))
                let width = radius * (1.4 - 0.12 * CGFloat(line))
                c.setFillColor(rgb(palette.sun, alpha: 0.18))
                c.fill(CGRect(x: sunCenter.x - width / 2, y: y, width: width, height: size * 0.004))
            }
            c.setBlendMode(.normal)
        }
    }

    private static func orbit(_ c: CGContext, size: CGFloat, palette: Palette, random: inout SeededRandom, sketch: Bool, flat: Bool) {
        let center = CGPoint(x: size * (0.45 + 0.1 * random.unit()), y: size * (0.48 + 0.08 * random.unit()))
        if !sketch {
            for _ in 0..<90 {
                let point = CGPoint(x: size * random.unit(), y: size * random.unit())
                let r = size * 0.0012 * (1 + 2 * random.unit())
                c.setFillColor(rgb((1, 1, 1), alpha: 0.25 + 0.5 * random.unit()))
                c.fillEllipse(in: CGRect(x: point.x - r, y: point.y - r, width: 2 * r, height: 2 * r))
            }
        }
        for ring in 0..<6 {
            let r = size * (0.2 + 0.07 * CGFloat(ring))
            c.saveGState()
            c.translateBy(x: center.x, y: center.y)
            c.scaleBy(x: 1, y: 0.34)
            c.rotate(by: -0.28)
            c.setStrokeColor(rgb(sketch ? (0.15, 0.15, 0.17) : mix(palette.sun, palette.bottom, Double(ring) / 6),
                                 alpha: sketch ? 0.55 : 0.55 - 0.06 * Double(ring)))
            c.setLineWidth(size * (sketch ? 0.0025 : 0.004))
            c.strokeEllipse(in: CGRect(x: -r, y: -r, width: 2 * r, height: 2 * r))
            c.restoreGState()
        }
        let radius = size * 0.17
        if sketch {
            hatchDisc(c, center: center, radius: radius, size: size)
        } else {
            c.saveGState()
            c.setShadow(offset: .zero, blur: size * 0.08, color: rgb(palette.sun, alpha: 0.7))
            c.addEllipse(in: CGRect(x: center.x - radius, y: center.y - radius, width: 2 * radius, height: 2 * radius))
            c.clip()
            let colors = [rgb(palette.sun), rgb(mix(palette.sun, palette.far, 0.6)), rgb(palette.near)] as CFArray
            if let gradient = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: colors,
                                         locations: flat ? [0, 0.55, 0.56] : [0, 0.5, 1]) {
                c.drawRadialGradient(gradient, startCenter: CGPoint(x: center.x - radius * 0.4, y: center.y - radius * 0.4),
                                     startRadius: 0, endCenter: center, endRadius: radius * 1.05, options: [])
            }
            c.restoreGState()
        }
    }

    private static func dunes(_ c: CGContext, size: CGFloat, palette: Palette, random: inout SeededRandom, sketch: Bool, flat: Bool) {
        let moon = CGPoint(x: size * (0.62 + 0.15 * random.unit()), y: size * 0.24)
        disc(c, center: moon, radius: size * 0.08, color: palette.sun, glow: !sketch, sketch: sketch)
        if !sketch {
            c.setFillColor(rgb(palette.top))
            c.fillEllipse(in: CGRect(x: moon.x - size * 0.05, y: moon.y - size * 0.1, width: size * 0.16, height: size * 0.16))
        }
        for band in 0..<6 {
            let depth = Double(band) / 5
            let baseline = size * (0.42 + 0.1 * CGFloat(band))
            let amplitude = size * (0.03 + 0.03 * CGFloat(random.unit()))
            let phase = CGFloat(random.unit()) * .pi * 2
            let path = CGMutablePath()
            path.move(to: CGPoint(x: 0, y: size))
            for step in 0...48 {
                let x = size * CGFloat(step) / 48
                let y = baseline + amplitude * sin(phase + x / size * .pi * 2.4) + amplitude * 0.4 * sin(phase * 2 + x / size * .pi * 6)
                path.addLine(to: CGPoint(x: x, y: y))
            }
            path.addLine(to: CGPoint(x: size, y: size))
            path.closeSubpath()
            shape(c, path: path, color: mix(palette.bottom, palette.near, 0.25 + 0.75 * depth), sketch: sketch, flat: flat,
                  light: palette.sun)
        }
    }

    private static func bloom(_ c: CGContext, size: CGFloat, palette: Palette, random: inout SeededRandom, sketch: Bool, flat: Bool) {
        let center = CGPoint(x: size / 2, y: size * (0.5 + 0.06 * random.unit()))
        let petals = 9 + Int(random.unit() * 4)
        for ring in (0..<3).reversed() {
            let length = size * (0.2 + 0.1 * CGFloat(ring))
            let width = length * 0.36
            for petal in 0..<petals {
                let angle = CGFloat(petal) / CGFloat(petals) * .pi * 2 + CGFloat(ring) * 0.33
                c.saveGState()
                c.translateBy(x: center.x, y: center.y)
                c.rotate(by: angle)
                let path = CGMutablePath()
                path.move(to: .zero)
                path.addQuadCurve(to: CGPoint(x: length, y: 0), control: CGPoint(x: length * 0.5, y: -width))
                path.addQuadCurve(to: .zero, control: CGPoint(x: length * 0.5, y: width))
                let color = mix(palette.sun, palette.far, 0.2 + 0.3 * Double(ring))
                shape(c, path: path, color: color, sketch: sketch, flat: flat, light: palette.sun, alpha: 0.82)
                c.restoreGState()
            }
        }
        disc(c, center: center, radius: size * 0.06, color: palette.near, glow: false, sketch: sketch)
    }

    // MARK: Brushes

    private static func shape(_ c: CGContext, path: CGPath, color: (Double, Double, Double), sketch: Bool, flat: Bool,
                              light: (Double, Double, Double), alpha: Double = 1) {
        if sketch {
            c.saveGState()
            c.addPath(path)
            c.clip()
            let box = path.boundingBoxOfPath
            c.setStrokeColor(rgb((0.14, 0.14, 0.16), alpha: 0.5))
            c.setLineWidth(1.1)
            var x = box.minX - box.height
            while x < box.maxX {
                c.move(to: CGPoint(x: x, y: box.maxY))
                c.addLine(to: CGPoint(x: x + box.height, y: box.minY))
                x += 7
            }
            c.strokePath()
            c.restoreGState()
            c.addPath(path)
            c.setStrokeColor(rgb((0.1, 0.1, 0.12), alpha: 0.85))
            c.setLineWidth(1.6)
            c.strokePath()
            return
        }
        c.saveGState()
        c.addPath(path)
        c.clip()
        let box = path.boundingBoxOfPath
        let lit = mix(color, light, flat ? 0.28 : 0.16)
        let colors = [rgb(lit, alpha: alpha), rgb(color, alpha: alpha)] as CFArray
        if let gradient = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: colors,
                                     locations: flat ? [0.32, 0.33] : [0, 1]) {
            c.drawLinearGradient(gradient, start: CGPoint(x: box.midX, y: box.minY), end: CGPoint(x: box.midX, y: box.maxY), options: [])
        }
        c.restoreGState()
        if flat {
            c.addPath(path)
            c.setStrokeColor(rgb(mix(color, (0, 0, 0), 0.5), alpha: 0.6))
            c.setLineWidth(2.4)
            c.strokePath()
        }
    }

    private static func disc(_ c: CGContext, center: CGPoint, radius: CGFloat, color: (Double, Double, Double), glow: Bool, sketch: Bool) {
        if sketch {
            hatchDisc(c, center: center, radius: radius, size: radius * 6)
            return
        }
        c.saveGState()
        if glow { c.setShadow(offset: .zero, blur: radius * 0.9, color: rgb(color, alpha: 0.85)) }
        c.setFillColor(rgb(color))
        c.fillEllipse(in: CGRect(x: center.x - radius, y: center.y - radius, width: 2 * radius, height: 2 * radius))
        c.restoreGState()
    }

    private static func hatchDisc(_ c: CGContext, center: CGPoint, radius: CGFloat, size: CGFloat) {
        let rect = CGRect(x: center.x - radius, y: center.y - radius, width: 2 * radius, height: 2 * radius)
        c.saveGState()
        c.addEllipse(in: rect)
        c.clip()
        c.setFillColor(rgb((0.12, 0.36, 1.0), alpha: 0.35))
        c.fill(rect)
        c.setStrokeColor(rgb((0.12, 0.12, 0.14), alpha: 0.55))
        c.setLineWidth(1)
        var y = rect.minY
        while y < rect.maxY {
            c.move(to: CGPoint(x: rect.minX, y: y))
            c.addLine(to: CGPoint(x: rect.maxX, y: y + radius * 0.2))
            y += 5
        }
        c.strokePath()
        c.restoreGState()
        c.setStrokeColor(rgb((0.1, 0.1, 0.12), alpha: 0.9))
        c.setLineWidth(1.6)
        c.strokeEllipse(in: rect)
    }

    private static func fillGradient(_ c: CGContext, from top: (Double, Double, Double), to bottom: (Double, Double, Double),
                                     rect: CGRect, flat: Bool) {
        let colors = [rgb(top), rgb(mix(top, bottom, 0.55)), rgb(bottom)] as CFArray
        guard let gradient = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: colors,
                                        locations: flat ? [0, 0.6, 1] : [0, 0.55, 1]) else { return }
        c.drawLinearGradient(gradient, start: CGPoint(x: rect.midX, y: rect.minY), end: CGPoint(x: rect.midX, y: rect.maxY), options: [])
    }

    private static func grain(_ c: CGContext, size: CGFloat, random: inout SeededRandom, amount: Int, dark: Bool) {
        for _ in 0..<amount {
            let point = CGPoint(x: size * random.unit(), y: size * random.unit())
            let light = random.unit() > 0.5
            c.setFillColor(rgb(light && !dark ? (1, 1, 1) : (0, 0, 0), alpha: 0.05 + 0.05 * random.unit()))
            c.fill(CGRect(x: point.x, y: point.y, width: 1.3, height: 1.3))
        }
    }

    private static func shift(_ color: (Double, Double, Double), _ amount: Double) -> (Double, Double, Double) {
        (min(1, max(0, color.0 + amount)), color.1, min(1, max(0, color.2 - amount)))
    }

    private static func mix(_ a: (Double, Double, Double), _ b: (Double, Double, Double), _ t: Double) -> (Double, Double, Double) {
        (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, a.2 + (b.2 - a.2) * t)
    }

    private static func rgb(_ color: (Double, Double, Double), alpha: Double = 1) -> CGColor {
        CGColor(srgbRed: color.0, green: color.1, blue: color.2, alpha: alpha)
    }
}

/// A small deterministic generator, so a brief keeps its stand-in covers across launches.
struct SeededRandom {
    private var state: UInt64

    init(seed: UInt64) { state = seed == 0 ? 0x9E3779B97F4A7C15 : seed }

    mutating func next() -> UInt64 {
        state ^= state << 13
        state ^= state >> 7
        state ^= state << 17
        return state
    }

    mutating func unit() -> Double { Double(next() >> 11) / Double(1 << 53) }
}
#endif
