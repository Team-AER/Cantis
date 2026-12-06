import CoreGraphics
import CoreImage
import Foundation

/// Cantis's own press: renders a `CoverSpec` as a printed record sleeve, deterministically, on any device. Shared by
/// the Mac and iPhone/iPad apps.
///
/// Sleeves belong to the same family as the studio's preset prints (`RecordSleeve`): flat spot inks from the studio's
/// palette, hard edges, big geometric shapes and plenty of paper. Each motif is abstracted the way a poster designer
/// would draw it (rain as a rhythm of dashes, a city as blocks and windows on a grid, the sea as horizon bands, a planet
/// as one disc and an offset ring) and the mood decides which ink is the ground, which draws the motif and how dense
/// the marks are. The four variants are four different layouts of the same direction, not one layout jittered: a bold
/// close-up that bleeds off the sleeve, a sparse one with a lot of negative space, a repeat, and an off-centre motif
/// on a big colour field shaped by the composition. The seed moves details within a layout.
///
/// The finish is printed into the ink layers rather than laid over a picture: risograph inks overprint and sit a hair
/// off register, a halftone screens one ink only, and every sleeve gets a fine paper grain. There is no blur and no
/// photographic gradient; a dreamy mood may print one stepped blend.
///
/// `treat(_:with:seed:)` gives any image (a painted cover from Image Playground, or a photo the musician chose) a
/// finish in the spec's inks, so it sits in the studio like a Cantis pressing. Neither ever draws lettering or people.
enum CoverPress {
    /// Sleeves are pressed at this many pixels on a side: enough for Now Playing and exported artwork.
    static let side = 1024
    /// How many layouts each spec has: bold, sparse, repeat and colour field.
    static let variants = 4

    /// Presses a sleeve. Safe to call off the main actor.
    static func render(_ spec: CoverSpec, seed: UInt64, variant: Int, side: Int = side) -> CGImage? {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
              let context = CGContext(data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0, space: space,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
        let size = CGFloat(side)
        context.interpolationQuality = .high
        context.setShouldAntialias(true)
        // Draw top-down in a unit square.
        context.translateBy(x: 0, y: size)
        context.scaleBy(x: size, y: -size)
        let layout = Sheet.Layout(rawValue: ((variant % variants) + variants) % variants) ?? .bold
        var sheet = Sheet(context: context, spec: spec, inks: SpotInks(spec), random: PressRandom(seed: seed ^ spec.hashSeed),
                          layout: layout, pixel: 1 / size)
        sheet.print()
        guard let art = context.makeImage() else { return nil }
        return Finish.apply(spec.texture, to: art, seed: seed) ?? art
    }

    /// Gives an image the studio's print finish in the spec's inks.
    static func treat(_ image: CGImage, with spec: CoverSpec, seed: UInt64 = 1) -> CGImage? {
        Finish.treat(image, inks: Inks(spec), texture: spec.texture == .clean ? .grain : spec.texture, seed: seed, side: side)
    }
}

// MARK: Spot inks under a mood

/// The sleeve's flat inks: which of the palette's four is the ground, the colour field, the motif, its second ink and
/// the fine detail, and how dense the marks are. The mood decides.
struct SpotInks {
    var ground: CoverInk
    var field: CoverInk
    var primary: CoverInk
    var secondary: CoverInk
    var key: CoverInk
    /// How many marks a pattern makes, around 1.
    var density: Double
    /// Prints the ground as a stepped blend (a split fountain), for dreamy sleeves.
    var blend: Bool

    var lightGround: Bool { ground.luminance > 0.5 }

    init(_ spec: CoverSpec) {
        let s = spec.palette.spot
        blend = false
        switch spec.mood {
        case .nocturnal:
            ground = s.dark; field = s.hero; primary = s.light; secondary = s.accent; key = s.light; density = 0.9
        case .golden:
            ground = s.light.mixed(with: .gold, 0.3); field = s.accent; primary = s.hero; secondary = s.dark; key = s.dark
            density = 1
        case .bright:
            ground = s.hero == s.dark ? s.light : s.hero; field = s.light; primary = s.hero == s.dark ? s.dark : s.light
            secondary = s.accent; key = s.hero == s.dark ? s.dark : s.light; density = 1
        case .hushed:
            ground = s.light; field = s.light.mixed(with: s.hero, 0.2); primary = s.hero; secondary = s.accent; key = s.dark
            density = 0.55
        case .stormy:
            ground = s.dark; field = s.dark.mixed(with: s.hero, 0.6); primary = s.light; secondary = s.hero; key = s.light
            density = 1.35
        case .dreamy:
            ground = s.light; field = s.accent.mixed(with: s.light, 0.35); primary = s.hero; secondary = s.accent; key = s.dark
            density = 0.75; blend = true
        }
        // A pale hero ink (blush, sand) can't draw on paper: it becomes the ground and the dark draws instead.
        if primary.distance(to: ground) < 0.3, s.hero.luminance > 0.6 {
            ground = s.hero; primary = s.dark; field = s.hero.mixed(with: s.dark, 0.18)
        }
        if secondary == primary { secondary = s.accent == primary ? s.hero : s.accent }
    }
}

extension CoverInk {
    /// How far apart two inks look, roughly: RGB distance weighted towards lightness.
    func distance(to other: CoverInk) -> Double {
        let dr = red - other.red, dg = green - other.green, db = blue - other.blue
        return (0.3 * dr * dr + 0.45 * dg * dg + 0.25 * db * db).squareRoot() + abs(luminance - other.luminance) * 0.5
    }
}

// MARK: The sheet

/// One sleeve being printed, in unit coordinates with y down. Every mark is a flat path in one spot ink.
private struct Sheet {
    enum Layout: Int { case bold, sparse, pattern, field }
    enum Role { case ground, field, primary, secondary, key }

    let context: CGContext
    let spec: CoverSpec
    let inks: SpotInks
    var random: PressRandom
    let layout: Layout
    let pixel: CGFloat
    /// The inks the motif prints in, fitted to whatever it sits on.
    var tone: [Role: CoverInk] = [:]

    var c: CGContext { context }

    init(context: CGContext, spec: CoverSpec, inks: SpotInks, random: PressRandom, layout: Layout, pixel: CGFloat) {
        self.context = context
        self.spec = spec
        self.inks = inks
        self.random = random
        self.layout = layout
        self.pixel = pixel
        tone = [.ground: inks.ground, .field: inks.field, .primary: inks.primary, .secondary: inks.secondary, .key: inks.key]
    }

    mutating func print() {
        ground()
        switch layout {
        case .bold: bold()
        case .sparse: sparse()
        case .pattern: pattern()
        case .field: colourField()
        }
    }

    // MARK: Inks and printing

    func ink(_ role: Role) -> CoverInk { tone[role] ?? inks.primary }

    /// Each drum sits a hair off register in a riso print.
    func registration(_ role: Role) -> CGSize {
        guard spec.texture == .riso else { return .zero }
        switch role {
        case .ground: return .zero
        case .field: return CGSize(width: -0.0022, height: 0.0016)
        case .primary: return .zero
        case .secondary: return CGSize(width: 0.0034, height: -0.0024)
        case .key: return CGSize(width: 0.0014, height: 0.0028)
        }
    }

    /// The ink a halftone screens: one only.
    var screened: Role { layout == .field ? .field : .secondary }

    /// Prints a path in one ink. Riso inks overprint (multiply) on light grounds; the second ink always does.
    func paint(_ path: CGPath, _ role: Role, overprint: Bool = false) {
        let color = ink(role)
        c.saveGState()
        let offset = registration(role)
        c.translateBy(x: offset.width, y: offset.height)
        let multiplies = inks.lightGround && color.luminance < 0.82 && role != .ground
            && (overprint || spec.texture == .riso)
        if multiplies { c.setBlendMode(.multiply) }
        if spec.texture == .halftone && role == screened {
            c.addPath(path)
            c.clip()
            screen(path.boundingBoxOfPath, color)
        } else {
            c.addPath(path)
            c.setFillColor(color.cgColor)
            c.fillPath()
        }
        c.restoreGState()
    }

    /// A fine dot screen at 45° in one ink, like a single halftone plate.
    func screen(_ rect: CGRect, _ color: CoverInk) {
        let pitch: CGFloat = 0.0105
        let radius = pitch * 0.4
        c.setFillColor(color.cgColor)
        let angle = CGFloat.pi / 4
        let (cosA, sinA) = (cos(angle), sin(angle))
        let reach = (rect.width + rect.height) * 0.75 + pitch
        let center = CGPoint(x: rect.midX, y: rect.midY)
        var u = -reach
        while u <= reach {
            var v = -reach
            while v <= reach {
                let x = center.x + u * cosA - v * sinA
                let y = center.y + u * sinA + v * cosA
                if x > rect.minX - radius, x < rect.maxX + radius, y > rect.minY - radius, y < rect.maxY + radius {
                    c.addEllipse(in: CGRect(x: x - radius, y: y - radius, width: radius * 2, height: radius * 2))
                }
                v += pitch
            }
            u += pitch
        }
        c.fillPath()
    }

    /// Picks motif inks that read on every surface they cross.
    mutating func fit(on surfaces: [CoverInk]) {
        let candidates = [inks.primary, inks.secondary, inks.key, inks.field, inks.ground, spec.palette.spot.hero,
                          spec.palette.spot.accent, spec.palette.spot.light, spec.palette.spot.dark]
        func reads(_ ink: CoverInk) -> Double { surfaces.map { ink.distance(to: $0) }.min() ?? 1 }
        func best(_ preferred: CoverInk, avoiding: [CoverInk] = []) -> CoverInk {
            if reads(preferred) >= 0.32 { return preferred }
            return candidates.filter { !avoiding.contains($0) }.max { reads($0) < reads($1) } ?? preferred
        }
        let primary = best(inks.primary)
        tone[.primary] = primary
        tone[.secondary] = best(inks.secondary, avoiding: [primary])
        tone[.key] = best(inks.key)
    }

    func stroked(_ path: CGPath, _ width: CGFloat, cap: CGLineCap = .butt) -> CGPath {
        path.copy(strokingWithWidth: width, lineCap: cap, lineJoin: .miter, miterLimit: 4)
    }

    func disc(_ center: CGPoint, _ radius: CGFloat) -> CGPath {
        CGPath(ellipseIn: CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2), transform: nil)
    }

    func box(_ x: CGFloat, _ y: CGFloat, _ w: CGFloat, _ h: CGFloat) -> CGPath {
        CGPath(rect: CGRect(x: x, y: y, width: w, height: h), transform: nil)
    }

    func polygon(_ points: [CGPoint]) -> CGPath {
        let path = CGMutablePath()
        path.addLines(between: points)
        path.closeSubpath()
        return path
    }

    func line(_ a: CGPoint, _ b: CGPoint) -> CGPath {
        let path = CGMutablePath()
        path.move(to: a)
        path.addLine(to: b)
        return path
    }

    /// Runs `body` with drawing clipped to `rect`.
    func clipped(to rect: CGRect, _ body: () -> Void) {
        c.saveGState()
        c.clip(to: rect)
        body()
        c.restoreGState()
    }

    /// Runs `body` with drawing clipped outside `path`.
    func cutting(_ path: CGPath, _ body: () -> Void) {
        c.saveGState()
        c.addRect(CGRect(x: -1, y: -1, width: 3, height: 3))
        c.addPath(path)
        c.clip(using: .evenOdd)
        body()
        c.restoreGState()
    }

    mutating func unit() -> CGFloat { CGFloat(random.unit()) }
    mutating func between(_ a: CGFloat, _ b: CGFloat) -> CGFloat { a + (b - a) * unit() }
    mutating func pick<T>(_ options: [T]) -> T { options[Int(random.next() % UInt64(options.count))] }
    mutating func chance(_ p: Double) -> Bool { random.unit() < p }

    // MARK: Ground

    func ground() {
        c.setFillColor(inks.ground.cgColor)
        c.fill(CGRect(x: 0, y: 0, width: 1, height: 1))
        guard inks.blend else { return }
        // A split fountain printed in steps: the ground falls towards the field ink in flat bands.
        let steps = 7
        for step in 1...steps {
            let t = Double(step) / Double(steps)
            let y = 0.3 + 0.7 * CGFloat(step - 1) / CGFloat(steps)
            c.setFillColor(inks.ground.mixed(with: inks.field, t * 0.75).cgColor)
            c.fill(CGRect(x: 0, y: y, width: 1, height: 1 - y))
        }
    }

    // MARK: Layouts

    /// Motifs that stand on a line rather than float.
    var grounded: Bool { [.mountains, .city, .monolith, .sea].contains(spec.motif) }

    /// One motif, very large and off-centre, cropped by the sleeve's edge, with a small counterpoint.
    mutating func bold() {
        fit(on: [inks.ground])
        let left = chance(0.5)
        let center: CGPoint
        let size: CGFloat
        switch spec.motif {
        case .sun, .moon, .planet, .bloom:
            center = CGPoint(x: left ? between(0.24, 0.36) : between(0.64, 0.76), y: between(0.56, 0.7))
            size = between(1.05, 1.25)
        case .mountains:
            center = CGPoint(x: left ? 0.36 : 0.64, y: between(0.42, 0.5)); size = between(1.35, 1.55)
        case .city:
            center = CGPoint(x: left ? 0.34 : 0.66, y: between(0.5, 0.58)); size = between(1.2, 1.35)
        case .sea:
            center = CGPoint(x: 0.5, y: between(0.42, 0.52)); size = 1.2
        case .monolith:
            center = CGPoint(x: left ? between(0.3, 0.38) : between(0.62, 0.7), y: between(0.42, 0.5)); size = between(1.1, 1.25)
        case .rain:
            center = CGPoint(x: left ? 0.42 : 0.58, y: 0.5); size = 1.25
        case .stars:
            center = CGPoint(x: 0.5, y: 0.5); size = 1.1
        }
        motif(at: center, size: size, horizon: nil)
        // A small, sharp counterpoint far from the motif, for scale.
        if ![.stars, .rain, .sea].contains(spec.motif) { counterpoint(left: left) }
    }

    /// A small sharp dot far from the motif, for scale, on about half the sleeves.
    mutating func counterpoint(left: Bool) {
        let point = CGPoint(x: left ? between(0.8, 0.88) : between(0.12, 0.2), y: between(0.1, 0.18))
        if chance(0.55) { paint(disc(point, between(0.016, 0.026)), .secondary) }
    }

    /// A small motif at a third, a hairline and a lot of paper.
    mutating func sparse() {
        fit(on: [inks.ground])
        let left = chance(0.5)
        if spec.motif == .rain {
            // A narrow fall of dashes down one side, from the top edge.
            let x = left ? between(0.18, 0.26) : between(0.74, 0.82)
            rain(CGPoint(x: x, y: 0.36), between(0.16, 0.2), height: 0.76, columns: 4)
            paint(box(left ? x + 0.18 : x - 0.18 - 0.12, 0.86, 0.12, max(pixel * 2.5, 0.0035)), .key)
            return
        }
        let size = spec.motif == .stars ? between(0.36, 0.44) : between(0.22, 0.3)
        let x = left ? between(0.26, 0.34) : between(0.66, 0.74)
        let hairline = max(pixel * 2.5, 0.0035)
        let ruled = spec.composition == .horizon || (spec.composition == .field && grounded)
        switch ruled ? .horizon : spec.composition {
        case .horizon:
            let y = between(0.64, 0.74)
            paint(box(0, y, 1, hairline), .key)
            let center = grounded ? CGPoint(x: x, y: y - size * 0.45) : CGPoint(x: x, y: y - size * 0.62)
            motif(at: center, size: size, horizon: nil)
        case .fold:
            let a = between(0.62, 0.78), b = a - between(0.22, 0.34)
            paint(stroked(line(CGPoint(x: -0.1, y: left ? b : a), CGPoint(x: 1.1, y: left ? a : b)), hairline), .key)
            motif(at: CGPoint(x: x, y: between(0.28, 0.36)), size: size, horizon: nil)
        case .concentric:
            let center = CGPoint(x: 0.5, y: 0.5)
            paint(stroked(disc(center, between(0.36, 0.42)), hairline), .key)
            motif(at: CGPoint(x: x, y: between(0.3, 0.38)), size: size, horizon: nil)
        case .radial:
            let corner = CGPoint(x: left ? 1.02 : -0.02, y: 1.02)
            for index in 0..<3 {
                let angle = (left ? CGFloat.pi : 0) + (left ? 1 : -1) * (0.32 + CGFloat(index) * 0.18)
                let end = CGPoint(x: corner.x + cos(angle) * 1.6, y: corner.y - sin(angle) * 1.6)
                paint(stroked(line(corner, end), hairline), .key)
            }
            motif(at: CGPoint(x: x, y: between(0.28, 0.34)), size: size, horizon: nil)
        case .grid, .field:
            // Crop marks at the module corners, Swiss style.
            let module: CGFloat = 1 / 6
            for (mx, my) in [(1, 1), (5, 1), (1, 5), (5, 5)] {
                let p = CGPoint(x: CGFloat(mx) * module, y: CGFloat(my) * module)
                paint(box(p.x - 0.018, p.y - hairline / 2, 0.036, hairline), .key)
                paint(box(p.x - hairline / 2, p.y - 0.018, hairline, 0.036), .key)
            }
            motif(at: CGPoint(x: x, y: between(0.38, 0.62)), size: size, horizon: nil)
        }
        if ![.stars, .rain].contains(spec.motif) {
            let point = CGPoint(x: left ? between(0.78, 0.86) : between(0.14, 0.22), y: between(0.16, 0.24))
            paint(disc(point, 0.011), .secondary)
        }
    }

    /// The motif's colour field, shaped by the composition, with the motif off-centre on its edge.
    mutating func colourField() {
        let flip = chance(0.5)
        var anchor: CGPoint
        var horizon: CGFloat?
        let field: CGPath
        switch spec.composition {
        case .horizon:
            let y = between(0.54, 0.66)
            field = box(0, y, 1, 1.1 - y)
            anchor = CGPoint(x: flip ? between(0.28, 0.36) : between(0.64, 0.72), y: y)
            horizon = y
        case .fold:
            let a = between(0.4, 0.56), b = a + (flip ? 1 : -1) * between(0.22, 0.32)
            field = polygon([CGPoint(x: -0.05, y: a), CGPoint(x: 1.05, y: b), CGPoint(x: 1.05, y: 1.05), CGPoint(x: -0.05, y: 1.05)])
            // The motif stands where the fold runs low, so it has the sky above it.
            let x: CGFloat = b > a ? 0.66 : 0.34
            anchor = CGPoint(x: x, y: a + (b - a) * x)
        case .field:
            let w = between(0.54, 0.64)
            field = flip ? box(1 - w, -0.05, w + 0.05, 1.1) : box(-0.05, -0.05, w + 0.05, 1.1)
            anchor = CGPoint(x: flip ? 1 - w : w, y: between(0.36, 0.6))
        case .grid:
            let module: CGFloat = 1 / 6
            let x0 = flip ? 2 * module : 0, y0 = chance(0.5) ? 2 * module : 0
            field = box(x0 - (x0 == 0 ? 0.05 : 0), y0 - (y0 == 0 ? 0.05 : 0), 4 * module + 0.05, 4 * module + 0.05)
            anchor = CGPoint(x: x0 == 0 ? 4 * module : x0, y: y0 == 0 ? 4 * module : y0)
        case .concentric:
            let center = CGPoint(x: flip ? between(0.66, 0.76) : between(0.24, 0.34), y: between(0.7, 0.8))
            let radius = between(0.5, 0.58)
            field = disc(center, radius)
            let toward = atan2(0.36 - center.y, 0.5 - center.x)
            anchor = CGPoint(x: center.x + cos(toward) * radius, y: center.y + sin(toward) * radius)
        case .radial:
            let corner = CGPoint(x: flip ? 1 : 0, y: 1)
            let radius = between(0.74, 0.84)
            field = disc(corner, radius)
            let angle = flip ? -CGFloat.pi * 0.75 : -CGFloat.pi * 0.25
            anchor = CGPoint(x: corner.x + cos(angle) * radius, y: corner.y + sin(angle) * radius)
        }
        paint(field, .field)
        fit(on: [inks.ground, inks.field])
        if spec.motif == .stars {
            // The field is the night: stars reversed out of it in the paper, one large one on its edge.
            c.saveGState()
            c.addPath(field)
            c.clip()
            let count = Int(60 + 70 * inks.density)
            for index in 0..<count {
                let radius = index % 11 == 0 ? between(0.012, 0.02) : between(0.003, 0.008)
                paint(disc(CGPoint(x: unit(), y: unit()), radius), .ground)
            }
            c.restoreGState()
            paint(disc(anchor, between(0.06, 0.09)), .secondary)
            return
        }
        if spec.motif == .rain {
            // Rain falls the whole height of the sleeve, through the field's edge.
            rain(CGPoint(x: anchor.x, y: 0.5), between(0.34, 0.44), height: 1.12, columns: pick([5, 6]))
            return
        }
        var size = between(0.5, 0.62)
        if grounded {
            size = min(size, max(0.3, (anchor.y - 0.08) / 0.95))
            // Grounded motifs stand on the field's edge.
            anchor.y -= size * 0.45
            if spec.motif == .sea { anchor = CGPoint(x: 0.5, y: (horizon ?? anchor.y + size * 0.45) + size * 0.1) }
        }
        motif(at: anchor, size: size, horizon: horizon)
    }

    // MARK: Motifs

    mutating func motif(at center: CGPoint, size: CGFloat, horizon: CGFloat?) {
        switch spec.motif {
        case .sun: sun(center, size, horizon: horizon)
        case .moon: moon(center, size)
        case .mountains: mountains(center, size)
        case .sea: sea(center, size)
        case .city: city(center, size)
        case .bloom: bloom(center, size)
        case .planet: planet(center, size)
        case .stars: stars(center, size)
        case .rain: rain(center, size)
        case .monolith: monolith(center, size)
        }
    }

    /// Weight of a line for a motif of this size.
    func weight(_ size: CGFloat, _ fraction: CGFloat) -> CGFloat { max(pixel * 2.5, size * fraction) }

    /// A flat disc and a second disc overprinted off-centre; on a horizon, the half below the line prints in the
    /// second ink.
    mutating func sun(_ center: CGPoint, _ size: CGFloat, horizon: CGFloat?) {
        let radius = size / 2
        if let horizon {
            clipped(to: CGRect(x: -1, y: -1, width: 3, height: horizon + 1)) { paint(disc(center, radius), .primary) }
            clipped(to: CGRect(x: -1, y: horizon, width: 3, height: 3)) { paint(disc(center, radius), .secondary, overprint: true) }
        } else {
            paint(disc(center, radius), .primary)
            let side: CGFloat = chance(0.5) ? 1 : -1
            paint(disc(CGPoint(x: center.x + side * radius * 0.42, y: center.y + radius * 0.3), radius * 0.56), .secondary,
                  overprint: true)
        }
    }

    /// A crescent cut from a disc, and the whole moon in a hairline.
    mutating func moon(_ center: CGPoint, _ size: CGFloat) {
        let radius = size / 2
        // The lit side faces into the sleeve.
        let side: CGFloat = abs(center.x - 0.5) < 0.08 ? (chance(0.5) ? 1 : -1) : (center.x < 0.5 ? -1 : 1)
        let cut = disc(CGPoint(x: center.x + side * radius * between(0.36, 0.5), y: center.y - radius * 0.16), radius * 0.92)
        cutting(cut) { paint(disc(center, radius), .primary) }
        paint(stroked(disc(center, radius), weight(size, 0.008)), .key)
    }

    /// Two or three overlapping flat triangles.
    mutating func mountains(_ center: CGPoint, _ size: CGFloat) {
        let base = center.y + size * 0.4
        let w = size
        let peak1 = CGPoint(x: center.x - w * between(0.02, 0.14), y: base - size * between(0.66, 0.78))
        paint(polygon([CGPoint(x: center.x - w * 0.62, y: base), peak1, CGPoint(x: center.x + w * 0.44, y: base)]), .primary)
        let peak2 = CGPoint(x: center.x + w * between(0.24, 0.34), y: base - size * between(0.42, 0.52))
        paint(polygon([CGPoint(x: center.x - w * 0.12, y: base), peak2, CGPoint(x: center.x + w * 0.74, y: base)]), .secondary,
              overprint: true)
        if chance(0.5 * inks.density + 0.2) {
            let peak3 = CGPoint(x: center.x - w * 0.5, y: base - size * 0.28)
            paint(polygon([CGPoint(x: center.x - w * 0.78, y: base), peak3, CGPoint(x: center.x - w * 0.24, y: base)]), .key)
        }
    }

    /// The sea as horizon bands in a designed rhythm, under a half-sunk disc when there's room for one.
    mutating func sea(_ center: CGPoint, _ size: CGFloat) {
        let sparse = layout == .sparse
        let width = sparse ? size * 1.5 : 1.2
        let x0 = sparse ? center.x - width / 2 : -0.1
        let horizon = center.y - size * 0.1
        if !sparse {
            let x = center.x + (chance(0.5) ? 1 : -1) * size * between(0.18, 0.3)
            clipped(to: CGRect(x: -1, y: -1, width: 3, height: horizon + 1)) {
                paint(disc(CGPoint(x: x, y: horizon), size * between(0.16, 0.22)), .secondary)
            }
        }
        // Thin, thin, broad: a beat that widens towards the viewer.
        let rhythm: [CGFloat] = [0.012, 0.012, 0.034, 0.016, 0.06, 0.022, 0.1, 0.03, 0.16]
        let gaps: [CGFloat] = [0.022, 0.03, 0.026, 0.034, 0.03, 0.04, 0.036, 0.05, 0.05]
        var y = horizon
        let accent = pick([2, 4])
        for (index, thickness) in rhythm.enumerated() {
            guard y < min(1.05, center.y + size * 0.7) else { break }
            paint(box(x0, y, width, thickness * size * 1.6), index == accent ? .secondary : .primary)
            y += (thickness + gaps[index]) * size * 1.6
        }
    }

    /// Stacked blocks with windows on a grid.
    mutating func city(_ center: CGPoint, _ size: CGFloat) {
        let base = center.y + size * 0.45
        var x = center.x - size / 2
        let end = center.x + size / 2
        let pitch = size * 0.052
        let pane = pitch * 0.46
        var index = 0
        while x < end - size * 0.04 {
            let w = min(end - x, size * between(0.1, 0.24))
            let h = size * between(0.32, 0.95)
            let role: Role = index % 3 == 1 ? .key : .primary
            paint(box(x, base - h, w, h), role, overprint: role == .primary)
            // Windows in rows and columns, some lit in the second ink, the rest cut out in paper.
            if w > pitch * 2 {
                var wy = base - h + pitch * 0.8
                while wy < base - pitch {
                    var wx = x + (w - CGFloat(Int(w / pitch)) * pitch) / 2 + (pitch - pane) / 2
                    while wx + pane < x + w - pitch * 0.2 {
                        if chance(0.38 * inks.density) {
                            paint(box(wx, wy, pane, pane), chance(0.35) ? .secondary : .ground)
                        }
                        wx += pitch
                    }
                    wy += pitch
                }
            }
            x += w + (chance(0.3) ? size * 0.02 : 0)
            index += 1
        }
    }

    /// Petals as half discs fanned around a centre, like a pinwheel cut from paper, in two inks.
    mutating func bloom(_ center: CGPoint, _ size: CGFloat) {
        let count = pick([6, 8])
        let length = size / 2
        let rotation = between(0, .pi)
        for index in 0..<count {
            let angle = rotation + CGFloat(index) * 2 * .pi / CGFloat(count)
            paint(petal(center, length: length, angle: angle), index % 2 == 0 ? .primary : .secondary, overprint: true)
        }
        paint(disc(center, length * 0.12), .key)
    }

    /// A half disc whose straight edge runs out from the centre.
    func petal(_ center: CGPoint, length: CGFloat, angle: CGFloat) -> CGPath {
        let mid = CGPoint(x: center.x + cos(angle) * length / 2, y: center.y + sin(angle) * length / 2)
        let path = CGMutablePath()
        path.move(to: center)
        path.addArc(center: mid, radius: length / 2, startAngle: angle + .pi, endAngle: angle, clockwise: false)
        path.closeSubpath()
        return path
    }

    /// One disc and an offset ring that passes behind it and in front.
    mutating func planet(_ center: CGPoint, _ size: CGFloat) {
        let radius = size * 0.34
        let side: CGFloat = chance(0.5) ? 1 : -1
        let ringCenter = CGPoint(x: center.x + side * radius * 0.34, y: center.y - radius * 0.26)
        let ring = stroked(disc(ringCenter, radius * 1.5), weight(size, 0.03))
        paint(ring, .secondary, overprint: true)
        paint(disc(center, radius), .primary)
        // The near side of the ring crosses in front of the disc.
        c.saveGState()
        let a = CGPoint(x: center.x - 2, y: center.y + side * 2 * 0.55)
        let b = CGPoint(x: center.x + 2, y: center.y - side * 2 * 0.55)
        c.addPath(polygon([a, b, CGPoint(x: b.x, y: b.y + 4), CGPoint(x: a.x, y: a.y + 4)]))
        c.clip()
        paint(ring, .secondary, overprint: true)
        c.restoreGState()
    }

    /// A sparse field of dots, a few larger, one in the second ink, and a hairline constellation.
    mutating func stars(_ center: CGPoint, _ size: CGFloat) {
        if layout == .bold { return constellation(center, size) }
        let count = Int((10 + 26 * inks.density) * Double(min(1.2, size / 0.6)))
        var placed: [CGPoint] = []
        var attempts = 0
        while placed.count < count && attempts < count * 30 {
            attempts += 1
            let p = CGPoint(x: center.x + (unit() - 0.5) * size, y: center.y + (unit() - 0.5) * size)
            guard placed.allSatisfy({ hypot($0.x - p.x, $0.y - p.y) > size * 0.06 }) else { continue }
            placed.append(p)
        }
        // Join four neighbours with a hairline.
        if placed.count > 6 {
            let start = Int(random.next() % UInt64(placed.count))
            var chain = [placed[start]]
            var pool = placed
            pool.remove(at: start)
            for _ in 0..<3 {
                guard let last = chain.last, let next = pool.min(by: { hypot($0.x - last.x, $0.y - last.y) < hypot($1.x - last.x, $1.y - last.y) })
                else { break }
                chain.append(next)
                pool.removeAll { $0 == next }
            }
            let path = CGMutablePath()
            path.addLines(between: chain)
            paint(stroked(path, max(pixel * 1.5, 0.0016)), .key)
        }
        for (index, p) in placed.enumerated() {
            let big = index % 9 == 0
            let radius = big ? max(0.012, size * between(0.016, 0.024)) : max(0.0045, size * between(0.004, 0.009))
            paint(disc(p, radius), .primary)
        }
        if let feature = placed.dropFirst(2).first {
            paint(disc(feature, max(0.016, size * 0.03)), .secondary)
        }
    }

    /// A constellation seen close: a handful of big stars joined by firm lines, one of them a large disc in the
    /// second ink, with fine dust between.
    mutating func constellation(_ center: CGPoint, _ size: CGFloat) {
        var stars: [CGPoint] = []
        var attempts = 0
        while stars.count < 7 && attempts < 400 {
            attempts += 1
            let p = CGPoint(x: between(0.1, 0.9), y: between(0.1, 0.9))
            if stars.allSatisfy({ hypot($0.x - p.x, $0.y - p.y) > 0.22 }) { stars.append(p) }
        }
        stars.sort { $0.x < $1.x }
        let path = CGMutablePath()
        path.addLines(between: stars)
        paint(stroked(path, max(pixel * 2.5, 0.006)), .key)
        for _ in 0..<Int(30 * inks.density) {
            paint(disc(CGPoint(x: unit(), y: unit()), max(0.004, pixel * 2)), .primary)
        }
        let feature = Int(random.next() % UInt64(max(1, stars.count)))
        for (index, star) in stars.enumerated() {
            if index == feature {
                paint(disc(star, between(0.11, 0.16)), .secondary)
            } else {
                paint(disc(star, between(0.022, 0.05)), .primary)
            }
        }
    }

    /// A rhythm of vertical dashes in columns, one column in the second ink.
    mutating func rain(_ center: CGPoint, _ size: CGFloat, height: CGFloat? = nil, columns fixed: Int? = nil) {
        let columns = fixed ?? max(5, Int(7 + 6 * inks.density))
        let tall = height ?? size
        let pitch = size / CGFloat(columns)
        let width = max(pixel * 3, min(pitch * 0.2, 0.016))
        let beat: [CGFloat] = [0.075, 0.03, 0.12, 0.03, 0.05]
        let scale = max(size, 0.6)
        let accent = Int(random.next() % UInt64(columns))
        for column in 0..<columns {
            let x = center.x - size / 2 + pitch * (CGFloat(column) + 0.5)
            var y = center.y - tall / 2 - unit() * scale * 0.1
            var step = Int(random.next() % 5)
            while y < center.y + tall / 2 {
                let length = min(beat[step % beat.count] * scale, center.y + tall / 2 - y)
                paint(box(x - width / 2, y, width, length), column == accent ? .secondary : .primary)
                y += length + scale * 0.035
                step += 1
            }
        }
    }

    /// A tall slab with its echo overprinted, on a baseline.
    mutating func monolith(_ center: CGPoint, _ size: CGFloat) {
        let w = size * 0.26, h = size * 0.92
        let base = center.y + size * 0.46
        let side: CGFloat = chance(0.5) ? 1 : -1
        paint(box(center.x - w / 2 + side * w * 0.42, base - h * 0.82, w, h * 0.82), .secondary, overprint: true)
        paint(box(center.x - w / 2, base - h, w, h), .primary)
        paint(box(center.x - size * 0.7, base, size * 1.4, weight(size, 0.006)), .key)
    }

    // MARK: Repeats

    mutating func pattern() {
        fit(on: [inks.ground])
        switch spec.motif {
        case .sun: sunrise()
        case .moon: phases()
        case .mountains: ranges()
        case .sea: waves()
        case .city: windows()
        case .bloom: blooms()
        case .planet: orbits()
        case .stars: constellationGrid()
        case .rain: downpour()
        case .monolith: equalizer()
        }
    }

    /// A grid of discs rising over a line, cell by cell, one already up in the second ink.
    mutating func sunrise() {
        let n = pick([3, 4])
        let cell = 0.84 / CGFloat(n)
        let radius = cell * 0.36
        let accent = Int(random.next() % UInt64(n * n))
        let hairline = max(pixel * 2, 0.003)
        for row in 0..<n {
            for col in 0..<n {
                let index = row * n + col
                let center = CGPoint(x: 0.08 + cell * (CGFloat(col) + 0.5), y: 0.08 + cell * (CGFloat(row) + 0.5))
                let t = CGFloat(index + 1) / CGFloat(n * n)
                let horizon = center.y - radius + 2 * radius * t
                if index == accent {
                    paint(disc(center, radius), .secondary)
                } else {
                    clipped(to: CGRect(x: 0, y: 0, width: 1, height: horizon)) { paint(disc(center, radius), .primary) }
                }
                paint(box(center.x - radius * 1.25, horizon, radius * 2.5, hairline), .key)
            }
        }
    }

    /// The moon's phases on a grid.
    mutating func phases() {
        let n = pick([3, 4])
        let cell = 0.84 / CGFloat(n)
        let radius = cell * 0.36
        for row in 0..<n {
            for col in 0..<n {
                let index = row * n + col
                let center = CGPoint(x: 0.08 + cell * (CGFloat(col) + 0.5), y: 0.08 + cell * (CGFloat(row) + 0.5))
                let t = CGFloat(index) / CGFloat(n * n - 1)
                let offset = (t * 2 - 1) * radius * 1.9
                if abs(offset) < radius * 0.12 {
                    paint(disc(center, radius), .secondary)
                } else {
                    cutting(disc(CGPoint(x: center.x + offset, y: center.y), radius)) { paint(disc(center, radius), .primary) }
                }
            }
        }
    }

    /// Three rows of big flat peaks, overlapping and overprinting.
    mutating func ranges() {
        for row in 0..<3 {
            let base = 0.36 + CGFloat(row) * 0.3
            var x: CGFloat = between(-0.25, -0.05)
            var index = 0
            while x < 1 {
                let w = between(0.34, 0.5)
                let h = between(0.2, 0.3)
                let role: Role = (row + index) % 3 == 0 ? .secondary : .primary
                paint(polygon([CGPoint(x: x, y: base), CGPoint(x: x + w * between(0.4, 0.6), y: base - h), CGPoint(x: x + w, y: base)]),
                      role, overprint: true)
                x += w * between(0.6, 0.8)
                index += 1
            }
        }
    }

    /// Rows of scalloped arcs.
    mutating func waves() {
        let radius = between(0.045, 0.06)
        let width = max(pixel * 3, radius * 0.22)
        let accent = Int(random.next() % 5) + 2
        var row = 0
        var y = 0.06 + radius
        while y < 1.05 {
            let path = CGMutablePath()
            var x = -radius * (row % 2 == 0 ? 1 : 2)
            while x < 1 + radius {
                path.addArc(center: CGPoint(x: x + radius, y: y), radius: radius, startAngle: .pi, endAngle: 0, clockwise: false)
                path.move(to: CGPoint(x: x + 2 * radius + radius * 0.0, y: y))
                x += radius * 2
            }
            paint(stroked(path, width), row == accent ? .secondary : .primary)
            y += radius * 1.15
            row += 1
        }
    }

    /// A street of façades: buildings of window grids at different heights, a few windows lit.
    mutating func windows() {
        let pitch = between(0.062, 0.072)
        let pane = pitch * 0.6
        let columns = Int(0.92 / pitch)
        let x0 = (1 - CGFloat(columns) * pitch) / 2 + (pitch - pane) / 2
        var col = 0
        while col < columns {
            let span = min(columns - col, Int(random.next() % 3) + 2)
            let top = between(0.06, 0.5)
            let role: Role = chance(0.25) ? .key : .primary
            for c in col..<(col + span) {
                var y = 0.96 - pane
                while y > top {
                    let lit = chance(0.1 * inks.density)
                    if lit || chance(0.94) { paint(box(x0 + CGFloat(c) * pitch, y, pane, pane), lit ? .secondary : role) }
                    y -= pitch
                }
            }
            col += span + (chance(0.4) ? 1 : 0)
        }
    }

    /// Pinwheel blooms on a grid, turning cell by cell.
    mutating func blooms() {
        let n = pick([3, 4])
        let cell = 0.9 / CGFloat(n)
        for row in 0..<n {
            for col in 0..<n {
                let center = CGPoint(x: 0.05 + cell * (CGFloat(col) + 0.5), y: 0.05 + cell * (CGFloat(row) + 0.5))
                let turn = CGFloat(row * n + col) * .pi / 8
                for index in 0..<4 {
                    paint(petal(center, length: cell * 0.44, angle: turn + CGFloat(index) * .pi / 2),
                          index % 2 == 0 ? .primary : .secondary, overprint: true)
                }
            }
        }
    }

    /// Orbits around an unseen sun, each with its planet.
    mutating func orbits() {
        let origin = CGPoint(x: pick([0.12, 0.88]), y: between(0.78, 0.9))
        let hairline = max(pixel * 2, 0.0028)
        var radius: CGFloat = 0.16
        var index = 0
        while radius < 1.35 {
            paint(stroked(disc(origin, radius), hairline), .key)
            let angle = -CGFloat.pi / 2 + between(-0.9, 0.9)
            let p = CGPoint(x: origin.x + cos(angle) * radius, y: origin.y + sin(angle) * radius)
            let size = index == 2 ? 0.055 : between(0.012, 0.03)
            paint(disc(p, size), index == 2 ? .secondary : .primary)
            radius += between(0.12, 0.18)
            index += 1
        }
        paint(disc(origin, 0.07), .primary)
    }

    /// A regular grid of dots with a few missing and one in the second ink.
    mutating func constellationGrid() {
        let n = pick([8, 9, 11])
        let pitch = 0.88 / CGFloat(n - 1)
        let accent = Int(random.next() % UInt64(n * n))
        for row in 0..<n {
            for col in 0..<n {
                let index = row * n + col
                guard index == accent || chance(0.86) else { continue }
                let p = CGPoint(x: 0.06 + pitch * CGFloat(col), y: 0.06 + pitch * CGFloat(row))
                let wave = (sin(CGFloat(col) * 0.9 + CGFloat(row) * 0.5) + 1) / 2
                let radius = pitch * (index == accent ? 0.4 : 0.1 + 0.2 * wave)
                paint(disc(p, radius), index == accent ? .secondary : .primary)
            }
        }
    }

    /// Dashes over the whole sleeve in a beat, a band of them in the second ink.
    mutating func downpour() {
        let pitch = between(0.04, 0.05) / CGFloat(0.8 + 0.2 * inks.density)
        let width = max(pixel * 3, pitch * 0.22)
        let beat: [CGFloat] = [0.06, 0.025, 0.1, 0.025, 0.04, 0.025]
        let band = between(0.25, 0.6)
        var x = pitch / 2
        var column = 0
        while x < 1 {
            var y = -unit() * 0.1
            var step = column % beat.count
            while y < 1 {
                let length = beat[step % beat.count]
                let role: Role = abs(x - band) < pitch * 1.6 ? .secondary : .primary
                paint(box(x - width / 2, y, width, length), role)
                y += length + 0.028
                step += 1
            }
            x += pitch
            column += 1
        }
    }

    /// Slabs of many heights standing on one line, like a level meter; the tallest in the second ink.
    mutating func equalizer() {
        let count = pick([11, 14, 17])
        let gap: CGFloat = 0.012
        let w = (0.88 - gap * CGFloat(count - 1)) / CGFloat(count)
        let base: CGFloat = 0.86
        var level = between(0.3, 0.5)
        var heights: [CGFloat] = []
        for _ in 0..<count {
            level = min(0.74, max(0.08, level + between(-0.2, 0.2)))
            heights.append(level)
        }
        let tallest = heights.indices.max { heights[$0] < heights[$1] } ?? 0
        for (index, h) in heights.enumerated() {
            paint(box(0.06 + CGFloat(index) * (w + gap), base - h, w, h), index == tallest ? .secondary : .primary)
        }
        paint(box(0.06, base + 0.02, 0.88, max(pixel * 2.5, 0.004)), .key)
    }
}

// MARK: Inks under a mood

/// The palette's inks in the spec's light.
struct Inks {
    var top: CoverInk
    var bottom: CoverInk
    var main: CoverInk
    var accent: CoverInk
    var light: CoverInk
    var deep: CoverInk
    /// How strongly lights glow.
    var glow: Double
    /// How hazy the distance is.
    var haze: Double

    init(_ spec: CoverSpec) {
        let p = spec.palette.inks
        top = p.top; bottom = p.bottom; main = p.main; accent = p.accent; light = p.light; deep = p.deep
        glow = 0.55; haze = 0.4
        func grey(_ ink: CoverInk, _ amount: Double) -> CoverInk {
            let l = ink.luminance
            return ink.mixed(with: CoverInk(red: l, green: l, blue: l), amount)
        }
        switch spec.mood {
        case .nocturnal:
            top = top.mixed(with: .black, 0.35); bottom = bottom.mixed(with: deep, 0.2); glow = 0.75; haze = 0.3
        case .golden:
            bottom = bottom.mixed(with: .gold, 0.28); light = light.mixed(with: .gold, 0.35); accent = accent.mixed(with: .gold, 0.15)
            glow = 0.8; haze = 0.5
        case .bright:
            top = top.mixed(with: light, 0.3); bottom = bottom.mixed(with: light, 0.12); glow = 0.45; haze = 0.55
        case .hushed:
            top = grey(top, 0.35); bottom = grey(bottom, 0.35); main = grey(main, 0.25); accent = grey(accent, 0.2)
            glow = 0.35; haze = 0.6
        case .stormy:
            top = grey(top.mixed(with: .black, 0.4), 0.3); bottom = grey(bottom.mixed(with: deep, 0.3), 0.3)
            main = grey(main, 0.2); glow = 0.3; haze = 0.25
        case .dreamy:
            top = top.mixed(with: .blush, 0.15); bottom = bottom.mixed(with: light, 0.18); main = main.mixed(with: light, 0.1)
            glow = 0.9; haze = 0.7
        }
    }
}

// MARK: Print finish

/// The print textures and the treatment pass, through Core Image on the GPU.
enum Finish {
    nonisolated(unsafe) static let context = CIContext(options: [.workingColorSpace: CGColorSpace(name: CGColorSpace.sRGB) as Any,
                                                                 .cacheIntermediates: false])

    /// The paper the sleeve is printed on: a fine grain over every sleeve, a little heavier where riso ink sits
    /// unevenly. The halftone screen and riso registration are printed in the ink layers themselves.
    static func apply(_ texture: CoverSpec.Texture, to art: CGImage, seed: UInt64) -> CGImage? {
        var image = CIImage(cgImage: art)
        let extent = image.extent
        switch texture {
        case .clean: image = grain(image, amount: 0.03, seed: seed)
        case .grain: image = grain(image, amount: 0.075, seed: seed)
        case .halftone: image = grain(image, amount: 0.045, seed: seed)
        case .riso: image = grain(image, amount: 0.09, seed: seed)
        }
        return context.createCGImage(image.cropped(to: extent), from: extent)
    }

    /// A tritone in the inks, a print texture and a pressed edge over any image.
    static func treat(_ source: CGImage, inks: Inks, texture: CoverSpec.Texture, seed: UInt64, side: Int) -> CGImage? {
        // Square it and bring it to the press's size.
        let short = min(source.width, source.height)
        let crop = CGRect(x: (source.width - short) / 2, y: (source.height - short) / 2, width: short, height: short)
        var image = CIImage(cgImage: source).cropped(to: crop).transformed(by: CGAffineTransform(translationX: -crop.minX, y: -crop.minY))
        let scale = CGFloat(side) / CGFloat(short)
        image = image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let extent = CGRect(x: 0, y: 0, width: side, height: side)
        let toned = tritone(image, inks: inks)
        image = toned.applyingFilter("CIDissolveTransition", parameters: ["inputTargetImage": image, "inputTime": 0.12])
        switch texture {
        case .riso: image = misregister(image, side: side, seed: seed)
        case .halftone: image = halftone(image, side: side, seed: seed, strength: 0.28)
        default: break
        }
        image = grain(image, amount: texture == .riso ? 0.13 : 0.08, seed: seed)
        image = image.applyingFilter("CIVignette", parameters: [kCIInputIntensityKey: 0.55, kCIInputRadiusKey: 1.6])
        return context.createCGImage(image.cropped(to: extent), from: extent)
    }

    static func tritone(_ image: CIImage, inks: Inks) -> CIImage {
        // A 256 × 1 map from deep through main to light.
        let width = 256
        var pixels = [UInt8](repeating: 255, count: width * 4)
        for x in 0..<width {
            let t = Double(x) / Double(width - 1)
            let ink = t < 0.5 ? inks.deep.mixed(with: inks.main, t * 2) : inks.main.mixed(with: inks.light, (t - 0.5) * 2)
            pixels[x * 4] = UInt8(ink.red * 255)
            pixels[x * 4 + 1] = UInt8(ink.green * 255)
            pixels[x * 4 + 2] = UInt8(ink.blue * 255)
        }
        let map = CIImage(bitmapData: Data(pixels), bytesPerRow: width * 4, size: CGSize(width: width, height: 1), format: .RGBA8,
                          colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
        return image.applyingFilter("CIColorControls", parameters: [kCIInputSaturationKey: 0, kCIInputContrastKey: 1.08])
            .applyingFilter("CIColorMap", parameters: ["inputGradientImage": map])
    }

    static func grain(_ image: CIImage, amount: Double, seed: UInt64) -> CIImage {
        let shift = CGFloat(seed % 4096)
        let noise = CIFilter(name: "CIRandomGenerator")!.outputImage!
            .transformed(by: CGAffineTransform(translationX: -shift, y: -shift * 0.7))
            .applyingFilter("CIColorMatrix", parameters: [
                "inputRVector": CIVector(x: 0, y: 1, z: 0, w: 0),
                "inputGVector": CIVector(x: 0, y: 1, z: 0, w: 0),
                "inputBVector": CIVector(x: 0, y: 1, z: 0, w: 0),
                "inputAVector": CIVector(x: 0, y: 0, z: 0, w: amount),
                "inputBiasVector": CIVector(x: 0, y: 0, z: 0, w: 0),
            ])
            .cropped(to: image.extent)
        return noise.applyingFilter("CISoftLightBlendMode", parameters: [kCIInputBackgroundImageKey: image])
    }

    static func halftone(_ image: CIImage, side: Int, seed: UInt64, strength: Double) -> CIImage {
        let dots = image.applyingFilter("CIDotScreen", parameters: [
            kCIInputCenterKey: CIVector(x: CGFloat(seed % 97), y: CGFloat(seed % 89)),
            kCIInputAngleKey: 0.52,
            kCIInputWidthKey: max(4, CGFloat(side) / 150),
            kCIInputSharpnessKey: 0.7,
        ])
        // The screen darkens the ink where its dots fall, leaving the colour beneath.
        let lifted = dots.applyingFilter("CIColorMatrix", parameters: [
            "inputRVector": CIVector(x: strength, y: 0, z: 0, w: 0),
            "inputGVector": CIVector(x: 0, y: strength, z: 0, w: 0),
            "inputBVector": CIVector(x: 0, y: 0, z: strength, w: 0),
            "inputBiasVector": CIVector(x: 1 - strength, y: 1 - strength, z: 1 - strength, w: 0),
        ])
        return lifted.applyingFilter("CIMultiplyBlendMode", parameters: [kCIInputBackgroundImageKey: image]).cropped(to: image.extent)
    }

    static func misregister(_ image: CIImage, side: Int, seed: UInt64) -> CIImage {
        // A second drum printed a hair off register: the image darkened over itself, offset, at partial strength, so
        // edges pick up a shadow of their own ink.
        let offset = CGFloat(side) * (0.004 + CGFloat(seed % 5) * 0.0006)
        let shifted = image.transformed(by: CGAffineTransform(translationX: offset, y: -offset * 0.7)).cropped(to: image.extent)
        let overprint = shifted.applyingFilter("CIDarkenBlendMode", parameters: [kCIInputBackgroundImageKey: image])
        return image.applyingFilter("CIDissolveTransition", parameters: ["inputTargetImage": overprint, "inputTime": 0.55])
            .applyingFilter("CIColorControls", parameters: [kCIInputContrastKey: 1.05, kCIInputSaturationKey: 1.08])
    }
}

/// A small deterministic generator, so a spec and seed always press the same sleeve.
struct PressRandom {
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

extension CoverSpec {
    /// A stable number for the direction, so two specs with the same seed still press differently.
    var hashSeed: UInt64 {
        "\(motif.rawValue)|\(composition.rawValue)|\(palette.rawValue)|\(mood.rawValue)".utf8.reduce(14_695_981_039_346_656_037 as UInt64) {
            ($0 ^ UInt64($1)) &* 1_099_511_628_211
        }
    }
}
