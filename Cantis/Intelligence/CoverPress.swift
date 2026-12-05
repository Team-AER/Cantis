import CoreGraphics
import CoreImage
import Foundation

/// Cantis's own press: renders a `CoverSpec` as a printed record sleeve, deterministically, on any device. Shared by
/// the Mac and iPhone/iPad apps.
///
/// The art is drawn with Core Graphics in a few inks (layered shapes, gradients, light and depth for each
/// composition) and finished with a print texture through Core Image, which runs on the GPU: a halftone screen, grain,
/// risograph misregistration or a clean press. The same spec, seed and variant always give the same sleeve. Variants
/// move the composition (where the light sits, how high the horizon is, which way it faces) and the seed varies the
/// details, so a set of candidates reads as one direction pressed several ways.
///
/// `treat(_:with:seed:)` gives any image (a painted cover from Image Playground, or a photo the musician chose) the same
/// finish: a tritone in the palette's inks, the print texture and a pressed edge, so it sits in the studio like a
/// Cantis pressing. Neither ever draws lettering or people.
enum CoverPress {
    /// Sleeves are pressed at this many pixels on a side: enough for Now Playing and exported artwork.
    static let side = 1024
    /// How many composition variants each spec has.
    static let variants = 3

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
        var plate = Plate(context: context, spec: spec, inks: Inks(spec), random: PressRandom(seed: seed ^ spec.hashSeed),
                          variant: ((variant % variants) + variants) % variants, pixel: 1 / size)
        plate.press()
        guard let art = context.makeImage() else { return nil }
        return Finish.apply(spec.texture, to: art, inks: plate.inks, seed: seed, side: side) ?? art
    }

    /// Gives an image the studio's print finish in the spec's inks.
    static func treat(_ image: CGImage, with spec: CoverSpec, seed: UInt64 = 1) -> CGImage? {
        Finish.treat(image, inks: Inks(spec), texture: spec.texture == .clean ? .grain : spec.texture, seed: seed, side: side)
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

// MARK: The plate

/// One sleeve being drawn, in unit coordinates with y down.
private struct Plate {
    let context: CGContext
    let spec: CoverSpec
    var inks: Inks
    var random: PressRandom
    let variant: Int
    /// One pixel in unit coordinates.
    let pixel: CGFloat

    var c: CGContext { context }

    mutating func press() {
        switch spec.composition {
        case .horizon: horizon()
        case .concentric: concentric()
        case .radial: radial()
        case .fold: fold()
        case .field: field()
        case .grid: grid()
        }
        // Weather and sky motifs carry over into compositions that don't draw them themselves.
        if spec.motif == .rain && spec.composition != .field { rainOverlay() }
        if spec.motif == .stars && ![.field, .radial].contains(spec.composition) { stars(count: 120, around: CGPoint(x: 0.5, y: 0.2), above: 0.45) }
        vignette()
    }

    mutating func rainOverlay() {
        let slant = [0.1, -0.08, 0.05][variant]
        for _ in 0..<260 {
            let x = random.unit() * 1.2 - 0.1
            let y = random.unit()
            let length = 0.04 + random.unit() * 0.1
            c.move(to: CGPoint(x: x, y: y))
            c.addLine(to: CGPoint(x: x + slant * length, y: y + length))
            c.setStrokeColor(inks.light.cgColor(alpha: 0.05 + random.unit() * 0.16))
            c.setLineWidth(pixel * (1 + random.unit() * 1.3))
            c.strokePath()
        }
    }

    // MARK: Horizon

    mutating func horizon() {
        let line = [0.6, 0.68, 0.53][variant] + (random.unit() - 0.5) * 0.04
        let discX = [0.5, 0.33, 0.66][variant] + (random.unit() - 0.5) * 0.06
        sky(to: line)
        let celestial: CoverSpec.Motif = switch spec.motif {
        case .sun, .moon, .planet: spec.motif
        default: spec.mood == .nocturnal || spec.mood == .stormy ? .moon : .sun
        }
        let radius = spec.motif == .sun ? 0.19 : 0.13 + random.unit() * 0.03
        let center = CGPoint(x: discX, y: line - radius * (spec.motif == .sun ? 0.35 : 1.4))
        glowDisc(at: center, radius: radius * 3.2, ink: celestial == .moon ? inks.light : inks.accent, strength: inks.glow * 0.7)
        switch celestial {
        case .sun: slicedSun(at: center, radius: radius, horizon: line)
        case .moon: moon(at: center, radius: radius)
        default: planet(at: center, radius: radius)
        }
        c.saveGState()
        c.clip(to: CGRect(x: 0, y: 0, width: 1, height: line + pixel))
        haze(at: line)
        c.restoreGState()
        switch spec.motif {
        case .mountains, .moon: ridges(from: line, count: 4)
        case .sea: sea(from: line, light: center)
        case .city: skyline(on: line, light: center)
        case .monolith: plain(from: line); monolith(on: line, light: center)
        case .sun where [.neonDusk, .cobaltNight, .tide].contains(spec.palette):
            if variant == 1 { ridges(from: line - 0.02, count: 2, until: line) }
            if variant != 0 { stars(count: 70, around: center, above: line - 0.08) }
            gridFloor(from: line, vanishing: CGPoint(x: discX, y: line))
        case .sun:
            fields(from: line, light: center)
        case .stars:
            ridges(from: line, count: 3)
        default: ridges(from: line, count: 3)
        }
    }

    func sky(to line: Double) {
        linear(rect: CGRect(x: 0, y: 0, width: 1, height: 1), stops: [
            (0, inks.top), (line * 0.55, inks.top.mixed(with: inks.bottom, 0.45)), (line, inks.bottom), (1, inks.bottom.mixed(with: inks.deep, 0.6)),
        ], vertical: true)
    }

    func haze(at line: Double) {
        // A band of light along the horizon.
        let band = CGRect(x: 0, y: line - 0.18, width: 1, height: 0.18)
        linear(rect: band, stops: [(0, inks.bottom.mixed(with: inks.light, 0)), (1, inks.bottom.mixed(with: inks.light, 0.35))],
               vertical: true, alphas: [0, inks.haze])
    }

    mutating func slicedSun(at center: CGPoint, radius: Double, horizon: Double) {
        // A sun in a gradient from accent to light, cut by bands that thicken towards the horizon.
        c.saveGState()
        c.addEllipse(in: circle(center, radius))
        c.clip()
        linear(rect: circle(center, radius), stops: [(0, inks.light), (0.55, inks.accent.mixed(with: inks.light, 0.3)), (1, inks.accent)],
               vertical: true)
        c.setFillColor(inks.bottom.cgColor)
        var y = center.y + radius * 0.05
        var gap = 0.008
        while y < center.y + radius {
            c.fill(CGRect(x: center.x - radius, y: y, width: radius * 2, height: gap))
            y += gap + 0.022 - gap * 0.6
            gap += 0.0055
        }
        c.restoreGState()
        _ = horizon
    }

    mutating func moon(at center: CGPoint, radius: Double) {
        c.saveGState()
        c.addEllipse(in: circle(center, radius))
        c.clip()
        radialFill(center: CGPoint(x: center.x - radius * 0.35, y: center.y - radius * 0.35), radius: radius * 2.1,
                   stops: [(0, inks.light), (0.6, inks.light.mixed(with: inks.main, 0.35)), (1, inks.main)])
        // Soft maria.
        for _ in 0..<3 {
            let p = CGPoint(x: center.x + (random.unit() - 0.5) * radius * 1.1, y: center.y + (random.unit() - 0.5) * radius * 1.1)
            radialFill(center: p, radius: radius * (0.18 + random.unit() * 0.25), stops: [(0, inks.main), (1, inks.main)], alphas: [0.12, 0])
        }
        // The terminator: a soft shadow across one side, in the sky's own shade.
        let shadowSide = variant == 2 ? -1.0 : 1.0
        let shade = inks.top.mixed(with: inks.deep, 0.5)
        c.saveGState()
        let terminator = CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2)
        linear(rect: terminator, stops: shadowSide > 0 ? [(0, shade), (0.6, shade), (1, shade)] : [(0, shade), (0.4, shade), (1, shade)],
               vertical: false, alphas: shadowSide > 0 ? [0, 0, 0.5] : [0.5, 0, 0])
        c.restoreGState()
        c.restoreGState()
        // A fine bright rim on the lit side.
        c.addEllipse(in: circle(center, radius))
        c.setStrokeColor(inks.light.cgColor(alpha: 0.35))
        c.setLineWidth(pixel * 1.5)
        c.strokePath()
    }

    mutating func planet(at center: CGPoint, radius: Double) {
        let tilt = (variant == 1 ? -0.32 : 0.26) + (random.unit() - 0.5) * 0.1
        ring(center: center, radius: radius, tilt: tilt, back: true)
        c.saveGState()
        c.addEllipse(in: circle(center, radius))
        c.clip()
        radialFill(center: CGPoint(x: center.x - radius * 0.4, y: center.y - radius * 0.45), radius: radius * 2.2,
                   stops: [(0, inks.light), (0.45, inks.accent), (1, inks.deep)])
        for band in 0..<6 {
            let y = center.y - radius + Double(band) * radius * 0.36 + random.unit() * 0.02
            c.setFillColor(inks.main.cgColor(alpha: 0.18))
            c.fill(CGRect(x: center.x - radius, y: y, width: radius * 2, height: radius * 0.08))
        }
        c.restoreGState()
        ring(center: center, radius: radius, tilt: tilt, back: false)
    }

    func ring(center: CGPoint, radius: Double, tilt: Double, back: Bool) {
        c.saveGState()
        c.translateBy(x: center.x, y: center.y)
        c.rotate(by: tilt)
        c.scaleBy(x: 1, y: 0.28)
        // Only the half behind (above) or in front (below) of the planet.
        c.clip(to: CGRect(x: -radius * 3, y: back ? -radius * 3 : 0, width: radius * 6, height: radius * 3))
        for (index, width) in [(0, 0.022), (1, 0.012), (2, 0.006)] {
            let r = radius * (1.45 + Double(index) * 0.14)
            c.setStrokeColor(inks.light.mixed(with: inks.accent, Double(index) * 0.3).cgColor(alpha: 0.85 - Double(index) * 0.2))
            c.setLineWidth(width / 0.28 * 0.5)
            c.strokeEllipse(in: circle(.zero, r))
        }
        c.restoreGState()
    }

    mutating func ridges(from line: Double, count: Int, until floor: Double? = nil) {
        c.saveGState()
        if let floor { c.clip(to: CGRect(x: 0, y: 0, width: 1, height: floor)) }
        defer { c.restoreGState() }
        for layer in 0..<count {
            let depth = Double(layer) / Double(max(1, count - 1))
            let base = line + depth * (1 - line) * 0.55 - 0.02
            let ink = inks.bottom.mixed(with: inks.main, 0.35 + depth * 0.35).mixed(with: inks.deep, depth * 0.7)
            let path = CGMutablePath()
            path.move(to: CGPoint(x: -0.02, y: 1.02))
            var x = -0.02
            var y = base - 0.05 * random.unit()
            path.addLine(to: CGPoint(x: x, y: y))
            let roughness = 0.11 - depth * 0.05
            while x < 1.02 {
                let step = 0.05 + random.unit() * 0.09
                x += step
                y = base - roughness * (0.2 + random.unit()) * (layer == 0 ? 1.4 : 1)
                path.addLine(to: CGPoint(x: x, y: y))
            }
            path.addLine(to: CGPoint(x: 1.02, y: 1.02))
            path.closeSubpath()
            fill(path, stops: [(0, ink.mixed(with: inks.light, 0.12 * (1 - depth))), (1, ink.mixed(with: inks.deep, 0.35))])
            // Light catching the crests.
            c.saveGState()
            c.addPath(path)
            c.setStrokeColor(inks.light.cgColor(alpha: 0.18 * (1 - depth) + 0.05))
            c.setLineWidth(pixel * 2)
            c.strokePath()
            c.restoreGState()
        }
    }

    mutating func sea(from line: Double, light: CGPoint) {
        linear(rect: CGRect(x: 0, y: line, width: 1, height: 1 - line), stops: [
            (0, inks.bottom.mixed(with: inks.main, 0.5)), (1, inks.deep),
        ], vertical: true)
        // The light's path on the water, broken into bars that spread towards the viewer.
        var y = line + 0.008
        var row = 0
        while y < 1 {
            let spread = 0.04 + (y - line) * 0.5
            let width = spread * (0.4 + random.unit() * 0.6)
            let x = light.x - width / 2 + (random.unit() - 0.5) * spread * 0.6
            c.setFillColor(inks.light.mixed(with: inks.accent, 0.3).cgColor(alpha: 0.55 - (y - line) * 0.5))
            c.fill(CGRect(x: x, y: y, width: width, height: 0.004 + (y - line) * 0.012))
            y += 0.012 + (y - line) * 0.05
            row += 1
        }
        // Long swells.
        for index in 0..<7 {
            let wy = line + 0.03 + Double(index * index) * 0.0085
            let path = CGMutablePath()
            path.move(to: CGPoint(x: 0, y: wy))
            for step in 1...24 {
                let x = Double(step) / 24
                path.addLine(to: CGPoint(x: x, y: wy + sin(x * 9 + Double(index) + random.unit() * 0.2) * 0.003 * Double(index + 1)))
            }
            c.addPath(path)
            c.setStrokeColor(inks.light.cgColor(alpha: 0.07))
            c.setLineWidth(pixel * 1.5)
            c.strokePath()
        }
    }

    mutating func skyline(on line: Double, light: CGPoint) {
        // Two rows of towers: a hazy far row and a dark near row with lit windows, reflected in wet streets below.
        for row in 0..<2 {
            let near = row == 1
            var x = -0.02
            let ink = near ? inks.deep : inks.bottom.mixed(with: inks.main, 0.55).mixed(with: inks.deep, 0.35)
            while x < 1.02 {
                let width = 0.04 + random.unit() * (near ? 0.09 : 0.06)
                let height = (near ? 0.12 : 0.18) + random.unit() * (near ? 0.2 : 0.16)
                let tower = CGRect(x: x, y: line - height, width: width, height: height + 0.002)
                c.setFillColor(ink.cgColor)
                c.fill(tower)
                if near {
                    // Windows.
                    var wy = tower.minY + 0.012
                    while wy < line - 0.01 {
                        var wx = tower.minX + 0.008
                        while wx < tower.maxX - 0.01 {
                            if random.unit() < 0.28 {
                                let warm = random.unit() < 0.7
                                c.setFillColor((warm ? inks.accent : inks.light).cgColor(alpha: 0.75))
                                c.fill(CGRect(x: wx, y: wy, width: 0.006, height: 0.008))
                            }
                            wx += 0.013
                        }
                        wy += 0.017
                    }
                } else if random.unit() < 0.3 {
                    // A rooftop light.
                    c.setFillColor(inks.accent.cgColor(alpha: 0.9))
                    c.fillEllipse(in: circle(CGPoint(x: tower.midX, y: tower.minY - 0.006), 0.004))
                }
                x += width + (near ? 0.004 : 0.012)
            }
        }
        // Wet street: the skyline's glow smeared below.
        linear(rect: CGRect(x: 0, y: line, width: 1, height: 1 - line), stops: [(0, inks.deep.mixed(with: inks.main, 0.25)), (1, inks.deep)],
               vertical: true)
        for _ in 0..<70 {
            let x = random.unit()
            let warm = random.unit() < 0.6
            c.setFillColor((warm ? inks.accent : inks.light).cgColor(alpha: 0.08 + random.unit() * 0.18))
            c.fill(CGRect(x: x, y: line + 0.01 + random.unit() * 0.02, width: 0.004, height: 0.05 + random.unit() * 0.25))
        }
        _ = light
    }

    /// Rolling fields under a low sun: bands of hills, each furrowed with fine curved rows.
    mutating func fields(from line: Double, light: CGPoint) {
        let bands = 5
        for band in 0..<bands {
            let depth = Double(band) / Double(bands - 1)
            let top = line + pow(depth, 1.6) * (1 - line) * 0.8 - 0.01
            let ink = [inks.main, inks.accent, inks.bottom, inks.main, inks.deep][band % 5].mixed(with: inks.deep, depth * 0.45)
                .mixed(with: inks.light, (1 - depth) * 0.25)
            let path = CGMutablePath()
            let phase = random.unit() * .pi * 2
            path.move(to: CGPoint(x: -0.02, y: 1.02))
            for step in 0...30 {
                let x = Double(step) / 30 * 1.04 - 0.02
                path.addLine(to: CGPoint(x: x, y: top + sin(x * 3.2 + phase) * 0.018 * (1 + depth)))
            }
            path.addLine(to: CGPoint(x: 1.02, y: 1.02))
            path.closeSubpath()
            fill(path, stops: [(0, ink), (1, ink.mixed(with: inks.deep, 0.25))])
            // Furrows.
            c.saveGState()
            c.addPath(path)
            c.clip()
            let rows = 6 + band * 2
            for row in 0..<rows {
                let y = top + Double(row) * (0.012 + depth * 0.01)
                c.move(to: CGPoint(x: -0.02, y: y))
                c.addQuadCurve(to: CGPoint(x: 1.02, y: y + 0.01), control: CGPoint(x: light.x, y: y - 0.03 * (1 - depth)))
            }
            c.setStrokeColor(inks.deep.cgColor(alpha: 0.12))
            c.setLineWidth(pixel * 1.6)
            c.strokePath()
            c.restoreGState()
        }
    }

    func plain(from line: Double) {
        linear(rect: CGRect(x: 0, y: line, width: 1, height: 1 - line), stops: [
            (0, inks.bottom.mixed(with: inks.deep, 0.4)), (1, inks.deep),
        ], vertical: true)
    }

    mutating func monolith(on line: Double, light: CGPoint) {
        let width = 0.13 + random.unit() * 0.04
        let x = [0.5, 0.62, 0.38][variant] - width / 2
        let top = line - (0.36 + random.unit() * 0.08)
        let slab = CGRect(x: x, y: top, width: width, height: line - top + 0.01)
        // A long shadow away from the light.
        let away: Double = light.x < slab.midX ? 1 : -1
        let shadow = CGMutablePath()
        shadow.move(to: CGPoint(x: slab.minX, y: line + 0.005))
        shadow.addLine(to: CGPoint(x: slab.maxX, y: line + 0.005))
        shadow.addLine(to: CGPoint(x: slab.midX + away * 0.9, y: 1.02))
        shadow.addLine(to: CGPoint(x: slab.midX + away * 0.55, y: 1.02))
        shadow.closeSubpath()
        c.addPath(shadow)
        c.setFillColor(inks.deep.cgColor(alpha: 0.65))
        c.fillPath()
        linear(rect: slab, stops: [(0, inks.deep.mixed(with: inks.main, 0.25)), (1, inks.deep)], vertical: false)
        // The lit edge.
        let edge = away > 0 ? CGRect(x: slab.minX, y: slab.minY, width: 0.006, height: slab.height)
            : CGRect(x: slab.maxX - 0.006, y: slab.minY, width: 0.006, height: slab.height)
        c.setFillColor(inks.light.mixed(with: inks.accent, 0.4).cgColor(alpha: 0.8))
        c.fill(edge)
    }

    mutating func gridFloor(from line: Double, vanishing: CGPoint) {
        linear(rect: CGRect(x: 0, y: line, width: 1, height: 1 - line), stops: [(0, inks.deep.mixed(with: inks.main, 0.3)), (1, inks.deep)],
               vertical: true)
        c.saveGState()
        c.clip(to: CGRect(x: 0, y: line, width: 1, height: 1 - line))
        let ink = inks.accent.mixed(with: inks.main, 0.35)
        // Rails converging on the sun.
        for index in -9...9 {
            let x = vanishing.x + Double(index) * 0.16
            c.move(to: CGPoint(x: vanishing.x + Double(index) * 0.01, y: line))
            c.addLine(to: CGPoint(x: x + (x - vanishing.x) * 1.4, y: 1.05))
        }
        c.setStrokeColor(ink.cgColor(alpha: 0.85))
        c.setLineWidth(pixel * 2.4)
        c.strokePath()
        // Sleepers closing up towards the horizon.
        var t = 0.0
        for step in 0..<14 {
            let y = line + pow(Double(step) / 13, 2.1) * (1 - line + 0.05)
            c.move(to: CGPoint(x: 0, y: y))
            c.addLine(to: CGPoint(x: 1, y: y))
            t += 1
        }
        c.setStrokeColor(ink.cgColor(alpha: 0.7))
        c.setLineWidth(pixel * 2)
        c.strokePath()
        c.restoreGState()
        // The horizon burns.
        linear(rect: CGRect(x: 0, y: line - 0.004, width: 1, height: 0.01), stops: [(0, inks.accent), (1, inks.light)], vertical: false,
               alphas: [0.9, 0.9])
    }

    // MARK: Concentric

    mutating func concentric() {
        let center = CGPoint(x: [0.5, 0.36, 0.64][variant] + (random.unit() - 0.5) * 0.05,
                             y: [0.5, 0.42, 0.6][variant] + (random.unit() - 0.5) * 0.05)
        radialFill(center: center, radius: 1.1, stops: [(0, inks.bottom), (0.55, inks.top.mixed(with: inks.bottom, 0.45)), (1, inks.top)])
        // Grooves: rings of different weights in a few inks, sparse near the label and gathering outwards, with an
        // occasional broad band of accent like a track gap catching the light.
        var r = 0.2
        while r < 1.3 {
            let t = min(1, r / 1.1)
            let pick = random.unit()
            let broad = pick < 0.12
            let ink: CoverInk = broad ? inks.accent : (pick < 0.55 ? inks.main : inks.light)
            let weight = broad ? 0.018 + random.unit() * 0.03 : 0.002 + random.unit() * 0.006
            c.setStrokeColor(ink.cgColor(alpha: broad ? 0.55 - t * 0.3 : 0.18 + random.unit() * 0.3))
            c.setLineWidth(weight)
            c.strokeEllipse(in: circle(center, r))
            r += weight + 0.008 + random.unit() * 0.03 * (1.2 - t)
        }
        // Light across the grooves, as on a turning record.
        c.saveGState()
        c.setBlendMode(.screen)
        for angle in [0.6, 0.6 + .pi] {
            let path = CGMutablePath()
            path.move(to: center)
            path.addArc(center: center, radius: 1.6, startAngle: angle - 0.22, endAngle: angle + 0.22, clockwise: false)
            path.closeSubpath()
            c.addPath(path)
            c.clip()
            radialFill(center: center, radius: 1.2, stops: [(0, inks.light), (1, inks.light)], alphas: [0.0, 0.12])
            c.resetClip()
        }
        c.restoreGState()
        glowDisc(at: center, radius: 0.5, ink: inks.accent, strength: inks.glow * 0.6)
        switch spec.motif {
        case .planet:
            planet(at: center, radius: 0.15)
        case .moon:
            moon(at: center, radius: 0.15)
        case .sea:
            // Ripples on dark water.
            for k in 1...14 {
                c.setStrokeColor(inks.light.cgColor(alpha: 0.32 - Double(k) * 0.018))
                c.setLineWidth(pixel * 2)
                c.strokeEllipse(in: circle(center, 0.03 * Double(k) + random.unit() * 0.01))
            }
        case .bloom:
            petals(center: center, radius: 0.2, count: 11)
        default:
            c.saveGState()
            c.addEllipse(in: circle(center, 0.14))
            c.clip()
            linear(rect: circle(center, 0.14), stops: [(0, inks.light), (1, inks.accent)], vertical: true)
            c.restoreGState()
            c.setFillColor(inks.deep.cgColor)
            c.fillEllipse(in: circle(center, 0.012))
        }
    }

    // MARK: Radial

    mutating func radial() {
        let origin = CGPoint(x: [0.5, 0.18, 0.82][variant], y: [0.86, 0.8, 0.28][variant] + (random.unit() - 0.5) * 0.04)
        linear(rect: CGRect(x: 0, y: 0, width: 1, height: 1), stops: [(0, inks.top), (1, inks.bottom)], vertical: true)
        if spec.motif == .bloom {
            radialFill(center: origin, radius: 1.2, stops: [(0, inks.bottom.mixed(with: inks.light, 0.3)), (1, inks.top)])
            let center = CGPoint(x: 0.5 + (random.unit() - 0.5) * 0.1, y: 0.5 + (random.unit() - 0.5) * 0.1)
            glowDisc(at: center, radius: 0.6, ink: inks.accent, strength: inks.glow * 0.5)
            petals(center: center, radius: 0.36, count: 9 + Int(random.unit() * 5))
            return
        }
        // Rays from the source, alternating ink and light, fading with distance.
        let count = 18 + Int(random.unit() * 10)
        let start = random.unit() * .pi
        for index in 0..<count where index % 2 == 0 {
            let a0 = start + Double(index) / Double(count) * .pi * 2
            let a1 = a0 + .pi * 2 / Double(count) * (0.6 + random.unit() * 0.6)
            let ray = CGMutablePath()
            ray.move(to: origin)
            ray.addLine(to: CGPoint(x: origin.x + cos(a0) * 2, y: origin.y + sin(a0) * 2))
            ray.addLine(to: CGPoint(x: origin.x + cos(a1) * 2, y: origin.y + sin(a1) * 2))
            ray.closeSubpath()
            c.saveGState()
            c.addPath(ray)
            c.clip()
            radialFill(center: origin, radius: 1.3, stops: [(0, inks.light.mixed(with: inks.accent, 0.3)), (0.5, inks.accent.mixed(with: inks.bottom, 0.5)), (1, inks.bottom)],
                       alphas: [0.75, 0.35, 0])
            c.restoreGState()
        }
        glowDisc(at: origin, radius: 0.55, ink: inks.light, strength: inks.glow)
        switch spec.motif {
        case .mountains:
            ridges(from: 0.72, count: 3)
        case .city:
            skyline(on: 0.82, light: origin)
        case .stars:
            stars(count: 160, around: origin)
        default:
            c.saveGState()
            c.addEllipse(in: circle(origin, 0.16))
            c.clip()
            linear(rect: circle(origin, 0.16), stops: [(0, inks.light), (1, inks.accent)], vertical: true)
            c.restoreGState()
        }
    }

    mutating func petals(center: CGPoint, radius: Double, count: Int) {
        // The bloom's shadow on the ground.
        radialFill(center: CGPoint(x: center.x + radius * 0.08, y: center.y + radius * 0.12), radius: radius * 1.15,
                   stops: [(0, inks.deep), (0.7, inks.deep), (1, inks.deep)], alphas: [0.35, 0.18, 0])
        for ring in (0..<3).reversed() {
            let length = radius * (0.55 + 0.25 * Double(ring))
            let width = length * 0.38
            let offset = Double(ring) * 0.37 + random.unit() * 0.2
            for petal in 0..<count {
                let angle = Double(petal) / Double(count) * .pi * 2 + offset
                c.saveGState()
                c.translateBy(x: center.x, y: center.y)
                c.rotate(by: angle)
                let path = CGMutablePath()
                path.move(to: .zero)
                path.addQuadCurve(to: CGPoint(x: length, y: 0), control: CGPoint(x: length * 0.55, y: -width))
                path.addQuadCurve(to: .zero, control: CGPoint(x: length * 0.55, y: width))
                let base = [inks.main, inks.accent, inks.light][ring]
                fill(path, stops: [(0, base.mixed(with: inks.deep, 0.25)), (1, base.mixed(with: inks.light, 0.25))], vertical: false,
                     alphas: [0.92, 0.92])
                // A crease down the petal's middle.
                c.move(to: CGPoint(x: length * 0.12, y: 0))
                c.addLine(to: CGPoint(x: length * 0.82, y: 0))
                c.setStrokeColor(inks.deep.cgColor(alpha: 0.16))
                c.setLineWidth(pixel * 1.5)
                c.strokePath()
                c.restoreGState()
            }
        }
        c.setFillColor(inks.deep.cgColor)
        c.fillEllipse(in: circle(center, radius * 0.12))
        for _ in 0..<26 {
            let a = random.unit() * .pi * 2
            let d = random.unit() * radius * 0.11
            c.setFillColor(inks.accent.cgColor(alpha: 0.9))
            c.fillEllipse(in: circle(CGPoint(x: center.x + cos(a) * d, y: center.y + sin(a) * d), 0.004))
        }
    }

    // MARK: Fold

    mutating func fold() {
        linear(rect: CGRect(x: 0, y: 0, width: 1, height: 1), stops: [(0, inks.top), (1, inks.bottom)], vertical: true)
        let lightAngle = [(-0.6, -0.8), (0.7, -0.7), (-0.9, 0.2)][variant]
        clouds(above: 0.5, light: CGPoint(x: lightAngle.0 < 0 ? 0.25 : 0.75, y: 0.12))
        if [.sun, .moon].contains(spec.motif) {
            let center = CGPoint(x: lightAngle.0 < 0 ? 0.28 : 0.72, y: 0.28)
            glowDisc(at: center, radius: 0.4, ink: inks.light, strength: inks.glow)
            c.setFillColor(inks.light.mixed(with: inks.accent, 0.3).cgColor)
            c.fillEllipse(in: circle(center, 0.13))
        }
        // Folded paper: a lattice of points jittered into facets, each shaded by how it faces the light.
        let columns = 3, rows = 3
        var points: [[CGPoint]] = []
        for row in 0...rows {
            var line: [CGPoint] = []
            for column in 0...columns {
                let edgeX = column == 0 || column == columns
                let x = Double(column) / Double(columns) + (edgeX ? 0 : (random.unit() - 0.5) * 0.26)
                let y = 0.46 + Double(row) / Double(rows) * 0.58 + (row == 0 ? (random.unit() - 0.5) * 0.3 : (random.unit() - 0.5) * 0.14)
                line.append(CGPoint(x: x, y: y))
            }
            points.append(line)
        }
        for row in 0..<rows {
            for column in 0..<columns {
                let a = points[row][column], b = points[row][column + 1], d = points[row + 1][column], e = points[row + 1][column + 1]
                let flip = (row + column + variant) % 2 == 0
                for triangle in flip ? [[a, b, e], [a, e, d]] : [[a, b, d], [b, e, d]] {
                    facet(triangle, light: lightAngle, depth: Double(row) / Double(rows))
                }
            }
        }
        if spec.motif == .monolith {
            monolith(on: 0.78, light: CGPoint(x: lightAngle.0 < 0 ? 0 : 1, y: 0.2))
        } else if spec.motif == .city {
            skyline(on: points[0][2].y + 0.06, light: CGPoint(x: 0.5, y: 0.2))
        }
    }

    /// Banks of cloud lit from one side, in long horizontal strokes.
    mutating func clouds(above floor: Double, light: CGPoint) {
        glowDisc(at: light, radius: 0.55, ink: inks.accent.mixed(with: inks.light, 0.4), strength: inks.glow * 0.8)
        for bank in 0..<5 {
            let y = 0.08 + Double(bank) * floor / 5 + random.unit() * 0.03
            var x = -0.2
            while x < 1.1 {
                let w = 0.18 + random.unit() * 0.3
                let h = 0.03 + random.unit() * 0.05
                let lit = max(0, 1 - abs(x + w / 2 - light.x) * 1.4)
                let ink = inks.top.mixed(with: inks.main, 0.25 + 0.2 * Double(bank) / 5).mixed(with: inks.light, lit * 0.3)
                // Each puff is soft-edged, lit along its top.
                c.saveGState()
                c.translateBy(x: x + w / 2, y: y + h / 2)
                c.scaleBy(x: w / h, y: 1)
                radialFill(center: .zero, radius: h * 0.75, stops: [(0, ink.mixed(with: inks.light, 0.1)), (0.6, ink), (1, ink)],
                           alphas: [0.6, 0.45, 0])
                c.restoreGState()
                x += w * (0.55 + random.unit() * 0.4)
            }
        }
    }

    mutating func facet(_ points: [CGPoint], light: (Double, Double), depth: Double) {
        let path = CGMutablePath()
        path.addLines(between: points)
        path.closeSubpath()
        // A fake normal from the triangle's winding and slope.
        let ux = points[1].x - points[0].x, uy = points[1].y - points[0].y
        let vx = points[2].x - points[0].x, vy = points[2].y - points[0].y
        let facing = (ux * light.0 + uy * light.1) * 3 + (vx * light.1 - vy * light.0) * 3 + (random.unit() - 0.5) * 0.4
        let shade = min(max(0.5 + facing * 1.6, 0), 1)
        // Paper folds catch the light in three clear values: shadow, body and the lit face.
        let ink = shade < 0.35 ? inks.deep.mixed(with: inks.main, 0.3)
            : shade < 0.7 ? inks.main.mixed(with: inks.deep, 0.15) : inks.main.mixed(with: inks.light, 0.35 + (shade - 0.7))
        fill(path, stops: [(0, ink.mixed(with: inks.light, 0.08)), (1, ink.mixed(with: inks.deep, 0.15 + depth * 0.2))])
        c.addPath(path)
        c.setStrokeColor(inks.light.cgColor(alpha: 0.12 + shade * 0.1))
        c.setLineWidth(pixel * 1.4)
        c.strokePath()
    }

    // MARK: Field

    mutating func field() {
        // Soft bands of colour, like a painting of air.
        let split = [0.5, 0.62, 0.4][variant] + (random.unit() - 0.5) * 0.06
        linear(rect: CGRect(x: 0, y: 0, width: 1, height: 1), stops: [
            (0, inks.top), (split - 0.12, inks.top.mixed(with: inks.main, 0.4)), (split, inks.main.mixed(with: inks.bottom, 0.4)),
            (split + 0.16, inks.bottom), (1, inks.deep.mixed(with: inks.bottom, 0.35)),
        ], vertical: true)
        for band in 0..<3 {
            let y = split - 0.25 + Double(band) * 0.22 + random.unit() * 0.04
            linear(rect: CGRect(x: -0.1, y: y, width: 1.2, height: 0.16), stops: [(0, inks.light), (0.5, inks.light), (1, inks.light)],
                   vertical: true, alphas: [0, 0.06 + random.unit() * 0.05, 0])
        }
        switch spec.motif {
        case .rain:
            glowDisc(at: CGPoint(x: [0.7, 0.3, 0.55][variant], y: split + 0.08), radius: 0.32, ink: inks.accent, strength: inks.glow * 0.7)
            rain()
        case .moon, .sun:
            let center = CGPoint(x: [0.5, 0.3, 0.7][variant], y: split - 0.12)
            glowDisc(at: center, radius: 0.45, ink: inks.light, strength: inks.glow)
            if spec.motif == .moon { moon(at: center, radius: 0.1) } else {
                c.setFillColor(inks.light.mixed(with: inks.accent, 0.25).cgColor(alpha: 0.95))
                c.fillEllipse(in: circle(center, 0.11))
            }
            // Its reflection on still water.
            for k in 0..<10 {
                let y = split + 0.1 + Double(k) * 0.026
                let w = 0.16 - Double(k) * 0.009
                c.setFillColor(inks.light.cgColor(alpha: 0.32 - Double(k) * 0.028))
                c.fill(CGRect(x: center.x - w / 2, y: y, width: w, height: 0.006))
            }
            stars(count: 60, around: center)
        case .sea:
            for k in 0..<18 {
                let y = split + Double(k * k) * 0.0017
                c.setStrokeColor(inks.light.cgColor(alpha: 0.18 - Double(k) * 0.008))
                c.setLineWidth(pixel * 2)
                c.move(to: CGPoint(x: 0, y: y))
                c.addLine(to: CGPoint(x: 1, y: y))
                c.strokePath()
            }
        default:
            stars(count: 240, around: CGPoint(x: 0.5, y: split))
        }
    }

    mutating func rain() {
        // Out of focus lights beyond the glass.
        c.saveGState()
        c.setBlendMode(.screen)
        for _ in 0..<22 {
            let p = CGPoint(x: random.unit(), y: 0.35 + random.unit() * 0.6)
            let r = 0.03 + random.unit() * 0.08
            let ink = random.unit() < 0.6 ? inks.accent : inks.light
            radialFill(center: p, radius: r, stops: [(0, ink), (0.8, ink), (1, ink)], alphas: [0.22, 0.16, 0])
        }
        c.restoreGState()
        let slant = [0.12, -0.1, 0.06][variant]
        for _ in 0..<320 {
            let x = random.unit() * 1.2 - 0.1
            let y = random.unit()
            let length = 0.03 + random.unit() * 0.08
            c.move(to: CGPoint(x: x, y: y))
            c.addLine(to: CGPoint(x: x + slant * length, y: y + length))
            c.setStrokeColor(inks.light.cgColor(alpha: 0.05 + random.unit() * 0.14))
            c.setLineWidth(pixel * (1 + random.unit() * 1.4))
            c.strokePath()
        }
        // Drops beading on the glass, lit from the room.
        for _ in 0..<70 {
            let p = CGPoint(x: random.unit(), y: random.unit())
            let r = 0.003 + pow(random.unit(), 2) * 0.012
            c.setFillColor(inks.deep.cgColor(alpha: 0.35))
            c.fillEllipse(in: circle(CGPoint(x: p.x + r * 0.25, y: p.y + r * 0.3), r))
            c.setFillColor(inks.light.mixed(with: inks.accent, 0.3).cgColor(alpha: 0.4))
            c.fillEllipse(in: circle(CGPoint(x: p.x - r * 0.3, y: p.y - r * 0.3), r * 0.35))
        }
        // The window's frame: a cross of muntins, in silhouette.
        let frame = inks.deep.mixed(with: .black, 0.4)
        let crossX = [0.5, 0.62, 0.38][variant], crossY = [0.46, 0.4, 0.52][variant]
        c.setFillColor(frame.cgColor)
        c.fill(CGRect(x: crossX - 0.012, y: 0, width: 0.024, height: 1))
        c.fill(CGRect(x: 0, y: crossY - 0.012, width: 1, height: 0.024))
        c.setFillColor(inks.light.cgColor(alpha: 0.12))
        c.fill(CGRect(x: crossX - 0.012, y: 0, width: pixel * 2, height: 1))
        c.fill(CGRect(x: 0, y: crossY - 0.012, width: 1, height: pixel * 2))
    }

    mutating func stars(count: Int, around center: CGPoint, above limit: Double = 0.85) {
        for _ in 0..<count {
            let p = CGPoint(x: random.unit(), y: random.unit() * limit)
            let near = max(0, 1 - hypot(p.x - center.x, p.y - center.y) * 1.4)
            let r = 0.0012 + pow(random.unit(), 6) * 0.006
            c.setFillColor(inks.light.cgColor(alpha: 0.35 + random.unit() * 0.55 - near * 0.3))
            c.fillEllipse(in: circle(p, r))
            if r > 0.004 { glowDisc(at: p, radius: r * 5, ink: inks.light, strength: 0.35) }
        }
    }

    // MARK: Grid

    mutating func grid() {
        let ground = inks.light.luminance > 0.7 && spec.palette == .paperInk ? inks.top : inks.top.mixed(with: inks.deep, 0.2)
        c.setFillColor(ground.cgColor)
        c.fill(CGRect(x: 0, y: 0, width: 1, height: 1))
        let cells = [3, 4, 3][variant]
        let margin = 0.08
        let gutter = 0.012
        let cell = (1 - margin * 2 - gutter * Double(cells - 1)) / Double(cells)
        let palette = [inks.main, inks.accent, inks.bottom, inks.light, inks.deep]
        // One feature spans two cells, the rest are modules.
        let featureRow = Int(random.unit() * Double(cells - 1)), featureColumn = Int(random.unit() * Double(cells - 1))
        for row in 0..<cells {
            for column in 0..<cells {
                let inFeature = (featureRow...featureRow + 1).contains(row) && (featureColumn...featureColumn + 1).contains(column)
                if inFeature { continue }
                let rect = CGRect(x: margin + Double(column) * (cell + gutter), y: margin + Double(row) * (cell + gutter), width: cell, height: cell)
                module(in: rect, colors: palette)
            }
        }
        let feature = CGRect(x: margin + Double(featureColumn) * (cell + gutter), y: margin + Double(featureRow) * (cell + gutter),
                             width: cell * 2 + gutter, height: cell * 2 + gutter)
        featureModule(in: feature)
    }

    mutating func module(in rect: CGRect, colors: [CoverInk]) {
        let back = colors[Int(random.unit() * 3)]
        let front = colors[(Int(random.unit() * 4) + 1) % colors.count]
        c.setFillColor(back.cgColor)
        c.fill(rect)
        let kind = spec.motif == .stars ? [0, 3, 4][Int(random.unit() * 3)] : Int(random.unit() * 6)
        c.saveGState()
        c.clip(to: rect)
        c.setFillColor(front.cgColor)
        switch kind {
        case 0: // Full circle.
            c.fillEllipse(in: rect.insetBy(dx: rect.width * 0.08, dy: rect.width * 0.08))
        case 1: // Quarter circle from a corner.
            let corner = [CGPoint(x: rect.minX, y: rect.minY), CGPoint(x: rect.maxX, y: rect.minY),
                          CGPoint(x: rect.maxX, y: rect.maxY), CGPoint(x: rect.minX, y: rect.maxY)][Int(random.unit() * 4)]
            c.fillEllipse(in: circle(corner, rect.width))
        case 2: // Half circle.
            c.fillEllipse(in: circle(CGPoint(x: rect.midX, y: random.unit() < 0.5 ? rect.minY : rect.maxY), rect.width / 2))
        case 3: // Stripes.
            var x = rect.minX
            while x < rect.maxX {
                c.fill(CGRect(x: x, y: rect.minY, width: rect.width / 14, height: rect.height))
                x += rect.width / 7
            }
        case 4: // Small dot.
            c.fillEllipse(in: circle(CGPoint(x: rect.midX, y: rect.midY), rect.width * 0.14))
        default: // Diagonal.
            let path = CGMutablePath()
            path.move(to: CGPoint(x: rect.minX, y: rect.maxY))
            path.addLine(to: CGPoint(x: rect.maxX, y: rect.minY))
            path.addLine(to: CGPoint(x: rect.maxX, y: rect.maxY))
            path.closeSubpath()
            c.addPath(path)
            c.fillPath()
        }
        c.restoreGState()
    }

    mutating func featureModule(in rect: CGRect) {
        c.saveGState()
        c.clip(to: rect)
        linear(rect: rect, stops: [(0, inks.top.mixed(with: inks.bottom, 0.3)), (1, inks.bottom)], vertical: true)
        let center = CGPoint(x: rect.midX, y: rect.midY + rect.height * 0.12)
        glowDisc(at: center, radius: rect.width * 0.7, ink: inks.accent, strength: inks.glow * 0.6)
        switch spec.motif {
        case .moon: moon(at: center, radius: rect.width * 0.3)
        case .planet: planet(at: center, radius: rect.width * 0.22)
        case .bloom: petals(center: center, radius: rect.width * 0.42, count: 10)
        default:
            c.saveGState()
            c.addEllipse(in: circle(center, rect.width * 0.32))
            c.clip()
            linear(rect: circle(center, rect.width * 0.32), stops: [(0, inks.light), (1, inks.accent)], vertical: true)
            c.restoreGState()
        }
        c.restoreGState()
    }

    // MARK: Light and shading

    func vignette() {
        // Light grounds keep clean paper corners; dark ones fall away into shadow.
        let strength = inks.top.luminance > 0.55 ? 0.08 : 0.42
        radialFill(center: CGPoint(x: 0.5, y: 0.5), radius: 0.78, stops: [(0, inks.deep), (0.7, inks.deep), (1, inks.deep)],
                   alphas: [0, 0, strength])
    }

    func glowDisc(at center: CGPoint, radius: Double, ink: CoverInk, strength: Double) {
        c.saveGState()
        c.setBlendMode(.screen)
        radialFill(center: center, radius: radius, stops: [(0, ink), (0.35, ink), (1, ink)],
                   alphas: [0.55 * strength, 0.18 * strength, 0])
        c.restoreGState()
    }

    func circle(_ center: CGPoint, _ radius: Double) -> CGRect {
        CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2)
    }

    func gradient(_ stops: [(Double, CoverInk)], alphas: [Double]?) -> CGGradient? {
        let colors = stops.enumerated().map { index, stop in stop.1.cgColor(alpha: alphas?[min(index, (alphas?.count ?? 1) - 1)] ?? 1) }
        return CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB), colors: colors as CFArray,
                          locations: stops.map { CGFloat(min(max($0.0, 0), 1)) })
    }

    func linear(rect: CGRect, stops: [(Double, CoverInk)], vertical: Bool, alphas: [Double]? = nil) {
        guard let gradient = gradient(stops, alphas: alphas) else { return }
        c.saveGState()
        c.clip(to: rect)
        let start = CGPoint(x: vertical ? rect.midX : rect.minX, y: vertical ? rect.minY : rect.midY)
        let end = CGPoint(x: vertical ? rect.midX : rect.maxX, y: vertical ? rect.maxY : rect.midY)
        c.drawLinearGradient(gradient, start: start, end: end, options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
        c.restoreGState()
    }

    func radialFill(center: CGPoint, radius: Double, stops: [(Double, CoverInk)], alphas: [Double]? = nil) {
        guard let gradient = gradient(stops, alphas: alphas) else { return }
        c.drawRadialGradient(gradient, startCenter: center, startRadius: 0, endCenter: center, endRadius: radius,
                             options: alphas == nil ? [.drawsAfterEndLocation] : [])
    }

    func fill(_ path: CGPath, stops: [(Double, CoverInk)], vertical: Bool = true, alphas: [Double]? = nil) {
        c.saveGState()
        c.addPath(path)
        c.clip()
        linear(rect: path.boundingBoxOfPath, stops: stops, vertical: vertical, alphas: alphas)
        c.restoreGState()
    }
}

// MARK: Print finish

/// The print textures and the treatment pass, through Core Image on the GPU.
enum Finish {
    nonisolated(unsafe) static let context = CIContext(options: [.workingColorSpace: CGColorSpace(name: CGColorSpace.sRGB) as Any,
                                                                 .cacheIntermediates: false])

    static func apply(_ texture: CoverSpec.Texture, to art: CGImage, inks: Inks, seed: UInt64, side: Int) -> CGImage? {
        var image = CIImage(cgImage: art)
        let extent = image.extent
        switch texture {
        case .clean:
            image = grain(image, amount: 0.035, seed: seed)
        case .grain:
            image = grain(image, amount: 0.1, seed: seed)
        case .halftone:
            image = halftone(image, side: side, seed: seed, strength: 0.22)
            image = grain(image, amount: 0.05, seed: seed)
        case .riso:
            image = misregister(image, side: side, seed: seed)
            image = grain(image, amount: 0.13, seed: seed)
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
