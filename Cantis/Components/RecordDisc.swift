import SwiftUI

/// The blank disc of the Record room. Grooves are cut from the rim inwards as `progress` grows.
struct RecordDisc: View {
    var progress: Double      // 0…1: share of the recording limit already cut
    var isCutting: Bool       // true while recording: the label turns and the cutter arm rests on the disc
    var seconds: Double       // clock driving the label's rotation

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        RecordDiscCanvas(progress: min(1, max(0, progress)),
                         seconds: reduceMotion ? 0 : seconds,
                         engagement: isCutting ? 1 : 0,
                         isBlank: progress <= 0 && !isCutting)
            .animation(reduceMotion ? nil : StudioMotion.turntableEngagement, value: isCutting)
            .aspectRatio(RecordDiscCanvas.width / RecordDiscCanvas.height, contentMode: .fit)
            .accessibilityHidden(true)
            .allowsHitTesting(false)
    }
}

/// Drawn on the same 240 × 222 sheet as `StudioTurntable`, so the two read as one family.
private struct RecordDiscCanvas: View, Animatable {
    static let width = 240.0
    static let height = 222.0
    private static let center = CGPoint(x: 114, y: 111)
    private static let pivot = CGPoint(x: 225, y: 28)
    private static let armLength = 115.0
    private static let outerGroove = 97.0
    private static let innerGroove = 44.0
    private static let grooveSpacing = 4.8

    var progress: Double
    var seconds: Double
    nonisolated var engagement: Double
    var isBlank: Bool

    nonisolated var animatableData: Double {
        get { engagement }
        set { engagement = newValue }
    }

    var body: some View {
        Canvas { context, size in
            let scale = min(size.width / Self.width, size.height / Self.height)
            context.translateBy(x: (size.width - Self.width * scale) / 2, y: (size.height - Self.height * scale) / 2)
            context.scaleBy(x: scale, y: scale)

            let center = Self.center
            func circle(_ point: CGPoint, _ radius: Double) -> Path {
                Path(ellipseIn: CGRect(x: point.x - radius, y: point.y - radius, width: 2 * radius, height: 2 * radius))
            }

            context.stroke(circle(center, 106), with: .color(StudioPalette.rule), lineWidth: 1)
            context.fill(circle(center, 102), with: .radialGradient(
                Gradient(colors: [Color(white: 0.07), Color(white: 0.02)]), center: center, startRadius: 30, endRadius: 102))
            context.stroke(circle(center, 102), with: .color(.white.opacity(0.4)), lineWidth: 0.9)

            // Uncut lacquer: faint rings where grooves will go.
            let span = Self.outerGroove - Self.innerGroove
            let rings = Int(span / Self.grooveSpacing) + 1
            for index in 0..<rings {
                let radius = Self.outerGroove - Double(index) * Self.grooveSpacing
                context.stroke(circle(center, radius), with: .color(.white.opacity(0.07)), lineWidth: 0.6)
            }

            // Cut grooves, rim inwards; the ring under the cutter is drawn as a growing arc.
            let cut = progress * Double(rings)
            let whole = min(rings, Int(cut))
            for index in 0..<whole {
                let radius = Self.outerGroove - Double(index) * Self.grooveSpacing
                context.stroke(circle(center, radius), with: .color(StudioPalette.pink.opacity(index.isMultiple(of: 2) ? 1 : 0.78)),
                               lineWidth: 1.4)
            }
            let tipRadius = Self.outerGroove - min(cut, Double(rings - 1)) * Self.grooveSpacing
            let tip = cutterTip(radius: tipRadius)
            if whole < rings, cut > Double(whole) {
                let radius = Self.outerGroove - Double(whole) * Self.grooveSpacing
                // The disc turns clockwise, so the groove cut so far runs clockwise on from the cutter.
                let start = atan2(tip.y - center.y, tip.x - center.x)
                let sweep = (cut - Double(whole)) * 2 * .pi
                let steps = max(2, Int(sweep / 0.05))
                var arc = Path()
                for step in 0...steps {
                    let angle = start + sweep * Double(step) / Double(steps)
                    let point = CGPoint(x: center.x + radius * cos(angle), y: center.y + radius * sin(angle))
                    if step == 0 { arc.move(to: point) } else { arc.addLine(to: point) }
                }
                context.stroke(arc, with: .color(StudioPalette.pink.opacity(whole.isMultiple(of: 2) ? 1 : 0.78)),
                               style: StrokeStyle(lineWidth: 1.4, lineCap: .round))
            }

            context.stroke(circle(center, 40), with: .color(.white.opacity(0.1)), lineWidth: 0.8)

            // The label: blank paper until something is cut, then pink and turning.
            var label = context
            label.translateBy(x: center.x, y: center.y)
            label.rotate(by: .degrees(seconds * 120))
            if isBlank {
                label.fill(circle(.zero, 33), with: .color(StudioPalette.paper))
                label.stroke(circle(.zero, 27), with: .color(.black.opacity(0.28)), style: StrokeStyle(lineWidth: 0.6, dash: [1, 2]))
            } else {
                label.fill(circle(.zero, 33), with: .color(StudioPalette.pink))
                label.stroke(circle(.zero, 27), with: .color(.white.opacity(0.48)), style: StrokeStyle(lineWidth: 0.6, dash: [1, 2]))
                var mark = Path()
                mark.move(to: CGPoint(x: -17, y: 0))
                for (x, y) in [(-10, 0), (-7, -9), (-3, 9), (3, -5), (7, 0), (17, 0)] {
                    mark.addLine(to: CGPoint(x: x, y: y))
                }
                label.stroke(mark, with: .color(.white), style: StrokeStyle(lineWidth: 1.6, lineCap: .round, lineJoin: .round))
                label.fill(circle(CGPoint(x: 0, y: -25), 1.8), with: .color(.white))
            }
            context.fill(circle(center, 3), with: .color(StudioPalette.backdrop))

            // The cutter arm: parked off the rim, lowered onto the groove being cut.
            let parked = 88.0
            let engaged = armAngle(radius: tipRadius)
            let angle = parked + (engaged - parked) * engagement
            var arm = context
            arm.translateBy(x: Self.pivot.x, y: Self.pivot.y)
            arm.fill(circle(.zero, 9), with: .color(StudioPalette.panel))
            arm.stroke(circle(.zero, 9), with: .color(.white.opacity(0.85)), lineWidth: 1.2)
            arm.rotate(by: .degrees(angle))
            var rod = Path()
            rod.move(to: .zero)
            rod.addLine(to: CGPoint(x: Self.armLength, y: 0))
            arm.stroke(rod, with: .color(.white.opacity(0.85)), style: StrokeStyle(lineWidth: 2, lineCap: .round))
            arm.translateBy(x: Self.armLength, y: 0)
            arm.rotate(by: .degrees(-30))
            let head = Path(roundedRect: CGRect(x: -7, y: -4, width: 15, height: 8), cornerRadius: 1.5)
            arm.fill(head, with: .color(.black))
            arm.stroke(head, with: .color(engagement > 0.5 ? StudioPalette.pink : .white), lineWidth: 1)
        }
    }

    /// The arm's angle (degrees, screen space) that puts its tip on a groove of `radius`.
    private func armAngle(radius: Double) -> Double {
        let dx = Self.center.x - Self.pivot.x, dy = Self.center.y - Self.pivot.y
        let distance = (dx * dx + dy * dy).squareRoot()
        let cosine = (distance * distance + Self.armLength * Self.armLength - radius * radius) / (2 * distance * Self.armLength)
        let offset = acos(min(1, max(-1, cosine)))
        return (atan2(dy, dx) - offset) * 180 / .pi
    }

    private func cutterTip(radius: Double) -> CGPoint {
        let angle = armAngle(radius: radius) * .pi / 180
        return CGPoint(x: Self.pivot.x + Self.armLength * cos(angle), y: Self.pivot.y + Self.armLength * sin(angle))
    }
}

#Preview("Blank, cutting, cut") {
    HStack(spacing: 24) {
        RecordDisc(progress: 0, isCutting: false, seconds: 0)
        RecordDisc(progress: 0.42, isCutting: true, seconds: 3)
        RecordDisc(progress: 0.6, isCutting: false, seconds: 0)
    }
    .frame(width: 720, height: 222)
    .padding()
    .background(StudioPalette.backdrop)
}
