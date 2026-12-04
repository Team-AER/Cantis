import SwiftUI

/// One pressing of a personal sound: the sound's sleeve with its record peeking out. Every version
/// shares the sleeve print, because it is the same record. The record's label and the numbered
/// sticker take a colour from the press number, so neighbouring versions never look alike.
struct SoundVersionSleeve: View {
    /// Width over height. The sleeve is square and the record shows beyond its right edge.
    static let aspect: CGFloat = 1.3

    let soundName: String
    let number: Int

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.height, proxy.size.width / Self.aspect)
            let label = Self.label(for: number)
            ZStack(alignment: .leading) {
                PressedVinyl()
                    .overlay {
                        // The label is a third of the record, as `PressedVinyl` draws it.
                        Circle().fill(label.ink).padding(side * 0.94 / 3)
                            .overlay { Circle().fill(StudioPalette.backdrop).padding(side * 0.94 * 0.487) }
                    }
                    .frame(width: side * 0.94, height: side * 0.94)
                    .offset(x: side * (Self.aspect - 0.94))
                RecordSleeve(name: soundName, tags: [])
                    .frame(width: side, height: side)
                    .shadow(color: .black.opacity(0.45), radius: 2, x: 2, y: 2)
                    .overlay(alignment: .bottomLeading) {
                        Text(number, format: .number)
                            .font(.caption2.weight(.bold).monospacedDigit())
                            .foregroundStyle(label.text)
                            .minimumScaleFactor(0.5)
                            .frame(width: side * 0.36, height: side * 0.36)
                            .background(Circle().fill(label.ink))
                            .overlay { Circle().strokeBorder(.white.opacity(0.35), lineWidth: 0.6) }
                            .offset(x: -side * 0.06, y: side * 0.06)
                            .opacity(number > 0 ? 1 : 0)
                    }
            }
            .frame(width: side * Self.aspect, height: side, alignment: .leading)
        }
        .aspectRatio(Self.aspect, contentMode: .fit)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }

    /// Four label inks from the studio palette, in press order.
    static func label(for number: Int) -> (ink: Color, text: Color) {
        switch (max(1, number) - 1) % 4 {
        case 0: (StudioPalette.pink, .white)
        case 1: (StudioPalette.cobalt, .white)
        case 2: (.white.opacity(0.9), StudioPalette.backdrop)
        default: (StudioPalette.ink, StudioPalette.backdrop)
        }
    }
}

/// A training run's loss, drawn as one falling line. The last point is marked in the label pink.
struct LossSparkline: View {
    let values: [Double]

    var body: some View {
        Canvas { context, size in
            guard values.count > 1, let low = values.min(), let high = values.max() else { return }
            let span = max(high - low, 1e-9)
            let inset: CGFloat = 2
            func point(_ index: Int) -> CGPoint {
                CGPoint(x: inset + (size.width - 2 * inset) * CGFloat(index) / CGFloat(values.count - 1),
                        y: inset + (size.height - 2 * inset) * CGFloat(1 - (values[index] - low) / span))
            }
            var baseline = Path()
            baseline.move(to: CGPoint(x: 0, y: size.height - 0.5))
            baseline.addLine(to: CGPoint(x: size.width, y: size.height - 0.5))
            context.stroke(baseline, with: .color(StudioPalette.rule), lineWidth: 1)
            var line = Path()
            line.move(to: point(0))
            for index in 1..<values.count { line.addLine(to: point(index)) }
            context.stroke(line, with: .color(StudioPalette.ink), style: StrokeStyle(lineWidth: 1.25, lineCap: .round, lineJoin: .round))
            let end = point(values.count - 1)
            context.fill(Path(ellipseIn: CGRect(x: end.x - 2, y: end.y - 2, width: 4, height: 4)), with: .color(StudioPalette.pink))
        }
        .accessibilityElement()
        .accessibilityLabel("Training loss")
        .accessibilityValue(Self.summary(values))
    }

    static func summary(_ values: [Double]) -> String {
        guard let first = values.first, let last = values.last else { return "Not recorded" }
        let format = FloatingPointFormatStyle<Double>.number.precision(.fractionLength(3))
        return "From \(first.formatted(format)) to \(last.formatted(format))"
    }
}

/// A new version's sleeve leaving the press for its slot on the shelf. It starts over the pressing's
/// jacket at the jacket's size and tilt, rises a little and settles square in the row.
struct SleeveFlight: View, Animatable {
    nonisolated var progress: Double
    let from: CGRect
    let fromRotation: Double
    let to: CGRect
    let soundName: String
    let number: Int

    nonisolated var animatableData: Double {
        get { progress }
        set { progress = newValue }
    }

    var body: some View {
        let p = min(max(progress, 0), 1.08)
        let arc = sin(Double.pi * min(p, 1))
        // Align the sleeve, not the record beside it, with the jacket it leaves.
        let startScale = to.height > 0 ? from.height / to.height : 1
        let start = CGPoint(x: from.midX + (SoundVersionSleeve.aspect - 1) * from.height / 2, y: from.midY)
        let x = start.x + (to.midX - start.x) * p
        let y = start.y + (to.midY - start.y) * p - 18 * arc
        SoundVersionSleeve(soundName: soundName, number: number)
            .frame(width: to.width, height: to.height)
            .scaleEffect(startScale + (1 - startScale) * p)
            .rotationEffect(.degrees(fromRotation * (1 - p)))
            .shadow(color: .black.opacity(0.35 + 0.2 * arc), radius: 3 + 6 * arc, x: 3, y: 3 + 4 * arc)
            .opacity(min(1, p * 8))
            .position(x: x, y: y)
            .allowsHitTesting(false)
            .accessibilityHidden(true)
    }
}
