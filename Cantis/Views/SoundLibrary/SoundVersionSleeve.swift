import SwiftUI

/// The colourway of one pressing. The press number picks it, so neighbouring versions never match:
/// the jacket print takes a treatment, an obi strip runs down its spine, and the record's label,
/// the strip and the number sticker share one ink.
struct SoundVersionColourway {
    enum Treatment { case duotone, original, mono, night }

    let ink: Color
    let text: Color
    let treatment: Treatment

    init(number: Int) {
        switch (max(1, number) - 1) % 4 {
        case 0: (ink, text, treatment) = (StudioPalette.pink, .primary, .duotone)
        case 1: (ink, text, treatment) = (StudioPalette.cobalt, .primary, .original)
        case 2: (ink, text, treatment) = (.primary, StudioPalette.backdrop, .mono)
        default: (ink, text, treatment) = (StudioPalette.ink, StudioPalette.backdrop, .night)
        }
    }
}

/// A version's jacket: the sound's own print in the version's colourway, with an obi strip and
/// its number. Number 0 is the sound before any version, the plain print.
struct SoundVersionJacket: View {
    let soundName: String
    let number: Int

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.width, proxy.size.height)
            let colourway = SoundVersionColourway(number: number)
            let corner = side * 0.055
            treated(RecordSleeve(name: soundName, tags: []), colourway.treatment)
                .frame(width: side, height: side)
                .overlay(alignment: .leading) {
                    if number > 0 {
                        Rectangle().fill(colourway.ink)
                            .frame(width: side * 0.12)
                            .overlay(alignment: .trailing) { Rectangle().fill(StudioPalette.rule).frame(width: 0.6) }
                    }
                }
                .clipShape(.rect(cornerRadius: corner))
                .overlay { RoundedRectangle(cornerRadius: corner).strokeBorder(StudioPalette.rule, lineWidth: 0.6) }
                .overlay(alignment: .bottomTrailing) {
                    if number > 0 {
                        Text(number, format: .number)
                            .font(.caption2.weight(.bold).monospacedDigit())
                            .foregroundStyle(colourway.text)
                            .minimumScaleFactor(0.5)
                            .frame(width: side * 0.3, height: side * 0.3)
                            .background(Circle().fill(colourway.ink))
                            .overlay { Circle().strokeBorder(StudioPalette.rule, lineWidth: 0.6) }
                            .padding(side * 0.06)
                    }
                }
        }
        .aspectRatio(1, contentMode: .fit)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }

    @ViewBuilder
    private func treated(_ sleeve: RecordSleeve, _ treatment: SoundVersionColourway.Treatment) -> some View {
        switch treatment {
        case .original: sleeve
        case .mono: sleeve.saturation(0).contrast(1.08)
        case .night: sleeve.saturation(0.35).brightness(-0.14)
        case .duotone:
            // Keep the print's light and shade and take the pink's hue, as a two-ink reprint would.
            sleeve
                .overlay { Rectangle().fill(StudioPalette.pink).blendMode(.color) }
                .compositingGroup()
        }
    }
}

/// A version's record: the pressed vinyl with the version's label ink and a printed mark that
/// shows it turning.
struct SoundVersionRecord: View {
    let number: Int
    var angle: Double = 0

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.width, proxy.size.height)
            let ink = number > 0 ? SoundVersionColourway(number: number).ink : StudioPalette.pink
            PressedVinyl()
                .overlay {
                    // The label is the inner third of the record, as `PressedVinyl` draws it.
                    ZStack {
                        Circle().fill(ink)
                        Canvas { context, size in
                            let s = min(size.width, size.height)
                            var arc = Path()
                            arc.addArc(center: CGPoint(x: s / 2, y: s / 2), radius: s * 0.38,
                                       startAngle: .degrees(-150), endAngle: .degrees(-40), clockwise: false)
                            context.stroke(arc, with: .color(.primary.opacity(0.85)), style: StrokeStyle(lineWidth: max(0.8, s * 0.04), lineCap: .round))
                        }
                        .rotationEffect(.degrees(angle))
                        Circle().fill(StudioPalette.backdrop).padding(side * 0.153)
                    }
                    .padding(side / 3)
                }
                .frame(width: side, height: side)
        }
        .aspectRatio(1, contentMode: .fit)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }
}

/// One pressing on the shelf: the version's jacket with its record out to the right, far enough
/// that the label ink reads. The active version's record sits further out; hovering slides any
/// record out a little, as jackets do in Library and Compose; the draft's version turns slowly.
struct SoundVersionSleeve: View {
    /// Width over height, room for the active record when hovered.
    static let aspect: CGFloat = 1.68
    /// Record centre from the jacket's leading edge, in jacket widths.
    static let restingCentre: CGFloat = 1.0
    static let activeCentre: CGFloat = 1.16
    static let hoverLift: CGFloat = 0.06
    static let recordDiameter: CGFloat = 0.9
    /// A slow 10 rpm for the version a draft uses, a third of the render's full speed.
    static let draftDegreesPerSecond = 60.0

    let soundName: String
    let number: Int
    var active = false
    var hovered = false
    var turning = false
    /// Overrides the record's centre and size, for a sleeve still leaving the press.
    var recordCentre: CGFloat? = nil
    var recordSize: CGFloat? = nil

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.height, proxy.size.width / Self.aspect)
            let diameter = side * (recordSize ?? Self.recordDiameter)
            let centre = recordCentre ?? ((active ? Self.activeCentre : Self.restingCentre) + (hovered ? Self.hoverLift : 0))
            ZStack(alignment: .leading) {
                record
                    .frame(width: diameter, height: diameter)
                    .offset(x: side * centre - diameter / 2)
                SoundVersionJacket(soundName: soundName, number: number)
                    .frame(width: side, height: side)
                    .shadow(color: StudioPalette.backdrop.opacity(0.6), radius: 2, x: 2, y: 2)
            }
            .frame(width: side * Self.aspect, height: side, alignment: .leading)
            .animation(reduceMotion ? nil : .spring(duration: 0.32, bounce: 0.08), value: active)
            .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: hovered)
        }
        .aspectRatio(Self.aspect, contentMode: .fit)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }

    @ViewBuilder private var record: some View {
        if turning && !reduceMotion {
            TimelineView(.animation(minimumInterval: 1 / 30, paused: scenePhase == .background)) { context in
                SoundVersionRecord(number: number,
                                   angle: context.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 6) * Self.draftDegreesPerSecond)
            }
        } else {
            SoundVersionRecord(number: number)
        }
    }
}

/// A training run's loss, drawn as one falling line. The last point is marked in the label pink.
/// Rows of one sound share `range`, so their curves compare at a glance.
struct LossSparkline: View {
    let values: [Double]
    var range: ClosedRange<Double>? = nil

    static let help = "Training loss — lower is closer to your recordings"

    var body: some View {
        Canvas { context, size in
            let finite = values.filter(\.isFinite)
            guard finite.count > 1, finite.count == values.count,
                  let low = range?.lowerBound ?? finite.min(), let high = range?.upperBound ?? finite.max(),
                  low.isFinite, high.isFinite else { return }
            // A flat curve, or a range with no height, draws as a level line through the middle.
            let flat = !(high - low).isFinite || high - low <= 1e-12
            let span = flat ? 1 : high - low
            let inset: CGFloat = 2
            func point(_ index: Int) -> CGPoint {
                let level = flat ? 0.5 : min(max((values[index] - low) / span, 0), 1)
                return CGPoint(x: inset + (size.width - 2 * inset) * CGFloat(index) / CGFloat(values.count - 1),
                               y: inset + (size.height - 2 * inset) * CGFloat(1 - level))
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
        .help(Self.help)
        .accessibilityElement()
        .accessibilityLabel("Training loss")
        .accessibilityValue(Self.summary(values))
        .accessibilityHint("Lower is closer to your recordings")
    }

    static func summary(_ values: [Double]) -> String {
        guard let first = values.first, let last = values.last else { return "Not recorded" }
        let format = FloatingPointFormatStyle<Double>.number.precision(.fractionLength(3))
        return "From \(first.formatted(format)) to \(last.formatted(format))"
    }

    /// One scale for every curve of a sound.
    static func sharedRange(_ versions: [SoundVersion]) -> ClosedRange<Double>? {
        let all = versions.flatMap(\.lossCurve).filter(\.isFinite)
        guard let low = all.min(), let high = all.max(), high > low, (high - low).isFinite else { return nil }
        return low...high
    }
}

/// A new version's sleeve leaving the press for its slot on the shelf. It starts exactly over the
/// press's jacket and record, at their size and tilt, rises a little and settles square in the row
/// with its record out as the active version.
struct SleeveFlight: View, Animatable {
    nonisolated var progress: Double
    let from: CGRect
    let fromRotation: Double
    let to: CGRect
    let soundName: String
    let number: Int

    /// Where the press holds its record, in jacket widths from the jacket's leading edge.
    static let pressRecordCentre: CGFloat = 1.07
    static let pressRecordSize: CGFloat = 1.0

    nonisolated var animatableData: Double {
        get { progress }
        set { progress = newValue }
    }

    var body: some View {
        let p = min(max(progress, 0), 1.08)
        let arc = sin(Double.pi * min(p, 1))
        let startScale = to.height > 0 ? from.height / to.height : 1
        // Align the jacket, not the whole sleeve, with the press's jacket.
        let start = CGPoint(x: from.midX + (SoundVersionSleeve.aspect - 1) * from.height / 2, y: from.midY)
        let x = start.x + (to.midX - start.x) * p
        let y = start.y + (to.midY - start.y) * p - 18 * arc
        let mix = CGFloat(min(p, 1))
        SoundVersionSleeve(
            soundName: soundName, number: number,
            recordCentre: Self.pressRecordCentre + (SoundVersionSleeve.activeCentre - Self.pressRecordCentre) * mix,
            recordSize: Self.pressRecordSize + (SoundVersionSleeve.recordDiameter - Self.pressRecordSize) * mix
        )
        .frame(width: to.width, height: to.height)
        .scaleEffect(startScale + (1 - startScale) * p)
        // Turn about the jacket's centre, as the press tilts it.
        .rotationEffect(.degrees(fromRotation * (1 - p)), anchor: UnitPoint(x: 0.5 / SoundVersionSleeve.aspect, y: 0.5))
        .shadow(color: StudioPalette.backdrop.opacity(0.5 + 0.25 * arc), radius: 3 + 6 * arc, x: 3, y: 3 + 4 * arc)
        .position(x: x, y: y)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}
