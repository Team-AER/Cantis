import SwiftUI

/// A sound on the shelf: its jacket, printed from its name as on the Mac, with its record slid part way out to the
/// right. The record's label takes the sound's ink. Width is one and a half times the height.
struct MobileSoundSleeve: View {
    let name: String
    /// How far the record is out of the jacket, in jacket widths: 0 is home, 0.5 the shelf's resting place.
    var out: CGFloat = 0.5
    /// The record's label turns, as a playing record does.
    var turning = false
    /// The version number printed in the jacket's corner, or nil.
    var number: Int?

    static let aspect: CGFloat = 1.5

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.height, proxy.size.width / Self.aspect)
            ZStack(alignment: .leading) {
                MobileSoundRecord(ink: MobileSoundInk(name: name).color, turning: turning)
                    .frame(width: side * 0.92, height: side * 0.92)
                    .offset(x: side * 0.04 + side * out)
                RecordSleeve(name: name, tags: [])
                    .frame(width: side, height: side)
                    .shadow(color: .black.opacity(0.45), radius: 2, x: 2, y: 1)
                    .overlay(alignment: .bottomLeading) {
                        if let number {
                            Text(number, format: .number)
                                .font(.system(size: side * 0.2, design: .serif).italic())
                                .foregroundStyle(StudioPalette.backdrop)
                                .padding(.horizontal, side * 0.06)
                                .background(StudioPalette.paper.opacity(0.92), in: .rect(cornerRadius: side * 0.03))
                                .padding(side * 0.08)
                        }
                    }
            }
            .frame(width: side * Self.aspect, height: side, alignment: .leading)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
        }
        .aspectRatio(Self.aspect, contentMode: .fit)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }
}

/// Each sound's own ink, chosen by its name so it never changes from one launch to the next.
struct MobileSoundInk {
    static let amber = Color(red: 242 / 255, green: 184 / 255, blue: 75 / 255)
    let color: Color

    init(name: String) {
        let sum = name.utf8.reduce(0) { ($0 * 31 + Int($1)) % 997 }
        color = [StudioPalette.pink, StudioPalette.ink, Self.amber][sum % 3]
    }
}

/// The record in a sound's jacket: black lacquer, a few grooves, and a label in the sound's ink whose printed mark
/// turns at 33⅓ while `turning`. Reduce Motion keeps it still.
struct MobileSoundRecord: View {
    let ink: Color
    var turning = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(paused: !turning || reduceMotion)) { timeline in
            let angle = turning && !reduceMotion
                ? timeline.date.timeIntervalSinceReferenceDate.truncatingRemainder(dividingBy: 1.8) / 1.8 * 360 : 0
            Canvas { context, size in
                let side = min(size.width, size.height)
                let center = CGPoint(x: size.width / 2, y: size.height / 2)
                func circle(_ radius: CGFloat) -> Path {
                    Path(ellipseIn: CGRect(x: center.x - radius, y: center.y - radius, width: radius * 2, height: radius * 2))
                }
                context.fill(circle(side / 2), with: .color(Color(white: 0.02)))
                context.stroke(circle(side / 2 - 0.4), with: .color(.white.opacity(0.4)), lineWidth: 0.8)
                for share in [0.41, 0.33, 0.26] {
                    context.stroke(circle(side * share), with: .color(.white.opacity(0.1)), lineWidth: 0.6)
                }
                context.fill(circle(side * 0.18), with: .color(ink))
                var mark = context
                mark.translateBy(x: center.x, y: center.y)
                mark.rotate(by: .degrees(angle))
                mark.fill(Path(ellipseIn: CGRect(x: -side * 0.025, y: -side * 0.135, width: side * 0.05, height: side * 0.05)),
                          with: .color(StudioPalette.backdrop.opacity(0.45)))
                context.fill(circle(side * 0.022), with: .color(StudioPalette.backdrop))
            }
        }
        .accessibilityHidden(true)
    }
}

/// A version's number as it is printed on its label: paper with a dark serif numeral for a version that is
/// active, an outlined numeral for one that isn't.
struct MobileSoundVersionMark: View {
    let number: Int
    let active: Bool
    @ScaledMetric(relativeTo: .body) private var side: CGFloat = 36

    var body: some View {
        Text(number, format: .number)
            .font(.system(.body, design: .serif).italic())
            .foregroundStyle(active ? StudioPalette.backdrop : .primary)
            .minimumScaleFactor(0.5)
            .frame(width: side, height: side)
            .background {
                RoundedRectangle(cornerRadius: 6)
                    .fill(active ? StudioPalette.paper : .clear)
                    .strokeBorder(active ? .clear : StudioPalette.rule)
            }
            .accessibilityHidden(true)
    }
}

/// Where a sound or file is, as a small mark: a check when it is here, a filling ring while it downloads, iCloud
/// with an arrow while it is only in iCloud or still going up.
struct MobileSoundPlaceMark: View {
    enum Kind: Equatable {
        case here, inCloud, away, sending, failed, onlyHere
        case downloading(Double)
    }

    let kind: Kind
    var size: CGFloat = 20
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init(_ kind: Kind, size: CGFloat = 20) {
        self.kind = kind
        self.size = size
    }

    init(_ place: MobileSoundItemPlace, size: CGFloat = 20) {
        switch place {
        case .here: kind = .here
        case .sending: kind = .sending
        case .inCloud: kind = .inCloud
        case .away: kind = .away
        case .downloading: kind = .downloading(place.fraction)
        case .failed, .missing: kind = .failed
        case .onlyHere: kind = .onlyHere
        case .otherAccount: kind = .away
        }
        self.size = size
    }

    init(_ place: MobileSoundPlace, size: CGFloat = 20) {
        switch place {
        case .here: kind = .here
        case .sending: kind = .sending
        case .inCloud: kind = .inCloud
        case .away: kind = .away
        case .getting: kind = .downloading(place.fraction)
        case .failed: kind = .failed
        }
        self.size = size
    }

    var body: some View {
        Group {
            switch kind {
            case .here:
                Image(systemName: "checkmark.circle")
                    .foregroundStyle(.white.opacity(0.75))
            case .inCloud:
                Image(systemName: "icloud.and.arrow.down")
                    .foregroundStyle(StudioPalette.ink)
            case .onlyHere:
                // Here, and staying here: iCloud won't take it.
                Image(systemName: "iphone")
                    .foregroundStyle(.secondary)
            case .away:
                // In iCloud, out of reach while iCloud is off here: quiet, not a fault.
                Image(systemName: "icloud")
                    .foregroundStyle(.secondary)
            case .sending:
                Image(systemName: "icloud.and.arrow.up")
                    .foregroundStyle(.secondary)
            case .failed:
                Image(systemName: "exclamationmark.circle")
                    .foregroundStyle(MobileSoundInk.amber)
            case .downloading(let fraction):
                MobileSoundProgressRing(fraction: fraction)
                    .frame(width: size * 0.86, height: size * 0.86)
            }
        }
        .font(.system(size: size * 0.86))
        .frame(width: size, height: size)
        .contentTransition(.symbolEffect(.replace))
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: kind)
    }
}

/// A download's ring. It fills with what has arrived, and turns slowly while nothing has, so a transfer that
/// hasn't reported yet still reads as moving.
struct MobileSoundProgressRing: View {
    let fraction: Double
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var spin = false

    var body: some View {
        ZStack {
            Circle().stroke(.white.opacity(0.2), lineWidth: 2)
            Circle()
                .trim(from: 0, to: max(0.08, fraction))
                .stroke(StudioPalette.ink, style: StrokeStyle(lineWidth: 2, lineCap: .round))
                .rotationEffect(.degrees(-90))
                .animation(MobileStudioMotion.progress, value: fraction)
        }
        .rotationEffect(.degrees(spin && fraction <= 0 ? 360 : 0))
        .animation(spin && fraction <= 0 && !reduceMotion ? .linear(duration: 1.6).repeatForever(autoreverses: false) : .default,
                   value: spin)
        .onAppear { spin = true }
        .accessibilityHidden(true)
    }
}
