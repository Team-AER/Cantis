import SwiftUI

enum StudioPalette {
    static let backdrop = Color(red: 8/255, green: 8/255, blue: 10/255)
    static let panel = Color(red: 12/255, green: 12/255, blue: 16/255)
    static let cobalt = Color(red: 31/255, green: 92/255, blue: 1)
    static let ink = Color(red: 107/255, green: 149/255, blue: 1)
    static let pink = Color(red: 1, green: 91/255, blue: 156/255)
    static let rule = Color.white.opacity(0.14)
    /// The sleeve's printed paper.
    static let paper = Color(white: 0.91)
}

struct StudioGrid: View {
    var body: some View {
        Canvas { context, size in
            for y in stride(from: 12.0, to: size.height, by: 24) {
                for x in stride(from: 12.0, to: size.width, by: 24) {
                    context.fill(Path(ellipseIn: CGRect(x: x, y: y, width: 1.5, height: 1.5)), with: .color(.white.opacity(0.14)))
                }
            }
        }
        .background(StudioPalette.backdrop)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }
}

/// Coordinates describe the platter, pickup and half-circle meter in the
/// Cantis website illustration. The player supplies its own clock and FFT.
struct StudioTurntable: View, Animatable {
    var seconds: Double = 0
    var magnitudes: [Float] = []
    /// The spectrum meter beside the turntable. A small player without a take leaves it out.
    var showsMeter = true
    nonisolated var engagement: Double = 0
    nonisolated var animatableData: Double {
        get { engagement }
        set { engagement = newValue }
    }

    var body: some View {
        let width: Double = showsMeter ? 400 : 240
        Canvas { context, size in
            let scale = min(size.width / width, size.height / 222)
            context.translateBy(x: (size.width - width * scale) / 2, y: (size.height - 222 * scale) / 2)
            context.scaleBy(x: scale, y: scale)

            let center = CGPoint(x: 114, y: 111)
            func circle(_ point: CGPoint, _ radius: Double) -> Path {
                Path(ellipseIn: CGRect(x: point.x-radius, y: point.y-radius, width: 2*radius, height: 2*radius))
            }
            context.stroke(circle(center, 106), with: .color(StudioPalette.rule), lineWidth: 1)
            context.fill(circle(center, 100), with: .radialGradient(
                Gradient(colors: [Color(white: 0.12), .black]), center: center, startRadius: 20, endRadius: 100))
            context.stroke(circle(center, 100), with: .color(.white.opacity(0.4)), lineWidth: 0.9)
            for radius in stride(from: 40.0, through: 95, by: 7) {
                context.stroke(circle(center, radius), with: .color(.white.opacity(0.13)), lineWidth: 0.7)
            }
            var label = context
            label.translateBy(x: center.x, y: center.y)
            label.rotate(by: .degrees(seconds * 40))
            label.fill(circle(.zero, 33), with: .color(StudioPalette.cobalt))
            label.stroke(circle(.zero, 27), with: .color(.white.opacity(0.48)), style: StrokeStyle(lineWidth: 0.6, dash: [1, 2]))
            var mark = Path()
            mark.move(to: CGPoint(x: -17, y: 0))
            for (x, y) in [(-10,0),(-7,-9),(-3,9),(3,-5),(7,0),(17,0)] {
                mark.addLine(to: CGPoint(x: x, y: y))
            }
            label.stroke(mark, with: .color(.white), style: StrokeStyle(lineWidth: 1.6, lineCap: .round, lineJoin: .round))
            label.fill(circle(CGPoint(x: 0, y: -25), 1.8), with: .color(.white))

            var arm = context
            arm.translateBy(x: 225, y: 28)
            arm.rotate(by: .degrees(-38 * (1 - engagement)))
            arm.fill(circle(.zero, 9), with: .color(StudioPalette.panel))
            arm.stroke(circle(.zero, 9), with: .color(.white.opacity(0.85)), lineWidth: 1.2)
            var needle = Path()
            needle.move(to: .zero)
            needle.addLine(to: CGPoint(x: -91, y: 70))
            arm.stroke(needle, with: .color(.white.opacity(0.85)), style: StrokeStyle(lineWidth: 2, lineCap: .round))
            arm.translateBy(x: -91, y: 70)
            arm.rotate(by: .degrees(-37))
            let cartridge = Path(roundedRect: CGRect(x: -7, y: -4, width: 15, height: 8), cornerRadius: 1.5)
            arm.fill(cartridge, with: .color(.black))
            arm.stroke(cartridge, with: .color(.white), lineWidth: 1)

            guard showsMeter else { return }
            let hub = CGPoint(x: 326, y: 118)
            context.stroke(circle(hub, 25), with: .color(StudioPalette.rule), lineWidth: 1)
            for index in 0..<33 {
                let angle = Double(index) * .pi / 32 - .pi
                let level = magnitudes.isEmpty ? 0 : Double(magnitudes[index * magnitudes.count / 33])
                let extent = 5 + 48 * min(1, max(0, level))
                let dx = cos(angle), dy = sin(angle)
                let start = CGPoint(x: hub.x + 30*dx, y: hub.y + 30*dy)
                let end = CGPoint(x: start.x + extent*dx, y: start.y + extent*dy)
                var bar = Path()
                bar.move(to: start)
                bar.addLine(to: end)
                context.stroke(bar, with: .linearGradient(Gradient(colors: [StudioPalette.pink, StudioPalette.cobalt]),
                                                          startPoint: start, endPoint: end),
                               style: StrokeStyle(lineWidth: 2.25, lineCap: .round))
            }
        }
        .aspectRatio(width / 222, contentMode: .fit)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }
}

#if os(macOS)
/// The artwork follows the draft, so loading a new preset changes its sleeve.
struct StudioIntroduction: View {
    @Environment(SettingsViewModel.self) private var settings
    @Environment(GenerationViewModel.self) private var draft

    var body: some View {
        StudioPageIntroduction(lead: draft.mode == .text2music ? "Music" : "Audio", accent: "studio.") {
            Text(draft.mode == .text2music
                 ? "Start with a description or a preset. Add lyrics if you like."
                 : "Choose a clip to reinterpret, edit, or use as a reference.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            StudioModePicker()
        } artwork: {
            if draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio {
                StudioInstrument(page: .audio)
            } else {
                StudioPressing(mode: draft.mode, tags: draft.tags, expanded: settings.advancedStudio)
            }
        }
    }
}

struct StudioPageIntroduction<Details: View, Artwork: View>: View {
    let lead: String
    let accent: String
    @ViewBuilder let details: Details
    @ViewBuilder let artwork: Artwork

    var body: some View {
        HStack(spacing: 18) {
            VStack(alignment: .leading, spacing: 12) {
                StudioTitle(lead: lead, accent: accent, size: 46)
                details
            }
            .layoutPriority(1)
            Spacer(minLength: 0)
            artwork
                .frame(minWidth: 84, maxWidth: 300)
                .frame(height: 150)
                .accessibilityHidden(true)
        }
    }
}

extension View {
    func studioPageWidth() -> some View {
        padding(.horizontal, 28)
            .frame(maxWidth: 990, alignment: .leading)
            .frame(maxWidth: .infinity)
    }
}

#endif

struct StudioTitle: View {
    let lead: String
    let accent: String
    let size: CGFloat

    var body: some View {
        Text("\(Text(lead).font(.system(size: size, weight: .medium))) \(Text(accent).font(.system(size: size + 1, design: .serif).italic()))")
            .font(.system(size: size))
            .tracking(-size * 0.047)
            .foregroundStyle(.primary)
            .accessibilityAddTraits(.isHeader)
    }
}
