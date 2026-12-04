import SwiftUI

/// An empty mix laid out as the desk it will become, like the Library's empty shelves: the heading and the
/// page's one primary action, then the lanes waiting for audio. The first lane holds the demo piano
/// recording's sleeve, ready to drop in; the others are dashed slots with a faint trace of what will land there.
struct MobileMixEmptyLanes<Action: View>: View {
    let wide: Bool
    /// The bundled piano recording, when the app has one.
    let demo: URL?
    let addDemo: (URL) -> Void
    @ViewBuilder let action: Action
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 16) {
                    heading
                    Spacer(minLength: 0)
                    action
                }
                VStack(alignment: .leading, spacing: 14) {
                    heading
                    action
                }
            }
            VStack(spacing: 10) {
                if let demo {
                    demoLane(demo)
                }
                ForEach(0..<(demo == nil ? 3 : 2), id: \.self) { index in
                    waitingLane(index)
                }
            }
        }
        .padding(.vertical, 18)
        .overlay(alignment: .top) { Divider().overlay(StudioPalette.rule) }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var heading: some View {
        MobileLibraryEmptyHeading(title: "Lay down the first track",
                                  detail: "Import a recording from Files, add a take from Library, or start with the piano.")
            .layoutPriority(1)
    }

    /// The demo is the one lane already lit: its sleeve, its name and the invitation to add it.
    private func demoLane(_ url: URL) -> some View {
        let shape = RoundedRectangle(cornerRadius: 10)
        let sleeve: CGFloat = wide ? 84 : 62
        return Button { addDemo(url) } label: {
            HStack(spacing: 14) {
                RecordSleeve(print: .grooves)
                    .frame(width: sleeve, height: sleeve)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 5) {
                    Text("Piano recording")
                        .font(.system(.title3, design: .serif).italic())
                        .foregroundStyle(.primary)
                    Label("Add to Mix", systemImage: "plus")
                        .font(.subheadline.weight(.medium))
                        .foregroundStyle(StudioPalette.ink)
                }
                .fixedSize(horizontal: false, vertical: true)
                .layoutPriority(1)
                if !typeSize.isAccessibilitySize {
                    MobileMixGhostTrace(seed: 0)
                        .foregroundStyle(StudioPalette.ink.opacity(0.55))
                        .frame(maxWidth: .infinity, minHeight: 36, maxHeight: sleeve * 0.7)
                        .accessibilityHidden(true)
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(StudioPalette.ink.opacity(0.07), in: shape)
            .overlay { shape.strokeBorder(StudioPalette.ink.opacity(0.5)).allowsHitTesting(false) }
            .contentShape(shape)
        }
        .buttonStyle(MobileMixPressStyle())
        .contentShape(.hoverEffect, shape)
        .hoverEffect(.lift)
        .accessibilityLabel("Try the piano recording")
        .accessibilityHint("Adds a short piano recording as the first track")
    }

    private func waitingLane(_ index: Int) -> some View {
        let shape = RoundedRectangle(cornerRadius: 10)
        return MobileMixGhostTrace(seed: index + 1)
            .foregroundStyle(.white.opacity(0.07))
            .padding(.horizontal, 14)
            .padding(.vertical, 12)
            .frame(maxWidth: .infinity)
            .frame(height: wide ? 82 : 66)
            .background(.white.opacity(0.02), in: shape)
            .overlay { shape.strokeBorder(StudioPalette.rule, style: StrokeStyle(lineWidth: 1, dash: [5, 4])) }
            .opacity(index == 0 ? 1 : 0.6)
            .accessibilityHidden(true)
    }
}

/// A finger on the demo lane presses it in slightly, at the studio's press timing.
private struct MobileMixPressStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        // Scoped to the press itself, so the lane never animates being moved by the layout around it.
        configuration.label
            .animation(MobileStudioMotion.press) {
                $0.scaleEffect(configuration.isPressed && !reduceMotion ? 0.985 : 1)
                    .opacity(configuration.isPressed ? 0.85 : 1)
            }
    }
}

/// A made-up waveform for lanes that hold no audio yet, drawn in the foreground style.
struct MobileMixGhostTrace: View {
    let seed: Int

    var body: some View {
        Canvas { context, size in
            let bars = max(1, Int(size.width / 5))
            let middle = size.height / 2
            var trace = Path()
            for index in 0..<bars {
                let phase = Double(index + seed * 11)
                let envelope = sin(Double(index) / Double(bars) * .pi)
                let peak = 0.2 + 0.8 * abs(sin(phase * 0.47) * cos(phase * 0.13)) * (0.35 + 0.65 * envelope)
                let x = CGFloat(index) * 5 + 2.5
                let height = max(1, CGFloat(peak) * (middle - 2))
                trace.move(to: CGPoint(x: x, y: middle - height))
                trace.addLine(to: CGPoint(x: x, y: middle + height))
            }
            context.stroke(trace, with: .foreground, style: StrokeStyle(lineWidth: 1.6, lineCap: .round))
        }
    }
}
