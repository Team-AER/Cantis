import SwiftUI

/// A draft's jacket opens when the musician opens the deeper controls.
/// The entrance settles once. The illustration has no idle display loop.
struct StudioPressing: View {
    var mode: GenerationMode = .text2music
    var tags: [String] = []
    var expanded = false

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var presented = false
    #if os(iOS)
    @Environment(MobileSleeveSession.self) private var session: MobileSleeveSession?
    @Environment(\.scenePhase) private var scenePhase
    #endif

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.height * 0.83, proxy.size.width * 0.53)
            let open = presented || reduceMotion
            ZStack {
                PressedVinyl()
                    .rotationEffect(.degrees(open ? (expanded ? 28 : 4) : -38))
                    .offset(x: side * (open ? (expanded ? 0.47 : 0.33) : -0.08))
                Group {
                    if tags.isEmpty {
                        SoundPrint(mode: mode)
                    } else {
                        RecordSleeve(name: tags.joined(separator: " "), tags: tags)
                    }
                }
                .id(tags.isEmpty ? mode.rawValue : tags.joined(separator: " "))
                .transition(.opacity)
                .shadow(color: .black.opacity(0.48), radius: 3, x: 3, y: 3)
                .rotationEffect(.degrees(open ? (expanded ? -10 : -6) : -2))
                .offset(x: -side * (expanded ? 0.27 : 0.24))
            }
            .frame(width: side, height: side)
            .position(x: proxy.size.width * 0.5, y: proxy.size.height * 0.5)
            .animation(reduceMotion ? nil : .smooth(duration: 0.3), value: mode)
            .animation(reduceMotion ? nil : .smooth(duration: 0.25), value: tags)
            .animation(reduceMotion ? nil : .spring(duration: 0.55, bounce: 0.1), value: expanded)
        }
        .accessibilityHidden(true)
        .allowsHitTesting(false)
        #if os(iOS)
        .task(id: scenePhase) {
            guard scenePhase == .active else { return }
            guard !reduceMotion, session?.hasPresented != true else {
                presented = true
                session?.hasPresented = true
                return
            }
            // Commit the tucked pose before animating the next frame.
            try? await Task.sleep(for: .milliseconds(24))
            guard !Task.isCancelled else { return }
            session?.hasPresented = true
            withAnimation(.spring(duration: 0.8, bounce: 0.08)) { presented = true }
        }
        #else
        .onAppear {
            withAnimation(reduceMotion ? nil : .spring(duration: 0.8, bounce: 0.08)) { presented = true }
        }
        #endif
    }
}

struct PressedVinyl: View {
    var body: some View {
        Canvas { context, size in
            let side = min(size.width, size.height)
            context.scaleBy(x: side / 180, y: side / 180)
            let center = CGPoint(x: 90, y: 90)
            func ring(_ inset: Double) -> Path {
                Path(ellipseIn: CGRect(x: inset, y: inset, width: 180 - 2 * inset, height: 180 - 2 * inset))
            }
            let rim = ring(1)
            let reflection = Gradient(colors: [Color(white: 0.08), Color(white: 0.25), Color(white: 0.035),
                                               Color(white: 0.09), Color(white: 0.23), Color(white: 0.035), Color(white: 0.08)])
            context.fill(rim, with: .conicGradient(reflection, center: center, angle: .degrees(-22)))
            context.stroke(rim, with: .color(.white.opacity(0.48)), lineWidth: 0.9)
            for inset in stride(from: 4.0, to: 55, by: 2.9) {
                context.stroke(ring(inset), with: .color(.white.opacity(0.14)), lineWidth: 0.6)
            }
            context.fill(ring(60), with: .color(StudioPalette.pink))
            context.stroke(ring(65), with: .color(.black.opacity(0.42)), lineWidth: 0.7)
            context.fill(ring(87.7), with: .color(StudioPalette.backdrop))
        }
    }
}

/// A line engraving with four variations for the four starting points.
private struct SoundPrint: View {
    let mode: GenerationMode

    var body: some View {
        Canvas { context, size in
            context.scaleBy(x: size.width / 180, y: size.height / 180)
            let paper = Path(CGRect(x: 0, y: 0, width: 180, height: 180))
            context.fill(paper, with: .color(StudioPalette.cobalt))
            context.clip(to: paper)
            // Fold parallel ink lines over a pair of broad raised forms.
            let displacement: Double = switch mode {
            case .text2music, .text2musicLM: 0
            case .cover: 18
            case .repaint: -17
            case .instrumentLayer: -17
            case .extract: 32
            }
            for index in 0..<36 {
                let base = 42 + Double(index) * 4.25
                var line = Path()
                for x in stride(from: -2.0, through: 182.0, by: 2.0) {
                    let first = (x - 69 - displacement - 0.39 * Double(index)) / 29
                    let second = (x - 127 + 0.56 * Double(index)) / 23
                    let height = 43 * exp(-first * first) + 18 * exp(-second * second)
                    let y = base - height * (0.72 + 0.26 * cos(Double(index) / 9))
                    let point = CGPoint(x: x, y: y)
                    if x == -2 { line.move(to: point) } else { line.addLine(to: point) }
                }
                let bright = (4...11).contains(index)
                context.stroke(line, with: .color(bright ? .white.opacity(0.94) : .black.opacity(0.78)), lineWidth: bright ? 1.15 : 1.45)
            }
            context.stroke(paper, with: .color(.white.opacity(0.38)), lineWidth: 1)
        }
        .clipShape(.rect(cornerRadius: 1.5))
    }
}
