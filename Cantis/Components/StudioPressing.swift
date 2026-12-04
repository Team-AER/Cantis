import SwiftUI

/// A draft's jacket opens when the musician opens the deeper controls.
/// The entrance settles once. The illustration has no idle display loop: the record only turns while a take renders
/// or plays.
struct StudioPressing: View {
    var mode: GenerationMode = .text2music
    var tags: [String] = []
    /// A take's title. With one, the sleeve is that take's print, as Library draws it.
    var title: String?
    var expanded = false
    /// Render progress from 0 to 1, or nil when nothing is rendering. Below 1 the record slips out of the jacket
    /// and turns, speeding towards 33⅓ rpm as the render advances. Reaching 1 spins it down and prints the sleeve.
    var progress: Double? = nil
    /// Changing this turns the sleeve over to its new art, as when a preset is chosen, instead of cross-fading.
    var turnover = 0
    /// While a take plays the record sits out of the jacket turning at 33⅓ rpm. Pausing stops it.
    var playing = false

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var presented = false
    /// The art on the sleeve. It trails the inputs so a turnover can show the old art on the way out.
    @State private var shown: Sleeve?
    @State private var flip = 0.0
    @State private var flips = 0
    @State private var out = false
    @State private var platter = Platter()
    @State private var peak = 0.0
    @State private var printing = false
    @State private var printed = 1.0
    @State private var printsWhenStill = false
    @Environment(\.scenePhase) private var scenePhase
    #if os(iOS)
    @Environment(MobileSleeveSession.self) private var session: MobileSleeveSession?
    #endif

    private struct Sleeve: Equatable {
        var mode: GenerationMode
        var tags: [String]
        var title: String?
        var name: String? { title ?? (tags.isEmpty ? nil : tags.joined(separator: " ")) }
        var id: String { name.map { "\($0)|\(tags.joined(separator: ","))" } ?? mode.rawValue }
    }

    private struct Cover: Equatable {
        var sleeve: Sleeve
        var turnover: Int
    }

    private enum Phase { case resting, turning, pressed }

    private var phase: Phase {
        if playing { return .turning }
        guard let progress else { return .resting }
        return progress >= 1 ? .pressed : .turning
    }

    private var sleeve: Sleeve { Sleeve(mode: mode, tags: tags, title: title) }

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.height * 0.83, proxy.size.width * 0.53)
            let open = presented || reduceMotion
            let art = shown ?? sleeve
            ZStack {
                PressedVinyl()
                    .overlay { spinningLabel }
                    .rotationEffect(.degrees(out ? 0 : open ? (expanded ? 28 : 4) : -38))
                    .offset(x: side * (out ? 0.46 : open ? (expanded ? 0.47 : 0.33) : -0.08))
                ZStack {
                    if printing {
                        // The unprinted jacket the art prints onto.
                        RoundedRectangle(cornerRadius: 1.5)
                            .fill(Color(white: 0.16))
                            .overlay { RoundedRectangle(cornerRadius: 1.5).strokeBorder(.white.opacity(0.3), lineWidth: 0.75) }
                    }
                    Group {
                        if let name = art.name {
                            RecordSleeve(name: name, tags: art.tags)
                        } else {
                            SoundPrint(mode: art.mode)
                        }
                    }
                    .id(art.id)
                    .transition(.opacity)
                    // A new pressing prints from left to right. Reduce Motion fades it in instead.
                    .opacity(reduceMotion ? printed : 1)
                    .mask(alignment: .leading) {
                        Rectangle().scaleEffect(x: reduceMotion ? 1 : printed, anchor: .leading)
                    }
                }
                .rotation3DEffect(.degrees(flip), axis: (x: 0, y: 1, z: 0), perspective: 0.4)
                .shadow(color: .black.opacity(0.48), radius: 3, x: 3, y: 3)
                .rotationEffect(.degrees(out ? -4 : open ? (expanded ? -10 : -6) : -2))
                .offset(x: -side * (out ? 0.3 : expanded ? 0.27 : 0.24))
            }
            .frame(width: side, height: side)
            .position(x: proxy.size.width * 0.5, y: proxy.size.height * 0.5)
            .animation(reduceMotion ? nil : .spring(duration: 0.55, bounce: 0.1), value: expanded)
        }
        .accessibilityHidden(true)
        .allowsHitTesting(false)
        .onAppear { shown = shown ?? sleeve }
        .onChange(of: Cover(sleeve: sleeve, turnover: turnover)) { old, cover in show(cover, after: old) }
        .onChange(of: progress) { _, value in
            guard !playing, let value, value < 1, out else { return }
            peak = max(peak, value)
            if !reduceMotion { platter.set(rpm: Platter.rpm(for: peak), at: .now) }
        }
        .task(id: phase) { await follow(phase) }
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

    /// The printed label turns with the record. The groove sheen stays put, as light does on a real platter.
    @ViewBuilder private var spinningLabel: some View {
        if platter.isIdle {
            VinylLabelMark().rotationEffect(.degrees(platter.angle))
        } else {
            TimelineView(.animation(minimumInterval: 1 / 30, paused: timelinePaused)) { context in
                VinylLabelMark().rotationEffect(.degrees(platter.angle(at: context.date)))
            }
        }
    }

    /// A Mac window that loses focus mid-render is still on screen, so only a hidden app stops the record.
    private var timelinePaused: Bool {
        #if os(macOS)
        scenePhase == .background
        #else
        scenePhase != .active
        #endif
    }

    private func show(_ cover: Cover, after old: Cover) {
        guard cover.turnover != old.turnover, !reduceMotion else {
            withAnimation(reduceMotion ? nil : .smooth(duration: cover.sleeve.mode != old.sleeve.mode ? 0.3 : 0.25)) {
                shown = cover.sleeve
            }
            return
        }
        // A turnover turns the sleeve edge-on, swaps the art out of sight and brings the new face round.
        flips &+= 1
        let turn = flips
        withAnimation(.easeIn(duration: 0.12)) {
            flip = 90
        } completion: {
            guard turn == flips else { return }
            var instant = Transaction()
            instant.disablesAnimations = true
            withTransaction(instant) {
                shown = cover.sleeve
                flip = -90
            }
            Task {
                // Commit the edge-on pose on the far side first, or the turn would animate back from 90°.
                try? await Task.sleep(for: .milliseconds(16))
                guard turn == flips else { return }
                withAnimation(.easeOut(duration: 0.16)) { flip = 0 }
            }
        }
    }

    private func follow(_ phase: Phase) async {
        switch phase {
        case .turning:
            printed = 1
            printing = false
            printsWhenStill = false
            peak = playing ? 1 : max(0, min(progress ?? 0, 0.999))
            withAnimation(reduceMotion ? nil : .spring(duration: 0.6, bounce: 0.12)) { out = true }
            if !reduceMotion { platter.set(rpm: Platter.rpm(for: peak), at: .now) }
        case .resting, .pressed:
            guard out else {
                // A print that a phase change interrupted before it began still runs.
                if printing && printed == 0 { await printSleeve() }
                return
            }
            // A take that finished keeps its print even if it is acknowledged while the record slows.
            if phase == .pressed { printsWhenStill = true }
            if !reduceMotion {
                platter.stop(at: .now)
                // A second phase change during the spin-down waits only for what is left of it.
                let remaining = platter.remainingSpin(at: .now)
                if remaining > 0 {
                    try? await Task.sleep(for: .seconds(remaining))
                    guard !Task.isCancelled else { return }
                }
            }
            platter.rest()
            withAnimation(reduceMotion ? nil : .spring(duration: 0.5, bounce: 0.08)) { out = false }
            guard printsWhenStill else { return }
            printsWhenStill = false
            await printSleeve()
        }
    }

    private func printSleeve() async {
        printed = 0
        printing = true
        // Commit the blank jacket before printing onto it. The print runs even if the phase moves on meanwhile.
        try? await Task.sleep(for: .milliseconds(24))
        withAnimation(.easeInOut(duration: reduceMotion ? 0.35 : 0.7)) {
            printed = 1
        } completion: {
            if printed == 1 { printing = false }
        }
    }
}

/// The record's rotation: a speed and the angle it had when that speed was set, so the turntable can change speed
/// with progress without jumping, and coast to rest when the render ends. Shared with the iPhone and iPad render page.
struct Platter {
    static let spinDown = 0.6
    private static let fullSpeed = 100.0 / 3

    private(set) var angle = 0.0
    private var since = Date.distantPast
    private var rpm = 0.0
    private var stopping = false

    var isIdle: Bool { rpm == 0 }

    /// Slow when the render starts, 33⅓ rpm as it completes.
    static func rpm(for progress: Double) -> Double { fullSpeed * (0.4 + 0.6 * min(max(progress, 0), 1)) }

    func angle(at date: Date) -> Double {
        let elapsed = max(0, date.timeIntervalSince(since))
        let degreesPerSecond = rpm * 6
        guard stopping else { return angle + degreesPerSecond * elapsed }
        // Constant deceleration to rest over `spinDown`.
        let time = min(elapsed, Self.spinDown)
        return angle + degreesPerSecond * (time - time * time / (2 * Self.spinDown))
    }

    mutating func set(rpm: Double, at date: Date) {
        angle = angle(at: date).truncatingRemainder(dividingBy: 360)
        since = date
        self.rpm = rpm
        stopping = false
    }

    /// Seconds until a stopping record comes to rest.
    func remainingSpin(at date: Date) -> Double {
        stopping ? max(0, Self.spinDown - date.timeIntervalSince(since)) : 0
    }

    mutating func stop(at date: Date) {
        guard !stopping, rpm > 0 else { return }
        set(rpm: rpm, at: date)
        stopping = true
    }

    mutating func rest() {
        angle = angle(at: .now).truncatingRemainder(dividingBy: 360)
        rpm = 0
        stopping = false
    }
}

/// The printed marks on a record's label, which show it turning.
struct VinylLabelMark: View {
    var body: some View {
        Canvas { context, size in
            let side = min(size.width, size.height)
            context.scaleBy(x: side / 180, y: side / 180)
            var arc = Path()
            arc.addArc(center: CGPoint(x: 90, y: 90), radius: 23, startAngle: .degrees(-150), endAngle: .degrees(-40), clockwise: false)
            context.stroke(arc, with: .color(.white.opacity(0.85)), style: StrokeStyle(lineWidth: 2.2, lineCap: .round))
            context.fill(Path(ellipseIn: CGRect(x: 86, y: 108, width: 8, height: 4)), with: .color(.black.opacity(0.5)))
        }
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
