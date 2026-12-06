import SwiftUI

/// A draft's jacket opens when the musician opens the deeper controls.
/// The entrance settles once. The illustration has no idle display loop: the record only turns while a take renders
/// or plays.
///
/// On the Mac's Compose masthead the pressing also follows a render. It grows into the full masthead band, its
/// resting art lifts to blank stock and the take's sleeve prints from left to right as the render advances, never
/// running ahead of the work, while the record stands out of the jacket and turns, gathering speed towards 33⅓ rpm.
/// When the take is saved the record spins down, slides home and nudges the jacket, the print completes, and after a
/// settled beat the pressing returns to its resting size as the take opens in the player. A render that stops lifts
/// the ink as the record comes to rest, then quietly brings the resting art back. Reduce Motion keeps the record
/// still and the pressing at its resting size: the art cross-fades to blank stock and the print develops in place.
struct StudioPressing: View {
    /// A render the pressing follows.
    enum Render: Equatable {
        /// Rendering, with progress through the whole render from 0 to 1.
        case pressing(Double)
        /// The take is saved.
        case pressed
        /// The render failed.
        case stopped
    }

    /// How long a pressed take takes to settle once it is saved: the spin-down, the record's slide home and a
    /// beat. Compose opens the take in the player then, as the pressing returns to its resting size.
    static let handoff = Duration.milliseconds(1400)

    var mode: GenerationMode = .text2music
    var tags: [String] = []
    /// A take's title. With one, the sleeve is that take's print, as Library draws it.
    var title: String?
    /// The take's generated cover, shown on the jacket in place of its print. A cover set while the pressing is on
    /// screen develops onto the jacket.
    var cover: URL? = nil
    var expanded = false
    /// The render the pressing follows, or nil when nothing renders. A render that goes from pressing to nil was
    /// cancelled.
    var render: Render? = nil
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
    /// The printed share of the jacket, from left to right.
    @State private var printed = 1.0
    /// The print's ink, which lifts to blank stock when a render begins or stops.
    @State private var ink = 1.0
    /// Shows the unprinted stock behind the art.
    @State private var blank = false
    /// The pressing fills the masthead band while a take renders.
    @State private var grown = false
    /// The record landing home pushes the jacket a little.
    @State private var nudged = false
    /// The print follows render progress.
    @State private var followsProgress = false
    @State private var run = Run.idle
    @Environment(\.scenePhase) private var scenePhase
    #if os(iOS)
    @Environment(MobileSleeveSession.self) private var session: MobileSleeveSession?
    #endif

    private enum Run { case idle, pressing, finishing }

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

    private enum Phase { case resting, turning, pressing, pressed, stopped }

    private var phase: Phase {
        switch render {
        case .pressing?: .pressing
        case .pressed?: .pressed
        case .stopped?: .stopped
        case nil: playing ? .turning : .resting
        }
    }

    private var renderProgress: Double? {
        if case .pressing(let progress) = render { progress } else { nil }
    }

    private var sleeve: Sleeve { Sleeve(mode: mode, tags: tags, title: title) }

    var body: some View {
        GeometryReader { proxy in
            // Rendering, the pressing fills the band; the record's reach to the right still fits the width.
            let side = min(proxy.size.height * (grown ? 0.96 : 0.83), proxy.size.width * 0.53)
            let open = presented || reduceMotion
            let art = shown ?? sleeve
            let corner = art.name == nil ? 1.5 : side * 0.055
            ZStack {
                PressedVinyl()
                    .overlay { spinningLabel }
                    .rotationEffect(.degrees(out ? 0 : open ? (expanded ? 28 : 4) : -38))
                    .offset(x: side * (out ? 0.46 : open ? (expanded ? 0.47 : 0.33) : -0.08))
                ZStack {
                    if blank {
                        // Unprinted stock, with the record's ring pressed faintly through it.
                        RoundedRectangle(cornerRadius: corner)
                            .fill(StudioPalette.panel)
                            .overlay { Circle().strokeBorder(StudioPalette.rule, lineWidth: 0.75).padding(side * 0.06) }
                            .overlay { RoundedRectangle(cornerRadius: corner).strokeBorder(StudioPalette.rule, lineWidth: 0.75) }
                    }
                    Group {
                        if let name = art.name {
                            RecordSleeve(name: name, tags: art.tags, cover: art.title == nil ? nil : cover)
                        } else {
                            SoundPrint(mode: art.mode)
                        }
                    }
                    .id(art.id)
                    .transition(.opacity)
                    // Nothing of the print shows before the render has advanced, not even an anti-aliased edge.
                    // Reduce Motion develops the print in place instead of running it across.
                    .opacity(printed < 0.002 ? 0 : (reduceMotion ? printed : 1) * ink)
                    // One mask throughout, so the print completing never cross-fades two masks and dims the art.
                    // At 1 the edge covers the whole jacket.
                    .mask {
                        if reduceMotion {
                            Rectangle()
                        } else {
                            PressingPrintEdge(printed: printed, style: .mask)
                        }
                    }
                    if followsProgress && !reduceMotion {
                        // Light only adds, so the wet-ink sheen brightens dark ink and leaves white paper as it is.
                        PressingPrintEdge(printed: printed, style: .sheen)
                            .clipShape(.rect(cornerRadius: corner))
                            .blendMode(.plusLighter)
                    }
                }
                .offset(x: nudged ? -side * 0.014 : 0)
                .rotation3DEffect(.degrees(flip), axis: (x: 0, y: 1, z: 0), perspective: 0.4)
                .sleeveShadow()
                .rotationEffect(.degrees(out ? -4 : open ? (expanded ? -10 : -6) : -2))
                .offset(x: -side * (out ? 0.3 : expanded ? 0.27 : 0.24))
            }
            .frame(width: side, height: side)
            .position(x: proxy.size.width * 0.5, y: proxy.size.height * 0.5)
            .animation(reduceMotion ? nil : StudioMotion.travel, value: expanded)
        }
        .accessibilityHidden(true)
        .allowsHitTesting(false)
        .onAppear { shown = shown ?? sleeve }
        .onChange(of: Cover(sleeve: sleeve, turnover: turnover)) { old, cover in show(cover, after: old) }
        .onChange(of: renderProgress) { _, value in
            guard let value, followsProgress else { return }
            // Only a saved take prints the whole jacket.
            withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.print) { printed = min(max(printed, value), 0.995) }
            if out, !reduceMotion { platter.set(rpm: Platter.rpm(for: value), at: .now) }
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
            withAnimation(StudioMotion.entrance) { presented = true }
        }
        #else
        .onAppear {
            withAnimation(reduceMotion ? nil : StudioMotion.entrance) { presented = true }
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
            withAnimation(reduceMotion ? nil : cover.sleeve.mode != old.sleeve.mode ? StudioMotion.layout : StudioMotion.quick) {
                shown = cover.sleeve
            }
            return
        }
        // A turnover turns the sleeve edge-on, swaps the art out of sight and brings the new face round.
        flips &+= 1
        let turn = flips
        withAnimation(StudioMotion.turnoverOut) {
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
                withAnimation(StudioMotion.turnoverIn) { flip = 0 }
            }
        }
    }

    private func follow(_ phase: Phase) async {
        switch phase {
        case .pressing:
            await beginPressing()
        case .pressed:
            await finishPressing()
        case .stopped:
            await stopPressing()
        case .turning:
            withAnimation(reduceMotion ? nil : StudioMotion.recordOut) { out = true }
            if !reduceMotion { platter.set(rpm: Platter.rpm(for: 1), at: .now) }
        case .resting:
            switch run {
            case .pressing:
                // The render was cancelled.
                await stopPressing()
                return
            case .finishing:
                settleAtOnce()
                return
            case .idle:
                break
            }
            guard out else { return }
            if !reduceMotion {
                platter.stop(at: .now)
                // A second phase change during the spin-down waits only for what is left of it.
                guard await spinDown() else { return }
            }
            platter.rest()
            withAnimation(reduceMotion ? nil : StudioMotion.recordHome) { out = false }
        }
    }

    /// Waits for a stopping record to come to rest. False if the phase moved on meanwhile.
    private func spinDown() async -> Bool {
        let remaining = platter.remainingSpin(at: .now)
        if remaining > 0 {
            try? await Task.sleep(for: .seconds(remaining))
        }
        return !Task.isCancelled
    }

    private func pause(_ milliseconds: Int) async -> Bool {
        try? await Task.sleep(for: .milliseconds(milliseconds))
        return !Task.isCancelled
    }

    private func instantly(_ change: () -> Void) {
        var instant = Transaction()
        instant.disablesAnimations = true
        withTransaction(instant, change)
    }

    private func beginPressing() async {
        run = .pressing
        nudged = false
        blank = true
        followsProgress = false
        if reduceMotion {
            // No travel and no spin: the resting art cross-fades to blank stock, then the take develops in place.
            withAnimation(StudioMotion.reduced) { ink = 0 }
            guard await pause(320) else { return }
            instantly {
                printed = min(renderProgress ?? 0, 0.995)
                ink = 1
            }
            followsProgress = true
            return
        }
        // The pressing grows into the band as the resting art lifts off the jacket; then the record slides out.
        withAnimation(StudioMotion.travel) { grown = true }
        withAnimation(StudioMotion.layout) { ink = 0 }
        guard await pause(180) else { return }
        withAnimation(StudioMotion.recordOut) { out = true }
        platter.set(rpm: Platter.rpm(for: renderProgress ?? 0), at: .now)
        guard await pause(140) else { return }
        // The stock is blank: load the take's print, unprinted, and let it follow the render.
        instantly {
            printed = 0
            ink = 1
        }
        followsProgress = true
        withAnimation(StudioMotion.print) { printed = min(renderProgress ?? 0, 0.995) }
    }

    private func finishPressing() async {
        guard run == .pressing else { return }
        run = .finishing
        followsProgress = false
        // The print completes as the record slows.
        withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.print) {
            printed = 1
            ink = 1
        }
        if !reduceMotion {
            platter.stop(at: .now)
            guard await spinDown() else { return }
            platter.rest()
            withAnimation(StudioMotion.recordHome) { out = false }
            // The record reaches the jacket about two thirds of the way through its slide.
            guard await pause(260) else { return }
            withAnimation(StudioMotion.nudge) { nudged = true } completion: {
                withAnimation(StudioMotion.nudgeBack) { nudged = false }
            }
            // A settled beat, then back to the resting size as the take opens in the player.
            guard await pause(540) else { return }
            withAnimation(StudioMotion.travel) { grown = false }
        } else {
            guard await pause(320) else { return }
        }
        blank = false
        run = .idle
    }

    private func stopPressing() async {
        guard run != .idle else { return }
        run = .pressing
        followsProgress = false
        // The ink lifts as the record comes to rest.
        withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.print) { ink = 0 }
        if !reduceMotion {
            platter.stop(at: .now)
            guard await spinDown() else { return }
            platter.rest()
            withAnimation(StudioMotion.recordHome) { out = false }
            guard await pause(300) else { return }
            withAnimation(StudioMotion.travel) { grown = false }
        } else {
            guard await pause(320) else { return }
        }
        // The resting art comes quietly back onto the jacket.
        instantly { printed = 1 }
        withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout) {
            ink = 1
        } completion: {
            if run == .idle && ink == 1 { blank = false }
        }
        run = .idle
    }

    /// Ends an interrupted finish at once, in its final pose.
    private func settleAtOnce() {
        followsProgress = false
        platter.rest()
        withAnimation(reduceMotion ? nil : StudioMotion.travel) {
            printed = 1
            ink = 1
            out = false
            nudged = false
            grown = false
        }
        blank = false
        run = .idle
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

/// The edge of a print that runs from left to right: a mask that reveals the ink, or the faint sheen of wet ink that
/// rides the edge. The edge is soft mid-print and sharpens as it reaches either side, so a blank jacket shows no ink
/// and the print sits where the render is, completing only at 1.
private struct PressingPrintEdge: View, Animatable {
    enum Style { case mask, sheen }

    var printed: Double
    let style: Style

    nonisolated var animatableData: Double {
        get { printed }
        set { printed = newValue }
    }

    var body: some View {
        Canvas { context, size in
            let progress = min(max(printed, 0), 1)
            let edge = size.width * progress
            let feather = size.width * 0.16 * min(1, min(progress, 1 - progress) / 0.1)
            switch style {
            case .mask:
                guard progress > 0 else { return }
                let solid = max(0, edge - feather / 2) / size.width
                let clear = min(size.width, edge + feather / 2) / size.width
                context.fill(Path(CGRect(origin: .zero, size: size)),
                             with: .linearGradient(Gradient(stops: [.init(color: .black, location: 0),
                                                                    .init(color: .black, location: solid),
                                                                    .init(color: .clear, location: max(solid, clear))]),
                                                   startPoint: .zero, endPoint: CGPoint(x: size.width, y: 0)))
            case .sheen:
                guard feather > 0.5 else { return }
                let band = CGRect(x: edge - feather * 0.4, y: 0, width: feather * 0.6, height: size.height)
                let ink = StudioPalette.paper
                context.fill(Path(band), with: .linearGradient(Gradient(colors: [ink.opacity(0), ink.opacity(0.14), ink.opacity(0)]),
                                                               startPoint: CGPoint(x: band.minX, y: 0),
                                                               endPoint: CGPoint(x: band.maxX, y: 0)))
            }
        }
    }
}
