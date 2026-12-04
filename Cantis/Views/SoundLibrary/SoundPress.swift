import SwiftUI

/// The training panel's record press. It keeps `StudioPressing`'s geometry, springs and print so
/// training reads like a render in Compose, and adds what a version needs: while a run is in
/// progress the jacket is blank and the record wears the new version's label ink; when the run
/// finishes the record spins down, slides home, and the new version's own jacket prints onto the
/// blank. That jacket and record are what then fly to the shelf.
struct SoundPress: View {
    enum Phase: Hashable {
        /// Shows the active version, printed.
        case idle
        /// A run is learning. The jacket is blank and the record turns, faster as `progress` rises.
        case running
        /// The run finished: spin down, slide home, print.
        case pressed
        /// The pressed sleeve has left for the shelf.
        case away
    }

    let soundName: String
    /// The version the press shows: the active one when idle, the one being pressed otherwise.
    let number: Int
    let phase: Phase
    var progress: Double = 0

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @State private var presented = false
    @State private var out = false
    /// The art on the jacket. It trails `number` so new art is swapped in only while the jacket is blank.
    @State private var shown: Int?
    /// How much of the jacket's art is printed, from its leading edge.
    @State private var printed = 1.0
    /// The art's ink. Fading it out leaves the blank jacket for the run.
    @State private var inked = 1.0
    @State private var present = 1.0
    @State private var platter = PressPlatter()

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.height * 0.83, proxy.size.width * 0.53)
            let open = presented || reduceMotion
            let art = shown ?? number
            ZStack {
                spinningRecord(art)
                    .frame(width: side, height: side)
                    .rotationEffect(.degrees(out ? 0 : open ? 4 : -38))
                    .offset(x: side * (out ? 0.46 : open ? 0.33 : -0.08))
                ZStack {
                    // The unprinted jacket the art prints onto.
                    RoundedRectangle(cornerRadius: side * 0.055)
                        .fill(StudioPalette.backdrop)
                        .overlay { RoundedRectangle(cornerRadius: side * 0.055).fill(StudioPalette.rule) }
                        .overlay { RoundedRectangle(cornerRadius: side * 0.055).strokeBorder(StudioPalette.rule, lineWidth: 0.75) }
                    SoundVersionJacket(soundName: soundName, number: art)
                        .id(art)
                        .transition(.opacity)
                        .opacity(inked * (reduceMotion ? printed : 1))
                        .mask(alignment: .leading) {
                            Rectangle().scaleEffect(x: reduceMotion ? 1 : printed, anchor: .leading)
                        }
                }
                .frame(width: side, height: side)
                .shadow(color: StudioPalette.backdrop.opacity(0.7), radius: 3, x: 3, y: 3)
                .rotationEffect(.degrees(out ? -4 : open ? -6 : -2))
                .offset(x: -side * (out ? 0.3 : 0.24))
            }
            .frame(width: side, height: side)
            .position(x: proxy.size.width * 0.5, y: proxy.size.height * 0.5)
            .opacity(present)
        }
        .accessibilityHidden(true)
        .allowsHitTesting(false)
        .onAppear {
            withAnimation(reduceMotion ? nil : .spring(duration: 0.8, bounce: 0.08)) { presented = true }
        }
        .onChange(of: progress) { _, value in
            guard phase == .running, out, !reduceMotion else { return }
            platter.set(rpm: PressPlatter.rpm(for: value), at: .now)
        }
        .onChange(of: number) { _, value in
            // Idle art follows the active version with the app's sleeve cross-fade.
            guard phase == .idle else { return }
            withAnimation(reduceMotion ? nil : .smooth(duration: 0.25)) { shown = value }
        }
        .task(id: phase) { await follow(phase) }
    }

    @ViewBuilder private func spinningRecord(_ art: Int) -> some View {
        if platter.isIdle {
            SoundVersionRecord(number: art, angle: platter.angle)
        } else {
            TimelineView(.animation(minimumInterval: 1 / 30, paused: scenePhase == .background)) { context in
                SoundVersionRecord(number: art, angle: platter.angle(at: context.date))
            }
        }
    }

    private func follow(_ phase: Phase) async {
        switch phase {
        case .idle:
            platter.rest()
            out = false
            printed = 1
            inked = 1
            if shown != number {
                withAnimation(reduceMotion ? nil : .smooth(duration: 0.25)) { shown = number }
            }
            if present < 1 {
                // A fresh copy of the active version comes back to the press.
                withAnimation(.easeOut(duration: 0.4)) { present = 1 }
            }
        case .running:
            present = 1
            // The record slides out as the printed jacket fades to blank.
            withAnimation(reduceMotion ? nil : .spring(duration: 0.6, bounce: 0.12)) { out = true }
            if !reduceMotion { platter.set(rpm: PressPlatter.rpm(for: progress), at: .now) }
            if inked > 0 && printed > 0 {
                withAnimation(.smooth(duration: 0.35)) { inked = 0 }
                try? await Task.sleep(for: .seconds(0.36))
                guard !Task.isCancelled else { return }
            }
            // Load the new version's art out of sight, ready to print.
            var instant = Transaction()
            instant.disablesAnimations = true
            withTransaction(instant) {
                shown = number
                printed = 0
                inked = 1
            }
        case .pressed:
            present = 1
            var instant = Transaction()
            instant.disablesAnimations = true
            withTransaction(instant) {
                if shown != number || printed == 1 && inked < 1 {
                    shown = number
                    printed = 0
                    inked = 1
                }
            }
            if out {
                if !reduceMotion {
                    platter.stop(at: .now)
                    let remaining = platter.remainingSpin(at: .now)
                    if remaining > 0 {
                        try? await Task.sleep(for: .seconds(remaining))
                        guard !Task.isCancelled else { return }
                    }
                }
                platter.rest()
                withAnimation(reduceMotion ? nil : .spring(duration: 0.5, bounce: 0.08)) { out = false }
            }
            guard printed < 1 else { return }
            // Commit the blank jacket before printing onto it.
            try? await Task.sleep(for: .milliseconds(24))
            withAnimation(.easeInOut(duration: reduceMotion ? 0.35 : 0.7)) { printed = 1 }
        case .away:
            // The sleeve in flight now stands exactly where the jacket and record were.
            var instant = Transaction()
            instant.disablesAnimations = true
            withTransaction(instant) {
                present = 0
                printed = 1
                inked = 1
            }
        }
    }
}

/// The record's rotation: a speed and the angle it had when that speed was set, so the press can
/// change speed with progress without jumping, and coast to rest when the run ends. It mirrors the
/// turntable in `StudioPressing`.
private struct PressPlatter {
    static let spinDown = 0.6
    private static let fullSpeed = 100.0 / 3

    private(set) var angle = 0.0
    private var since = Date.distantPast
    private var rpm = 0.0
    private var stopping = false

    var isIdle: Bool { rpm == 0 }

    /// Slow when a run starts, 33⅓ rpm as it completes.
    static func rpm(for progress: Double) -> Double { fullSpeed * (0.4 + 0.6 * min(max(progress, 0), 1)) }

    func angle(at date: Date) -> Double {
        let elapsed = max(0, date.timeIntervalSince(since))
        let degreesPerSecond = rpm * 6
        guard stopping else { return angle + degreesPerSecond * elapsed }
        let time = min(elapsed, Self.spinDown)
        return angle + degreesPerSecond * (time - time * time / (2 * Self.spinDown))
    }

    mutating func set(rpm: Double, at date: Date) {
        angle = angle(at: date).truncatingRemainder(dividingBy: 360)
        since = date
        self.rpm = rpm
        stopping = false
    }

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
