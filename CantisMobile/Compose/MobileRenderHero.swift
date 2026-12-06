import SwiftUI

/// The take being pressed: the jacket and record its page in Library shows, at the same scale, while the take renders.
///
/// The jacket starts as blank paper and prints from left to right as the render advances, so the print never runs
/// ahead of the work; Reduce Motion develops it in place instead. The record stands out of the jacket and turns,
/// gathering speed towards 33⅓ rpm with progress. When the take is ready the record spins down, slides home and
/// nudges the jacket as it lands, and the print completes; the jacket draws to the middle of the page as the record
/// goes home, so the finished take rests as a composed still rather than a sleeve pushed to one side. A render that stops leaves the jacket blank: its ink lifts
/// as the record comes to rest. Reduce Motion keeps the record still and out of the jacket throughout.
struct MobileRenderHero: View {
    enum Stage: Equatable {
        /// Rendering: the record turns and the jacket prints with progress.
        case pressing
        /// The take is ready: the record goes home and the print completes.
        case pressed
        /// Cancelled, interrupted or failed: the record comes to rest and the jacket stays unprinted.
        case stopped
    }

    let name: String
    let tags: [String]
    /// The take's generated cover, printed on the jacket in place of its procedural print.
    var cover: URL? = nil
    /// How much of the jacket has printed, from 0 to 1. Only a pressed take reaches 1.
    let progress: Double
    let stage: Stage
    /// The sleeve is in flight to the take-ready pill, drawn by the workspace instead.
    var sleeveHidden = false
    /// Called once, when the record has come to rest after the render ends.
    var settled: () -> Void = {}
    /// The sleeve's frame in global coordinates, where the flight to the take-ready pill starts.
    var onSleeveFrame: (CGRect) -> Void = { _ in }
    /// A wide page rests the jacket a little left of centre, towards the words beside it.
    var wide = false
    /// Called inside the record's slide home, so the page can move the words with the jacket.
    var resting: () -> Void = {}

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @State private var platter = Platter()
    /// Whether the record stands out of the jacket.
    @State private var out = false
    /// The printed share of the jacket, which follows `progress`.
    @State private var printed = 0.0
    /// The print's ink. It lifts when a render stops.
    @State private var ink = 1.0
    /// The record landing home pushes the jacket a little.
    @State private var nudged = false
    /// With the record home the jacket stands at the middle of the composition.
    @State private var centred = false

    /// Matches `ListeningJacket`, so the take's page in Library continues this composition.
    static let aspect: CGFloat = 1.70
    private static let slideOut = StudioMotion.recordOut
    private static let slideHome = StudioMotion.recordHome
    private static let printAdvance = StudioMotion.print

    var body: some View {
        GeometryReader { geometry in
            let side = max(0, min(geometry.size.width / Self.aspect, geometry.size.height - 12))
            let center = CGPoint(x: geometry.size.width / 2, y: geometry.size.height / 2)
            let sleeveX = centred ? center.x - (wide ? side * 0.12 : 0) : center.x - side * 0.29
            ZStack(alignment: .topLeading) {
                record(side: side)
                    .position(x: out || reduceMotion ? center.x + side * 0.31 : sleeveX + side * 0.02, y: center.y)
                jacket(side: side)
                    .offset(x: nudged ? -side * 0.014 : 0)
                    .position(x: sleeveX, y: center.y)
            }
        }
        .accessibilityHidden(true)
        .allowsHitTesting(false)
        .onAppear { printed = progress }
        .onChange(of: progress) { _, value in
            guard stage == .pressing else { return }
            withAnimation(reduceMotion ? MobileStudioMotion.fade : Self.printAdvance) { printed = value }
            if out, !reduceMotion { platter.set(rpm: Platter.rpm(for: value), at: .now) }
        }
        .task(id: stage) { await follow(stage) }
    }

    private func record(side: CGFloat) -> some View {
        PressedVinyl()
            .overlay { label }
            .frame(width: side * 0.96, height: side * 0.96)
    }

    /// The label turns with the record; the groove sheen stays put, as light does on a real platter.
    @ViewBuilder private var label: some View {
        if platter.isIdle {
            VinylLabelMark().rotationEffect(.degrees(platter.angle))
        } else {
            TimelineView(.animation(minimumInterval: 1 / 60, paused: scenePhase != .active)) { context in
                VinylLabelMark().rotationEffect(.degrees(platter.angle(at: context.date)))
            }
        }
    }

    private func jacket(side: CGFloat) -> some View {
        let corner = side * 0.055
        let shape = RoundedRectangle(cornerRadius: corner)
        return ZStack {
            // Unprinted stock, with the record's ring pressed faintly through it.
            shape.fill(StudioPalette.panel)
                .overlay {
                    Circle().strokeBorder(StudioPalette.rule, lineWidth: 0.75).padding(side * 0.06)
                }
                .overlay { shape.strokeBorder(StudioPalette.rule, lineWidth: 0.75) }
            RecordSleeve(name: name, tags: tags, cover: cover)
                // Nothing of the print shows before the render has advanced, not even an anti-aliased edge.
                .opacity(printed < 0.002 ? 0 : reduceMotion ? printed * ink : ink)
                .mask {
                    if reduceMotion { Rectangle() } else { MobilePrintEdge(printed: printed, style: .mask) }
                }
            if !reduceMotion && stage == .pressing {
                // Light only adds, so the sheen brightens dark ink and leaves white paper as it is.
                MobilePrintEdge(printed: printed, style: .sheen).clipShape(shape).blendMode(.plusLighter)
            }
        }
        .frame(width: side, height: side)
        .shadow(color: .black.opacity(0.48), radius: 2, x: 3, y: 1)
        .opacity(sleeveHidden ? 0 : 1)
        .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }, action: onSleeveFrame)
    }

    private func follow(_ stage: Stage) async {
        switch stage {
        case .pressing:
            ink = 1
            centred = false
            guard !reduceMotion else {
                out = true
                return
            }
            // The jacket arrives first; then the record slides out and starts to turn.
            try? await Task.sleep(for: .milliseconds(180))
            guard !Task.isCancelled else { return }
            withAnimation(Self.slideOut) { out = true }
            platter.set(rpm: Platter.rpm(for: progress), at: .now)
        case .pressed, .stopped:
            if stage == .pressed {
                withAnimation(reduceMotion ? MobileStudioMotion.fade : Self.printAdvance) { printed = 1 }
            } else {
                withAnimation(StudioMotion.print) { ink = 0 }
            }
            guard !reduceMotion else {
                try? await Task.sleep(for: .milliseconds(400))
                if !Task.isCancelled { settled() }
                return
            }
            platter.stop(at: .now)
            let remaining = platter.remainingSpin(at: .now)
            if remaining > 0 {
                try? await Task.sleep(for: .seconds(remaining))
                guard !Task.isCancelled else { return }
            }
            platter.rest()
            withAnimation(Self.slideHome) {
                out = false
                centred = true
                resting()
            }
            // The record reaches the jacket about two thirds of the way through its slide.
            try? await Task.sleep(for: .milliseconds(260))
            guard !Task.isCancelled else { return }
            if stage == .pressed {
                withAnimation(StudioMotion.nudge) { nudged = true } completion: {
                    withAnimation(StudioMotion.nudgeBack) { nudged = false }
                }
            }
            settled()
        }
    }
}

/// The edge of a print that runs from left to right: a mask that reveals the ink, or the faint sheen of wet ink that
/// rides the edge. The edge is soft mid-print and sharpens as it reaches either side, so a blank jacket shows no ink
/// and the print sits where the render is, completing only at 1.
private struct MobilePrintEdge: View, Animatable {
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
