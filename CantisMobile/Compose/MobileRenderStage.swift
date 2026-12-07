import SwiftUI

/// Compose while a take renders and for the moment it ends: the take's pressing with its progress, then the brief
/// and Cancel, laid out as the take's page in Library will be. A phone stacks them, sizing the pressing to the room
/// left so Cancel stays on screen; a wide page sets the pressing beside the words, with the gutter on a half-open
/// hinge.
struct MobileRenderStage: View {
    let run: RenderMeasurement
    /// What the render is doing, or nil once it has ended.
    let activity: MobileRenderActivity?
    /// How the render ended, or nil while it runs.
    let outcome: RenderMeasurement.Status?
    let cancelling: Bool
    /// The page's width and the height left below the masthead.
    let room: CGSize
    /// Whether the page sets the pressing beside the words.
    let wide: Bool
    /// The pressing's column on a wide page, placed so the gutter falls on a half-open hinge, or nil for the
    /// usual share.
    let foldedHeroWidth: CGFloat?
    let sleeveHidden: Bool
    /// The take's cover once Apple Intelligence's has gone on, which the jacket cross-develops into.
    var cover: URL? = nil
    let cancel: () -> Void
    let settled: () -> Void
    let onSleeveFrame: (CGRect) -> Void

    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.studioScrollEdgeInset) private var edgeInset
    /// The furthest the render has got, so the print and the bar never fall back while cancelling.
    @State private var reached = 0.0
    @State private var wordsHeight: CGFloat = 300
    /// The bar has held in a phase with no progress of its own for long enough to look stuck.
    @State private var lingering = false
    /// The record has gone home and the jacket has drawn to the middle; the words settle with it.
    @State private var resting = false
    @State private var cancelHeight: CGFloat = 0

    private var compact: Bool { sizeClass != .regular }
    private static let gutter: CGFloat = 30

    private var stage: MobileRenderHero.Stage {
        switch outcome {
        case .complete?: .pressed
        case nil: cancelling ? .stopped : .pressing
        default: .stopped
        }
    }

    private var shown: Double { stage == .pressed ? 1 : reached }

    /// Below the masthead, the page's scroll edge bar and bottom margin are spoken for.
    private var height: CGFloat { max(0, room.height - edgeInset) }

    var body: some View {
        Group {
            if wide {
                HStack(alignment: .center, spacing: Self.gutter) {
                    let heroWidth = foldedHeroWidth ?? ((room.width - Self.gutter) * 0.56).rounded()
                    let heroHeight = min(max(height, 260), 470)
                    let side = min(heroWidth / MobileRenderHero.aspect, heroHeight - 12)
                    hero.frame(width: heroWidth, height: heroHeight)
                    // The record tucked away frees the jacket's right; the words close up to the gutter beside it.
                    // A folded page keeps its words in their own half.
                    words.frame(maxWidth: 460, alignment: .leading)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .offset(x: resting && foldedHeroWidth == nil ? -side * 0.41 : 0)
                }
            } else {
                VStack(alignment: .leading, spacing: compact ? 14 : 20) {
                    let heroHeight = phoneHeroHeight
                    hero.frame(height: heroHeight)
                    words.onGeometryChange(for: CGFloat.self, of: { $0.size.height }) { wordsHeight = $0 }
                }
                // Cancel stands aside once the take is ready, keeping its place; the settled jacket and words drop
                // by half that place, so the still sits in the middle of the page rather than over an empty foot.
                .offset(y: resting ? (cancelHeight + (compact ? 20 : 26)) / 2 : 0)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .onChange(of: activity?.fraction, initial: true) { _, fraction in
            if let fraction { reached = max(reached, min(fraction, 0.999)) }
        }
        .task(id: activity?.waiting == true && outcome == nil) {
            lingering = false
            guard activity?.waiting == true, outcome == nil else { return }
            try? await Task.sleep(for: .seconds(1))
            if !Task.isCancelled { withAnimation(StudioMotion.print) { lingering = true } }
        }
    }

    /// The pressing takes the room the words leave, up to the size of the take's page in Library, and never less than
    /// reads as a record. At accessibility sizes the words can then run below the fold, and the page scrolls to them.
    private var phoneHeroHeight: CGFloat {
        let spacing: CGFloat = compact ? 14 : 20
        let room = height - wordsHeight - spacing
        let largest: CGFloat = compact ? 250 : 400
        return min(max(room, typeSize.isAccessibilitySize ? 120 : 136), largest)
    }

    private var hero: some View {
        MobileRenderHero(name: run.libraryTitle, tags: run.libraryTags, cover: cover, progress: shown, stage: stage,
                         sleeveHidden: sleeveHidden, settled: settled, onSleeveFrame: onSleeveFrame,
                         wide: wide && foldedHeroWidth == nil, resting: { resting = true })
    }

    private var words: some View {
        VStack(alignment: .leading, spacing: compact ? 20 : 26) {
            progress
            VStack(alignment: .leading, spacing: 8) {
                Text(run.libraryTitle)
                    .font(.system(compact ? .title : .largeTitle, design: .serif).italic())
                    .lineLimit(typeSize.isAccessibilitySize ? 6 : 4)
                    .fixedSize(horizontal: false, vertical: true)
                Label("\(Int(run.takeSeconds.rounded())) seconds", systemImage: "clock")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            Button("Cancel render", role: .cancel, action: cancel)
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .disabled(cancelling || outcome != nil)
                // Once the render has ended the button stands aside but keeps its place, so nothing shifts.
                .opacity(outcome == nil ? 1 : 0)
                .accessibilityHidden(outcome != nil)
                .onGeometryChange(for: CGFloat.self, of: { $0.size.height }) { cancelHeight = $0 }
        }
    }

    /// The phase and the bar, which read as the pressing's caption.
    private var progress: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text(phase)
                    .font(.headline)
                    .contentTransition(.opacity)
                    .accessibilityAddTraits(.isHeader)
                Spacer(minLength: 0)
                if let percentage {
                    Text(percentage)
                        .font(.headline.monospacedDigit())
                        .contentTransition(reduceMotion ? .opacity : .numericText(value: shown))
                        .accessibilityHidden(true)
                }
            }
            ProgressView(value: shown)
                .tint(stage == .stopped ? .secondary : StudioPalette.cobalt)
                .opacity(stage == .stopped ? 0.5 : 1)
                // A phase that reports nothing, such as saving, holds the bar; its leading edge breathes so the
                // page never looks frozen while the record keeps turning.
                .overlay {
                    if lingering && outcome == nil && !reduceMotion {
                        MobileBarBreath(fraction: shown).transition(.opacity)
                    }
                }
                .accessibilityLabel("Render progress")
        }
        .animation(reduceMotion ? nil : MobileStudioMotion.progress, value: shown)
        .animation(MobileStudioMotion.fade, value: phase)
    }

    private var phase: String {
        switch outcome {
        case nil: activity?.title ?? "Preparing"
        case .complete?: "Take ready"
        case .failed?: "Couldn’t finish"
        case let status?: status.libraryTitle
        }
    }

    private var percentage: String? {
        guard stage != .stopped else { return nil }
        return shown.formatted(.percent.precision(.fractionLength(0)))
    }
}

/// A soft light that swells and fades at the filled end of a progress bar, for a phase with no progress to show.
private struct MobileBarBreath: View {
    let fraction: Double

    var body: some View {
        GeometryReader { geometry in
            TimelineView(.animation) { context in
                let time = context.date.timeIntervalSinceReferenceDate
                // One breath every 1.6 s.
                let breath = (1 - cos(time * 2 * .pi / 1.6)) / 2
                let edge = geometry.size.width * fraction
                let reach = 18 + 22 * breath
                Capsule()
                    .fill(LinearGradient(stops: [.init(color: StudioPalette.ink.opacity(0), location: 0),
                                                 .init(color: StudioPalette.ink.opacity(0.35 + 0.65 * breath), location: 0.82),
                                                 .init(color: StudioPalette.paper.opacity(0.9 * breath), location: 1)],
                                         startPoint: .leading, endPoint: .trailing))
                    .frame(width: reach, height: max(geometry.size.height, 4) + 2 * breath)
                    .blur(radius: 1.5)
                    .position(x: edge - reach / 2 + 1, y: geometry.size.height / 2)
                    .blendMode(.plusLighter)
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}
