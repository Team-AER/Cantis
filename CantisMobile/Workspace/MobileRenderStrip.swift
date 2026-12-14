import SwiftUI

/// What a render is doing, for the render page and the strip other pages show.
///
/// `fraction` runs once, from Generate to the saved take, so one bar and one record can follow the whole render
/// without starting over at each phase. Each phase fills its share of the bar from its own reported counts.
struct MobileRenderActivity: Equatable {
    /// The bar's share for the denoising steps, which take most of a render.
    static let composingShare = 0.85
    /// The share for decoding the audio. Saving the take fills the rest.
    static let decodingShare = 0.12

    let title: String
    /// The render is in a phase that reports no progress of its own, such as saving the take, so the bar holds.
    var waiting = false
    /// Progress through the whole render, from 0 to 1, or nil when cancelling or when a phase reports no total.
    var fraction: Double?
    var percentage: String? { fraction?.formatted(.percent.precision(.fractionLength(0))) }

    init(_ progress: GenerationProgress?, cancelling: Bool, flashSteps: Int? = nil) {
        if cancelling {
            title = "Cancelling"
            return
        }
        // The Flash step count combines fast token sampling and much slower flow passes.
        // Allocate separate shares using the on-device render timings.
        let decoded = flashSteps == nil ? Self.composingShare : 0.55
        let decoding = flashSteps == nil ? Self.decodingShare : 0.42
        let counts: (Int, Int)
        let base: Double
        let share: Double
        switch progress {
        case let .step(current, total):
            title = "Composing"
            if let steps = flashSteps, steps > 0, total > steps {
                let tokens = total - steps
                let tokenShare = 0.15
                if current <= tokens {
                    counts = (current, tokens)
                    (base, share) = (0, tokenShare)
                } else {
                    counts = (current - tokens, steps)
                    (base, share) = (tokenShare, decoded - tokenShare)
                }
            } else {
                counts = (current, total)
                (base, share) = (0, decoded)
            }
        case let .renderingAudio(frames, total):
            title = "Finishing audio"
            counts = (frames, total)
            (base, share) = (decoded, decoding)
        case let .preparing(message):
            let decoding = message == "Preparing audio decoder"
            title = decoding ? "Finishing audio" : "Preparing"
            fraction = decoding ? decoded : 0
            return
        case .saving:
            title = "Saving take"
            waiting = true
            fraction = decoded + decoding
            return
        case .completed:
            title = "Take ready"
            fraction = 1
            return
        case nil:
            title = "Preparing"
            fraction = 0
            return
        }
        guard counts.1 > 0 else { return }
        fraction = base + share * Double(min(max(0, counts.0), counts.1)) / Double(counts.1)
    }
}

/// The pane a page's status pill belongs to, for a page laid out as more than one: Library's collection beside its
/// player, for one. The page reports the pane's global frame, or nil when it is one pane.
@MainActor @Observable
final class MobileStatusLane {
    var pane: CGRect?
    /// Where the page's status pill stands, in global coordinates, or nil when it shows none.
    var pill: CGRect?
}

extension EnvironmentValues {
    @Entry var mobileStatusLane: MobileStatusLane? = nil
}

struct MobileStatusPill<Content: View>: View {
    @ViewBuilder let content: Content
    @Environment(\.mobileFoldLine) private var foldLine
    @Environment(\.mobileHingeLine) private var hingeLine
    @Environment(\.mobileTabBarWidth) private var tabBarWidth
    @Environment(\.mobileStatusLane) private var lane
    /// The pill's row in global coordinates.
    @State private var row = CGRect.zero

    /// The stretch of the row the pill keeps to, as an offset from its leading edge and a width, or nil for the
    /// whole row. Over a page of two panes it keeps to the pane it belongs to, rather than lying across the other
    /// pane's controls. Where an unfolded hinge crosses what is left it keeps to one side, the leading one unless
    /// that is too narrow to hold it, beside the pressing that hands it its sleeve, so nothing it holds straddles
    /// the crease.
    private var span: (offset: CGFloat, width: CGFloat)? {
        guard row.width > 0 else { return nil }
        var lower = row.minX
        var upper = row.maxX
        if let pane = lane?.pane, pane.maxX > lower + 1, pane.minX < upper - 1 {
            lower = max(lower, pane.minX)
            upper = min(upper, pane.maxX)
        }
        if let crease = foldLine ?? hingeLine, crease > lower + 1, crease < upper - 1 {
            if crease - lower >= 200 { upper = crease } else { lower = crease }
        }
        guard lower > row.minX + 0.5 || upper < row.maxX - 0.5 else { return nil }
        return (lower - row.minX, upper - lower)
    }

    var body: some View {
        content
            .padding(.horizontal, 12)
            .padding(.vertical, 3)
            // Over a phone's tab bar the pill takes the bar's width, so the two read as one stack.
            .frame(maxWidth: tabBarWidth ?? 440, minHeight: 50)
            .background(.regularMaterial, in: Capsule())
            .overlay { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
            .padding(.horizontal, 12)
            .padding(.top, 4)
            // 8 pt above a phone's tab bar, counting the room the bar keeps above its platter.
            .padding(.bottom, tabBarWidth == nil ? 4 : 6)
            .frame(width: span?.width)
            .padding(.leading, span?.offset ?? 0)
            .frame(maxWidth: .infinity, alignment: span == nil ? .center : .leading)
            .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { row = $0 }
    }
}

struct MobileRenderStrip: View {
    let activity: MobileRenderActivity
    /// The page the render was started from, which the strip opens.
    var page = "Compose"
    let open: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        MobileStatusPill {
            Button(action: open) {
                HStack(spacing: 12) {
                    Image(systemName: "waveform")
                        .foregroundStyle(StudioPalette.ink)
                    VStack(alignment: .leading, spacing: 5) {
                        HStack {
                            Text(activity.title).font(.subheadline.weight(.semibold))
                            Spacer(minLength: 4)
                            if let percentage = activity.percentage {
                                Text(percentage).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                            }
                        }
                        if let fraction = activity.fraction {
                            ProgressView(value: fraction)
                                .tint(StudioPalette.ink)
                                .animation(reduceMotion ? nil : MobileStudioMotion.progress, value: fraction)
                        }
                    }
                    Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                }
                .padding(.horizontal, 6)
                .frame(minHeight: 44)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(activity.title)
            .accessibilityValue(activity.percentage ?? "")
            .accessibilityHint("Opens the current take in \(page).")
            .accessibilityIdentifier("active-render")
        }
    }
}

struct MobilePlaybackStrip: View {
    let title: String
    let elapsed: TimeInterval
    let playing: Bool
    let toggle: () -> Void

    var body: some View {
        MobileStatusPill {
            HStack(spacing: 10) {
                Button(action: toggle) {
                    Image(systemName: playing ? "pause.fill" : "play.fill")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(width: 44, height: 44)
                        .background(StudioPalette.cobalt, in: Circle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(playing ? "Pause" : "Play")
                Text(title).font(.subheadline.weight(.medium)).lineLimit(1)
                Spacer(minLength: 0)
                Text(MobilePreviewControls.timeLabel(elapsed)).font(.caption.monospacedDigit())
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("playback-strip")
    }
}
