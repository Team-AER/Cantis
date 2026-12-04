import SwiftUI

struct MobileRenderActivity: Equatable {
    let title: String
    var fraction: Double?
    var percentage: String? { fraction?.formatted(.percent.precision(.fractionLength(0))) }

    init(_ progress: GenerationProgress?, cancelling: Bool) {
        if cancelling {
            title = "Cancelling"
            return
        }
        let counts: (Int, Int)
        switch progress {
        case let .step(current, total):
            title = "Composing"
            counts = (current, total)
        case let .renderingAudio(frames, total):
            title = "Finishing audio"
            counts = (frames, total)
        case let .preparing(message):
            title = message == "Preparing audio decoder" ? "Finishing audio" : "Preparing"
            return
        case .saving:
            title = "Saving take"
            return
        case .completed:
            title = "Take ready"
            return
        case nil:
            title = "Preparing"
            return
        }
        guard counts.1 > 0 else { return }
        fraction = Double(min(max(0, counts.0), counts.1)) / Double(counts.1)
    }
}

struct MobileStatusPill<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        content
            .padding(.horizontal, 12)
            .padding(.vertical, 3)
            .frame(maxWidth: 440, minHeight: 50)
            .background(.regularMaterial, in: Capsule())
            .overlay { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
            .padding(.horizontal, 12)
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity)
    }
}

struct MobileRenderStrip: View {
    let activity: MobileRenderActivity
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
                                .animation(reduceMotion ? nil : .linear(duration: 0.18), value: fraction)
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
            .accessibilityHint("Opens the current take in Compose.")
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
