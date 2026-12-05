import SwiftUI

struct MobileMixInspector: View {
    let mix: MobileMixStudio
    let track: MixTrack
    let inline: Bool
    let editTiming: () -> Void
    let reimagine: () -> Void
    /// Pairs the faders and actions so the phone's short sheet shows every control without scrolling.
    var paired = false
    @Environment(\.dynamicTypeSize) private var typeSize

    /// Short labels stay on one line, shrinking slightly if needed; at accessibility sizes they wrap instead.
    private var oneLine: Bool { !typeSize.isAccessibilitySize }

    var body: some View {
        if inline || paired {
            // One order everywhere: Mute, Solo, Trim, Split, Reimagine, Options. Beside the lanes or under
            // them that is a 3 × 2 grid; on a phone's short sheet, 2 × 3.
            let channel = MobileMixChannelControls(mix: mix, track: track, inline: inline, pairsFaders: paired)
            VStack(alignment: .leading, spacing: 12) {
                channel.faders
                    .mobileMixReveal(order: 1)
                MobileMixActionGrid(maxColumns: inline ? 3 : 2) {
                    channel.mute
                    channel.solo
                    trim
                    cut
                    reimagineAction
                    laneMenu
                }
                .mobileMixReveal(order: 2)
            }
        } else {
            VStack(alignment: .leading, spacing: 12) {
                MobileMixChannelControls(mix: mix, track: track, inline: false)
                trim
                cut
                reimagineAction
                laneMenu
            }
            .mobileMixReveal(order: 1)
        }
    }

    /// Every action fills its grid cell or the column, so the capsules line up.
    private var stretches: Bool { true }

    private var trim: some View {
        Button(action: editTiming) {
            MobileMixActionLabel("Trim & move", symbol: "slider.horizontal.3", stretches: stretches, singleLine: oneLine)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .accessibilityLabel("Trim and position")
        .mobileMixHover()
    }

    private var cut: some View {
        Button { mix.splitAtPlayhead() } label: {
            MobileMixActionLabel("Split here", symbol: "scissors", stretches: stretches, singleLine: oneLine)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .accessibilityLabel("Split at playhead")
        .disabled(!mix.canSplitAtPlayhead)
        .mobileMixHover()
    }

    private var reimagineAction: some View {
        Button(action: reimagine) {
            MobileMixActionLabel("Reimagine", symbol: "sparkles", stretches: stretches, singleLine: oneLine)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .accessibilityLabel("Reimagine in Compose")
        .mobileMixHover()
    }

    private var laneMenu: some View {
        Menu {
            MobileMixLaneMenu(mix: mix, track: track)
        } label: {
            MobileMixActionLabel("Track options", symbol: "ellipsis", stretches: stretches, singleLine: oneLine)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .mobileMixHover()
    }
}

struct MobileMixChannelControls: View {
    let mix: MobileMixStudio
    let track: MixTrack
    let inline: Bool
    var pairsFaders = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            faders
            flags
        }
    }

    @ViewBuilder var faders: some View {
        if inline || pairsFaders {
            HStack(alignment: .top, spacing: inline ? 32 : 20) {
                gain
                pan
            }
        } else {
            VStack(spacing: 12) {
                gain
                pan
            }
        }
    }

    private var gainText: String { track.gainDB.formatted(.number.precision(.fractionLength(1))) + " dB" }

    private var gain: some View {
        VStack(alignment: .leading, spacing: 0) {
            LabeledContent("Gain", value: gainText)
                .accessibilityHidden(true)
            StudioSlider("Gain", value: binding(\.gainDB), in: min(-60, track.gainDB)...max(24, track.gainDB), step: 0.5,
                         detent: 0, fill: .fromDetent,
                         valueText: track.gainDB.formatted(.number.precision(.fractionLength(1))) + " decibels",
                         identifier: "mix-gain-\(track.id.uuidString)", onEditingChanged: mix.adjusting)
        }
    }

    private var pan: some View {
        VStack(alignment: .leading, spacing: 0) {
            LabeledContent("Pan", value: panLabel)
                .accessibilityHidden(true)
            StudioSlider("Pan", value: binding(\.pan), in: -1...1, step: 0.05, detent: 0, fill: .fromDetent,
                         valueText: panLabel, identifier: "mix-pan-\(track.id.uuidString)",
                         onEditingChanged: mix.adjusting)
        }
    }

    private var panLabel: String {
        let percent = abs(track.pan).formatted(.percent.precision(.fractionLength(0)))
        if track.pan < -0.005 { return "\(percent) left" }
        if track.pan > 0.005 { return "\(percent) right" }
        return "Center"
    }

    var flags: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                mute
                solo
            }
            VStack(alignment: .leading, spacing: 8) {
                mute
                solo
            }
        }
    }

    var mute: some View { flag("Mute", kind: .mute, id: "mix-mute", key: \.isMuted) }
    var solo: some View { flag("Solo", kind: .solo, id: "mix-solo", key: \.isSolo) }

    private func flag(_ title: String, kind: MobileMixFlagStyle.Kind, id: String,
                      key: WritableKeyPath<MixTrack, Bool>) -> some View {
        let active = track[keyPath: key]
        return Button {
            mix.adjusting(false)
            mix.update(track.id) { $0[keyPath: key].toggle() }
        } label: {
            MobileMixActionLabel(title, symbol: kind.symbol(active: active), stretches: true)
        }
        .buttonStyle(MobileMixFlagStyle(kind: kind, active: active))
        .accessibilityAddTraits(active ? .isSelected : [])
        .accessibilityIdentifier("\(id)-\(track.id.uuidString)")
    }

    private func binding<Value>(_ key: WritableKeyPath<MixTrack, Value>) -> Binding<Value> {
        Binding {
            mix.session.tracks.first { $0.id == track.id }?[keyPath: key] ?? track[keyPath: key]
        } set: { value in
            mix.update(track.id) { $0[keyPath: key] = value }
        }
    }
}

extension View {
    /// Pointer lift for the Mix capsules on iPad.
    func mobileMixHover() -> some View {
        contentShape(.hoverEffect, Capsule()).hoverEffect(.highlight)
    }
}
