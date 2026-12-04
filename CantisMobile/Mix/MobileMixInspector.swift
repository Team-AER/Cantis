import SwiftUI

struct MobileMixInspector: View {
    let mix: MobileMixStudio
    let track: MixTrack
    let inline: Bool
    let editTiming: () -> Void
    let reimagine: () -> Void

    var body: some View {
        let channel = MobileMixChannelControls(mix: mix, track: track, inline: inline)
        VStack(alignment: .leading, spacing: 12) {
            if inline {
                channel.faders
                MobileMixActionRows {
                    trim
                    cut
                    reimagineAction
                    laneMenu
                }
                channel.flags
            } else {
                channel
                trim
                cut
                reimagineAction
                laneMenu
            }
        }
    }

    private var trim: some View {
        Button(action: editTiming) {
            MobileMixActionLabel("Trim and position", symbol: "slider.horizontal.3", stretches: !inline)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
    }

    private var cut: some View {
        Button { mix.splitAtPlayhead() } label: {
            MobileMixActionLabel("Split at playhead", symbol: "scissors", stretches: !inline)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .disabled(!mix.canSplitAtPlayhead)
    }

    private var reimagineAction: some View {
        Button(action: reimagine) {
            MobileMixActionLabel("Reimagine", symbol: "sparkles", stretches: !inline)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .accessibilityLabel("Reimagine in Compose")
    }

    private var laneMenu: some View {
        Menu {
            if track.channelCount == 2 {
                Button("Split stereo channels", systemImage: "waveform.path") { mix.splitStereo() }
            }
            Button("Split tonal and transient audio", systemImage: "waveform.path.ecg") { mix.splitTonalAndTransients() }
            Button("Remove track", systemImage: "minus.circle", role: .destructive) { mix.remove(track) }
        } label: {
            MobileMixActionLabel("Track options", symbol: "ellipsis", stretches: !inline)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
    }
}

struct MobileMixChannelControls: View {
    let mix: MobileMixStudio
    let track: MixTrack
    let inline: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            faders
            flags
        }
    }

    @ViewBuilder var faders: some View {
        if inline {
            HStack(spacing: 32) {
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

    private var gain: some View {
        VStack(alignment: .leading, spacing: 0) {
            LabeledContent("Gain", value: track.gainDB.formatted(.number.precision(.fractionLength(1))) + " dB")
                .accessibilityHidden(true)
            Slider(value: binding(\.gainDB), in: min(-60, track.gainDB)...max(24, track.gainDB), step: 0.5,
                   onEditingChanged: mix.adjusting) {
                Text("Gain")
            }
            .frame(minHeight: 44)
            .accessibilityValue(track.gainDB.formatted(.number.precision(.fractionLength(1))) + " decibels")
            .accessibilityIdentifier("mix-gain-\(track.id.uuidString)")
        }
        .tint(StudioPalette.cobalt)
    }

    private var pan: some View {
        VStack(alignment: .leading, spacing: 0) {
            LabeledContent("Pan", value: panLabel)
                .accessibilityHidden(true)
            Slider(value: binding(\.pan), in: -1...1, step: 0.05, onEditingChanged: mix.adjusting) {
                Text("Pan")
            }
            .frame(minHeight: 44)
            .accessibilityValue(panLabel)
            .accessibilityIdentifier("mix-pan-\(track.id.uuidString)")
        }
        .tint(StudioPalette.cobalt)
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
        .buttonStyle(MobileStudioButtonStyle(.secondary))
    }

    private var mute: some View { flag("Mute", symbol: "speaker.slash", id: "mix-mute", key: \.isMuted) }
    private var solo: some View { flag("Solo", symbol: "headphones", id: "mix-solo", key: \.isSolo) }

    private func flag(_ title: String, symbol: String, id: String, key: WritableKeyPath<MixTrack, Bool>) -> some View {
        let active = track[keyPath: key]
        return Button {
            mix.adjusting(false)
            mix.update(track.id) { $0[keyPath: key].toggle() }
        } label: {
            MobileMixActionLabel(title, symbol: active ? "checkmark" : symbol, stretches: !inline)
        }
        .buttonStyle(MobileStudioButtonStyle(active ? .primary : .secondary))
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
