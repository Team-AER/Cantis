import SwiftUI

struct MobileMixMixer: View {
    let mix: MobileMixStudio
    let select: (MixTrack) -> Void
    /// Across an unfolded hinge, the leading half's width and the gutter on the crease: strips then stand two to a
    /// row, one in each half, so no fader or pan control runs over the fold.
    var hingeSplit: (leading: CGFloat, gutter: CGFloat)? = nil

    private var columns: [GridItem] {
        if let hingeSplit {
            return [GridItem(.fixed(hingeSplit.leading), spacing: hingeSplit.gutter, alignment: .top),
                    GridItem(.flexible(), alignment: .top)]
        }
        let channel = GridItem(.flexible(), spacing: 14, alignment: .top)
        if mix.session.tracks.count <= 2 {
            return Array(repeating: channel, count: max(1, mix.session.tracks.count))
        }
        return [GridItem(.adaptive(minimum: 215), spacing: 14, alignment: .top)]
    }

    var body: some View {
        LazyVGrid(columns: columns, alignment: .leading, spacing: 12) {
            ForEach(Array(mix.session.tracks.enumerated()), id: \.element.id) { index, track in
                strip(track, color: index.isMultiple(of: 2) ? StudioPalette.ink : StudioPalette.pink)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Mixer controls")
        .accessibilityIdentifier("mix-mixer")
    }

    private func strip(_ track: MixTrack, color: Color) -> some View {
        let selected = mix.selectedID == track.id
        return VStack(alignment: .leading, spacing: 16) {
            Button { select(track) } label: {
                HStack(spacing: 8) {
                    Capsule().fill(color).frame(width: 3, height: 27)
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(track.name).font(.headline)
                        Text(track.channelCount == 2 ? "Stereo" : "Mono")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .contentShape(.hoverEffect, RoundedRectangle(cornerRadius: 8))
            .hoverEffect(.highlight)
            .accessibilityLabel(track.name)
            .accessibilityValue(track.channelCount == 2 ? "Stereo" : "Mono")
            .accessibilityAddTraits(selected ? .isSelected : [])
            .accessibilityIdentifier(selected ? "mix-selected-track" : "mix-track-\(track.id.uuidString)")

            MobileMixWaveform(track: track, duration: mix.session.duration, tint: color, active: !track.isMuted)
                .equatable()
                .frame(height: 46)
                .accessibilityHidden(true)

            MobileMixChannelControls(mix: mix, track: track, inline: false)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioPalette.panel, in: RoundedRectangle(cornerRadius: 10))
        .overlay {
            RoundedRectangle(cornerRadius: 10)
                .strokeBorder(selected ? StudioPalette.ink : StudioPalette.rule, lineWidth: selected ? 1.5 : 1)
                .allowsHitTesting(false)
        }
    }
}
