import SwiftUI

/// The take on the turntable beside the iPad writing desk: its sleeve, with the record out and turning while it plays.
struct MobileComposeListening: View {
    let take: RenderMeasurement
    let player: MobilePlayer
    let failed: (String) -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var playing: Bool { player.isPlaying }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("On the turntable")
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.secondary)
                .accessibilityAddTraits(.isHeader)
            StudioPressing(mode: take.mode, tags: take.libraryTags, title: take.libraryTitle, playing: playing)
                .frame(height: 132)
            HStack(spacing: 12) {
                Button {
                    do { try player.toggle(take.audio) } catch { failed("Playback unavailable. \(error.localizedDescription)") }
                } label: {
                    Image(systemName: playing ? "pause.fill" : "play.fill")
                        .font(.title3)
                        .contentTransition(.symbolEffect(.replace))
                        .animation(reduceMotion ? nil : MobileStudioMotion.quick, value: playing)
                        .frame(width: 44, height: 44)
                        .background(.white.opacity(0.08), in: Circle())
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .foregroundStyle(StudioPalette.ink)
                .hoverEffect(.highlight)
                .accessibilityLabel(playing ? "Pause \(take.libraryTitle)" : "Play \(take.libraryTitle)")
                .accessibilityIdentifier("compose-listening-toggle")
                VStack(alignment: .leading, spacing: 2) {
                    Text(take.libraryTitle)
                        .font(.system(.headline, design: .serif).italic())
                        .lineLimit(2)
                    Text("\(MobilePreviewControls.timeLabel(player.currentTime)) / \(MobilePreviewControls.timeLabel(player.duration))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .accessibilityLabel("\(MobilePreviewControls.timeLabel(player.currentTime)) of \(MobilePreviewControls.timeLabel(player.duration))")
                }
                .accessibilityElement(children: .combine)
            }
        }
        .padding(14)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
        .overlay {
            RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule).allowsHitTesting(false)
        }
    }
}
