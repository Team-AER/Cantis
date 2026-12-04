import SwiftUI

enum PlaybackSurface: Equatable {
    case mix, library
}

struct WorkspacePlaybackActivity {
    let source: PlaybackSurface
    let title: String
    let isPlaying: Bool
    let elapsed: Double
    let duration: Double
    let returnLabel: String
    let toggle: () -> Void
    let seek: (Double) -> Void
    let open: () -> Void
}

struct WorkspaceToolbarPlayback: View {
    let playback: WorkspacePlaybackActivity
    let width: CGFloat
    @State private var seekDraft: Double?
    @FocusState private var scrubberFocused: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var position: Double { seekDraft ?? playback.elapsed }
    private var time: String { PlayerTime.string(position) + " / " + PlayerTime.string(playback.duration) }

    var body: some View {
        let fraction = playback.duration > 0 ? position / playback.duration : 0
        return WorkspaceProgressPill(fraction: fraction, animatesProgress: seekDraft == nil) {
            HStack(spacing: 7) {
                Button(action: playback.toggle) {
                    Image(systemName: playback.isPlaying ? "pause.fill" : "play.fill")
                        .font(.system(size: 11, weight: .semibold))
                        .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                        .frame(width: 23, height: 23)
                        .background(.primary.opacity(0.08), in: Circle())
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .help(playback.isPlaying ? "Pause playback" : "Resume playback")
                .accessibilityLabel(playback.isPlaying ? "Pause playback" : "Resume playback")
                .accessibilityIdentifier("activity-playback-toggle")

                scrubber

                Button(action: playback.open) {
                    HStack(spacing: 4) {
                        Text(PlayerTime.string(position))
                            .font(.caption.monospacedDigit())
                        Image(systemName: "arrow.up.right")
                            .font(.system(size: 8, weight: .semibold))
                    }
                    .foregroundStyle(.secondary)
                    .fixedSize()
                    .frame(minHeight: 24)
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .help(playback.returnLabel + " · " + playback.title)
                .accessibilityLabel(playback.returnLabel + ", " + playback.title)
                .accessibilityIdentifier("activity-playback-open")
            }
            .frame(width: width - 18)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Workspace playback")
        .accessibilityIdentifier("activity-strip")
    }

    private var scrubber: some View {
        GeometryReader { geometry in
            Text(playback.title)
                .font(.callout.weight(.medium)).lineLimit(1)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
                .contentShape(.rect)
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in seekDraft = seconds(at: value.location.x, width: geometry.size.width) }
                        .onEnded { value in
                            playback.seek(seconds(at: value.location.x, width: geometry.size.width))
                            seekDraft = nil
                            scrubberFocused = true
                        }
                )
        }
        .frame(height: 26)
        .help(playback.title + " · Click or drag to seek")
        .focusable(playback.duration > 0)
        .focused($scrubberFocused)
        .onKeyPress(.leftArrow) { seek(by: -5); return .handled }
        .onKeyPress(.rightArrow) { seek(by: 5); return .handled }
        .accessibilityRepresentation {
            Slider(value: Binding(get: { position }, set: { playback.seek($0) }),
                   in: 0...max(0.001, playback.duration), step: min(5, max(0.001, playback.duration)))
                .accessibilityLabel("Playback position, " + playback.title)
                .accessibilityValue(time)
                .accessibilityIdentifier("activity-playback-position")
                .disabled(playback.duration <= 0)
        }
    }

    private func seconds(at x: CGFloat, width: CGFloat) -> Double {
        Double(min(1, max(0, x / max(1, width)))) * playback.duration
    }

    private func seek(by seconds: Double) {
        playback.seek(min(playback.duration, max(0, position + seconds)))
    }
}
