import SwiftUI

struct MobilePreviewControls: View {
    let player: MobilePlayer
    let url: URL
    let nominalDuration: TimeInterval
    let playbackEnabled: Bool

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @GestureState private var scrubFraction: Double?
    @State private var errorMessage: String?
    @State private var peaks: [Float] = []
    @State private var measuredDuration: TimeInterval?

    private var selected: Bool { player.url == url }
    private var isPlaying: Bool { selected && player.isPlaying }
    private var duration: TimeInterval { selected ? player.duration : (measuredDuration ?? nominalDuration) }
    private var position: TimeInterval { scrubFraction.map { $0 * duration } ?? (selected ? player.currentTime : 0) }

    var body: some View {
        if playbackEnabled {
            transport
        } else {
            Label("Playback is available after composing finishes.", systemImage: "headphones")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .accessibilityElement(children: .combine)
        }
    }

    private var transport: some View {
        VStack(spacing: 8) {
            if !peaks.isEmpty {
                GeometryReader { proxy in
                    MobilePreviewWaveform(peaks: peaks, progress: position / max(0.001, duration))
                        .contentShape(Rectangle())
                        .gesture(DragGesture(minimumDistance: 0)
                            .updating($scrubFraction) { value, fraction, transaction in
                                transaction.animation = nil
                                fraction = clampedFraction(value.location.x, width: proxy.size.width)
                            }
                            .onEnded { value in
                                seek(clampedFraction(value.location.x, width: proxy.size.width) * duration)
                            })
                        .transaction { $0.animation = nil }
                }
                .frame(height: 66)
                .accessibilityRepresentation {
                    Slider(value: Binding(get: { min(duration, position) }, set: seek), in: 0...max(0.001, duration))
                        .accessibilityLabel("Playback position")
                        .accessibilityValue("\(Self.timeLabel(position)) of \(Self.timeLabel(duration))")
                        .accessibilityIdentifier("take-playback-position")
                }
            }
            HStack(spacing: 14) {
                Button {
                    perform { try player.toggle(url) }
                } label: {
                    Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                        .font(.title3.weight(.semibold))
                        .foregroundStyle(.white)
                        .frame(width: 48, height: 48)
                        .background(StudioPalette.cobalt, in: Circle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(isPlaying ? "Pause" : "Play")
                .accessibilityIdentifier("preview-play-pause")
                Text(Self.timeLabel(position))
                    .font(.title2.monospacedDigit().weight(.medium))
                    .contentTransition(reduceMotion ? .identity : .numericText())
                    .accessibilityHidden(true)
                Spacer(minLength: 12)
                Text(Self.timeLabel(duration))
                    .font(.body.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
            }
        }
        .padding(12)
        .mobileLibraryControl()
        .task(id: url) {
            guard peaks.isEmpty else { return }
            let timeline = await MobilePreviewWaveform.readTimeline(from: url)
            if !Task.isCancelled {
                peaks = timeline.peaks
                measuredDuration = timeline.duration
            }
        }
        .alert("Playback unavailable", isPresented: Binding(
            get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } }
        )) {
            Button("OK", role: .cancel) { errorMessage = nil }
        } message: {
            Text(errorMessage ?? "")
        }
    }

    private func clampedFraction(_ coordinate: CGFloat, width: CGFloat) -> Double {
        Double(min(1, max(0, coordinate / max(1, width))))
    }

    private func seek(_ time: TimeInterval) {
        guard playbackEnabled else { return }
        perform { try player.seek(to: time, in: url) }
    }

    static func timeLabel(_ time: TimeInterval) -> String {
        Duration.seconds(max(0, time).rounded(.down)).formatted(.time(pattern: .minuteSecond))
    }

    private func perform(_ action: () throws -> Void) {
        do { try action() } catch { errorMessage = error.localizedDescription }
    }
}
