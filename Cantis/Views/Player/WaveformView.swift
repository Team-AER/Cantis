import SwiftUI

/// The waveform is also the timeline: click, drag, or use the arrow keys to seek.
struct WaveformView: View {
    let duration: Double
    let progress: Double
    let samples: [Float]
    let onSeek: (Double) -> Void

    @State private var scrubFraction: Double?
    @FocusState private var focused: Bool

    private var position: Double { min(1, max(0, scrubFraction ?? progress)) }

    var body: some View {
        GeometryReader { proxy in
            Canvas { context, size in
                let top: CGFloat = 8
                let base = size.height - 7
                let center = (top + base) / 2
                let width = max(1, size.width)
                let count = max(1, min(samples.count, Int(width / 3.5)))
                var ticks = Path()
                for index in 0...32 {
                    let x = CGFloat(index) / 32 * width
                    ticks.move(to: CGPoint(x: x, y: base))
                    ticks.addLine(to: CGPoint(x: x, y: base + (index.isMultiple(of: 4) ? 6 : 3)))
                }
                context.stroke(ticks, with: .color(.white.opacity(0.34)), lineWidth: 1)

                var baseline = Path()
                baseline.move(to: CGPoint(x: 0, y: center))
                baseline.addLine(to: CGPoint(x: width, y: center))
                context.stroke(baseline, with: .color(.white.opacity(0.16)), lineWidth: 1)

                guard duration > 0 else { return }
                let head = max(1, min(width - 1, position * width))
                if !samples.isEmpty {
                    var wave = Path()
                    let pitch = width / CGFloat(count)
                    for index in 0..<count {
                        let start = index * samples.count / count
                        let end = (index + 1) * samples.count / count
                        let peak = CGFloat(samples[start..<end].max() ?? 0)
                        let amplitude = max(1, min(1, peak) * (base - top) * 0.42)
                        let x = (CGFloat(index) + 0.5) * pitch
                        wave.move(to: CGPoint(x: x, y: center - amplitude))
                        wave.addLine(to: CGPoint(x: x, y: center + amplitude))
                    }
                    let stroke = StrokeStyle(lineWidth: min(3.2, pitch * 0.61), lineCap: .round)
                    context.stroke(wave, with: .color(.white.opacity(0.63)), style: stroke)
                    var played = context
                    played.clip(to: Path(CGRect(x: 0, y: 0, width: head, height: base)))
                    played.stroke(wave, with: .linearGradient(
                        Gradient(colors: [StudioPalette.ink, StudioPalette.pink]),
                        startPoint: CGPoint(x: 0, y: center), endPoint: CGPoint(x: width, y: center)
                    ), style: stroke)
                }

                var marker = Path()
                marker.move(to: CGPoint(x: head, y: top - 1))
                marker.addLine(to: CGPoint(x: head, y: base))
                context.stroke(marker, with: .color(StudioPalette.pink), lineWidth: 1.5)
                context.fill(Path(roundedRect: CGRect(x: head - 3, y: top - 5, width: 6, height: 4), cornerRadius: 1),
                             with: .color(StudioPalette.pink))
            }
            .overlay(alignment: .topLeading) {
                if let scrubFraction {
                    Text(PlayerTime.string(scrubFraction * duration))
                        .font(.caption.monospacedDigit().weight(.semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(StudioPalette.panel, in: Capsule())
                        .overlay { Capsule().strokeBorder(StudioPalette.pink.opacity(0.65)) }
                        .fixedSize()
                        .position(x: min(max(20, scrubFraction * proxy.size.width), max(20, proxy.size.width - 20)), y: 12)
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .onChanged { value in
                    guard duration > 0 else { return }
                    scrubFraction = clampedFraction(value.location.x, width: proxy.size.width)
                }
                .onEnded { value in
                    guard duration > 0 else { return }
                    onSeek(clampedFraction(value.location.x, width: proxy.size.width))
                    scrubFraction = nil
                    focused = true
                })
        }
        .focusable(duration > 0)
        .focused($focused)
        .onKeyPress(.leftArrow) { seekBy(seconds: -5) }
        .onKeyPress(.rightArrow) { seekBy(seconds: 5) }
        .accessibilityRepresentation {
            Slider(value: Binding(get: { position * duration }, set: { onSeek($0 / max(duration, 0.001)) }),
                   in: 0...max(0.001, duration), step: min(5, max(0.001, duration)))
                .accessibilityLabel("Playback position")
                .accessibilityValue("\(PlayerTime.string(position * duration)) of \(PlayerTime.string(duration))")
                .disabled(duration <= 0)
        }
        .help("Click or drag to seek. Use the left and right arrow keys to move five seconds.")
    }

    private func clampedFraction(_ x: CGFloat, width: CGFloat) -> Double {
        max(0, min(1, x / max(1, width)))
    }

    private func seekBy(seconds: Double) -> KeyPress.Result {
        guard duration > 0 else { return .ignored }
        onSeek(min(1, max(0, position + seconds / duration)))
        return .handled
    }
}
