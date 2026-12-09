import SwiftUI

/// A recording's waveform with the part a take will follow held between two handles. Drag either end to trim;
/// the kept part prints in paper and the rest fades. VoiceOver adjusts each end in half-second steps.
struct MobileRecordTrimmer: View {
    let peaks: [Float]
    let duration: TimeInterval
    let trim: ClosedRange<TimeInterval>
    /// Where playback is, in the recording's own seconds, or nil.
    let playhead: TimeInterval?
    let move: (MobileRecordRoom.TrimEdge, TimeInterval) -> Void

    @State private var dragging: MobileRecordRoom.TrimEdge?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// Room either side for the handles, so an end at the very edge can still be taken.
    private static let inset: CGFloat = 6

    var body: some View {
        GeometryReader { geometry in
            let width = max(1, geometry.size.width - Self.inset * 2)
            ZStack(alignment: .topLeading) {
                plot(width: width)
                    .accessibilityHidden(true)
                handleElement(.start, width: width, height: geometry.size.height)
                handleElement(.end, width: width, height: geometry.size.height)
            }
            .contentShape(Rectangle())
            .simultaneousGesture(DragGesture(minimumDistance: 2)
                .onChanged { event in
                    if dragging == nil {
                        // A drag that starts sideways near an end takes that end; anything else scrolls the page.
                        guard abs(event.translation.width) > abs(event.translation.height) else { return }
                        let fromStart = abs(event.startLocation.x - x(trim.lowerBound, width: width))
                        let fromEnd = abs(event.startLocation.x - x(trim.upperBound, width: width))
                        guard min(fromStart, fromEnd) <= 26 else { return }
                        dragging = fromStart < fromEnd ? .start : .end
                    }
                    if let dragging { move(dragging, seconds(at: event.location.x, width: width)) }
                }
                .onEnded { _ in dragging = nil })
        }
        .frame(height: 72)
        .sensoryFeedback(.selection, trigger: dragging == nil ? nil : Int((trim.upperBound - trim.lowerBound).rounded(.down)))
    }

    private func x(_ seconds: TimeInterval, width: CGFloat) -> CGFloat {
        Self.inset + CGFloat(seconds / max(0.001, duration)) * width
    }

    private func seconds(at x: CGFloat, width: CGFloat) -> TimeInterval {
        Double((x - Self.inset) / width) * duration
    }

    private func plot(width: CGFloat) -> some View {
        Canvas { context, size in
            let lower = x(trim.lowerBound, width: width)
            let upper = x(trim.upperBound, width: width)
            let plotTop: CGFloat = 4
            let plotHeight = size.height - 8
            // About one bar every 5 pt, each the loudest moment it covers.
            let count = max(1, min(max(1, peaks.count), Int(width / 5)))
            let pitch = width / CGFloat(count)
            let bar = max(1.5, pitch - 2)
            for index in 0..<count {
                let value = peaks.isEmpty ? 0 : MobileRecordLiveWave.height(Self.loudest(peaks, bin: index, of: count))
                let center = Self.inset + (CGFloat(index) + 0.5) * pitch
                let height = max(4, 6 + value * (plotHeight - 6))
                let rect = CGRect(x: center - bar / 2, y: plotTop + (plotHeight - height) / 2, width: bar, height: height)
                let kept = (lower...upper).contains(center)
                context.fill(Path(roundedRect: rect, cornerRadius: bar / 2),
                             with: .color(kept ? StudioPalette.paper : .white.opacity(0.22)))
            }
            if let playhead, trim.contains(playhead) {
                let position = x(playhead, width: width)
                context.fill(Path(CGRect(x: position - 0.75, y: plotTop, width: 1.5, height: plotHeight)),
                             with: .color(StudioPalette.pink))
            }
            for edge in [lower, upper] {
                let rule = Path(roundedRect: CGRect(x: edge - 1.5, y: 0, width: 3, height: size.height), cornerRadius: 1.5)
                let grip = Path(roundedRect: CGRect(x: edge - 4, y: size.height / 2 - 9, width: 8, height: 18), cornerRadius: 3)
                context.fill(rule, with: .color(StudioPalette.ink))
                context.fill(grip, with: .color(StudioPalette.ink))
            }
        }
        .animation(reduceMotion ? nil : MobileStudioMotion.quick, value: peaks.count)
    }

    static func loudest(_ peaks: [Float], bin: Int, of count: Int) -> Float {
        let start = bin * peaks.count / count
        let end = max(start + 1, (bin + 1) * peaks.count / count)
        return peaks[min(start, peaks.count - 1)..<min(end, peaks.count)].max() ?? 0
    }

    /// An invisible element over each end, for VoiceOver and Voice Control.
    private func handleElement(_ edge: MobileRecordRoom.TrimEdge, width: CGFloat, height: CGFloat) -> some View {
        let value = edge == .start ? trim.lowerBound : trim.upperBound
        return Color.clear
            .frame(width: 44, height: height)
            .offset(x: x(value, width: width) - 22)
            .accessibilityElement()
            .accessibilityLabel(edge == .start ? "Start of the kept part" : "End of the kept part")
            .accessibilityValue("\(value.formatted(.number.precision(.fractionLength(0...1)))) seconds")
            .accessibilityAdjustableAction { direction in
                let step = direction == .increment ? 0.5 : -0.5
                move(edge, value + step)
            }
            .accessibilityIdentifier(edge == .start ? "record-trim-start" : "record-trim-end")
    }
}
