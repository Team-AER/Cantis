import AppKit
import SwiftUI

/// Rounded bars of a recording or take, loudest peak per bar. Bars inside `kept` print in paper, the part already
/// heard in the studio's ink, and bars outside the kept part fade back.
struct RecordWaveform: View {
    let peaks: [Float]
    /// The kept share of the whole, 0...1 at each end.
    var kept: ClosedRange<Double> = 0...1
    /// How far playback has come, 0...1 of the whole, or nil when nothing plays from here.
    var playhead: Double?
    var barSpacing: CGFloat = 2

    var body: some View {
        Canvas { context, size in
            guard !peaks.isEmpty else { return }
            let count = peaks.count
            let pitch = size.width / CGFloat(count)
            let width = max(1, pitch - barSpacing)
            for (index, peak) in peaks.enumerated() {
                let share = (Double(index) + 0.5) / Double(count)
                let height = max(4, CGFloat(min(1, max(0, peak))) * size.height)
                let rect = CGRect(x: CGFloat(index) * pitch + (pitch - width) / 2, y: (size.height - height) / 2,
                                  width: width, height: height)
                let color: Color = if !kept.contains(share) {
                    .white.opacity(0.22)
                } else if let playhead, share <= playhead {
                    StudioPalette.ink
                } else {
                    StudioPalette.paper
                }
                context.fill(Path(roundedRect: rect, cornerRadius: min(2, width / 2)), with: .color(color))
            }
        }
        .accessibilityHidden(true)
    }
}

/// The recording's waveform with a handle at each end of the kept part. Dragging a handle trims; clicking the kept
/// part moves playback there.
struct TrimmableWaveform: View {
    let peaks: [Float]
    let duration: TimeInterval
    let start: TimeInterval
    let end: TimeInterval
    var playhead: TimeInterval?
    let trim: (_ start: TimeInterval?, _ end: TimeInterval?) -> Void
    let seek: (TimeInterval) -> Void

    @State private var dragging: Edge?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private enum Edge { case start, end }
    private static let space = "trim"

    var body: some View {
        GeometryReader { proxy in
            let width = proxy.size.width
            ZStack(alignment: .leading) {
                RecordWaveform(peaks: peaks, kept: share(start)...max(share(start), share(end)),
                               playhead: playhead.map(share))
                    .contentShape(.rect)
                    .onTapGesture { location in
                        seek(min(end, max(start, Double(location.x / max(1, width)) * duration)))
                    }
                handle(.start, x: CGFloat(share(start)) * width, width: width)
                handle(.end, x: CGFloat(share(end)) * width, width: width)
            }
            .coordinateSpace(.named(Self.space))
        }
        .padding(.vertical, 4)
    }

    private func share(_ seconds: TimeInterval) -> Double {
        duration > 0 ? min(1, max(0, seconds / duration)) : 0
    }

    private func handle(_ edge: Edge, x: CGFloat, width: CGFloat) -> some View {
        let active = dragging == edge
        return Capsule()
            .fill(StudioPalette.ink)
            .frame(width: active ? 4 : 3)
            .padding(.vertical, -4)
            .frame(width: 16)
            .contentShape(.rect)
            .offset(x: min(max(x, 1.5), width - 1.5) - 8)
            .onHover { inside in
                if inside { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() }
            }
            .gesture(
                DragGesture(minimumDistance: 0, coordinateSpace: .named(Self.space))
                    .onChanged { value in
                        dragging = edge
                        let seconds = Double(value.location.x / max(1, width)) * duration
                        switch edge {
                        case .start: trim(seconds, nil)
                        case .end: trim(nil, seconds)
                        }
                    }
                    .onEnded { _ in dragging = nil }
            )
            .animation(reduceMotion ? nil : StudioMotion.hover, value: active)
            .accessibilityElement()
            .accessibilityLabel(edge == .start ? "Start of the kept part" : "End of the kept part")
            .accessibilityValue(RecordRoomViewModel.clock(edge == .start ? start : end))
            .accessibilityAdjustableAction { direction in
                let step: TimeInterval = direction == .increment ? 0.5 : -0.5
                switch edge {
                case .start: trim(start + step, nil)
                case .end: trim(nil, end + step)
                }
            }
    }
}
