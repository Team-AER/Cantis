import SwiftUI

@MainActor @Observable
final class MobileComposeWaveforms {
    struct Request: Hashable {
        let url: URL
        let duration: TimeInterval
    }

    private(set) var peaks: [Request: [Float]] = [:]
    @ObservationIgnored private var pending: [Request: Task<Void, Never>] = [:]

    static func requests(for draft: MobileComposition, active: Bool) -> Set<Request> {
        guard active else { return [] }
        let inputs = [draft.selectedAudio, draft.mode == .cover ? draft.coverReference : nil]
        return Set(inputs.compactMap { input in
            guard let input, input.isAvailable else { return nil }
            return Request(url: input.url, duration: min(input.duration, Double(draft.renderPreset.rawValue)))
        })
    }

    func update(_ requests: Set<Request>) {
        for key in Set(pending.keys).subtracting(requests) {
            pending.removeValue(forKey: key)?.cancel()
        }
        peaks = peaks.filter { requests.contains($0.key) }
        for request in requests where peaks[request] == nil && pending[request] == nil {
            pending[request] = Task {
                let result = await MobilePreviewWaveform.read(from: request.url, maximumDuration: request.duration)
                guard !Task.isCancelled else { return }
                peaks[request] = result
                pending.removeValue(forKey: request)
            }
        }
    }
}

struct MobileComposeWaveform: View {
    let waveforms: MobileComposeWaveforms
    let input: MobileAudioInput
    let duration: TimeInterval
    let previewDuration: TimeInterval
    let range: RepaintRange?
    let setRange: (RepaintRange) -> Void

    @State private var draggedEndpoint: MobileRepaintEndpoint?
    @State private var draggingRange: RepaintRange?
    private let handleInset: CGFloat = 7

    private var peaks: [Float]? {
        waveforms.peaks[.init(url: input.url, duration: previewDuration)]
    }
    private var currentRange: RepaintRange? { draggingRange ?? range }

    var body: some View {
        VStack(spacing: 5) {
            GeometryReader { geometry in
                let width = max(1, geometry.size.width - handleInset * 2)
                ZStack {
                    plot(width: width, peaks: peaks ?? [])
                        .accessibilityHidden(true)
                    if peaks == nil {
                        ProgressView("Loading waveform")
                            .font(.footnote)
                    } else if peaks?.isEmpty == true {
                        Text("Waveform unavailable")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                }
                .contentShape(Rectangle())
                .simultaneousGesture(DragGesture(minimumDistance: 2)
                    .onChanged { event in
                        guard let original = range else { return }
                        if draggedEndpoint == nil {
                            guard abs(event.translation.width) > abs(event.translation.height) else { return }
                            let startX = xPosition(original.start, width: width)
                            let endX = xPosition(original.end, width: width)
                            let fromStart = abs(event.startLocation.x - startX)
                            let fromEnd = abs(event.startLocation.x - endX)
                            guard min(fromStart, fromEnd) <= 22 else { return }
                            draggedEndpoint = fromStart <= fromEnd ? .start : .end
                        }
                        let position = Double((event.location.x - handleInset) / width) * duration
                        draggingRange = draggedEndpoint?.move(to: position, in: original, limit: previewDuration)
                    }
                    .onEnded { _ in
                        if let draggingRange { setRange(draggingRange) }
                        draggedEndpoint = nil
                        draggingRange = nil
                    })
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("Recording waveform")
                .accessibilityValue(accessibilityDescription)
            }
            .frame(height: 96)

            HStack {
                Text(Self.clock(0))
                Spacer()
                Text(Self.clock(duration))
            }
            .padding(.horizontal, handleInset)
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
            .accessibilityHidden(true)
        }

    }

    private var accessibilityDescription: String {
        if peaks == nil { return "Loading waveform" }
        if peaks?.isEmpty == true { return "Waveform unavailable" }
        guard let currentRange else { return "\(MobileComposition.display(previewDuration)) seconds of audio" }
        return "Repaint from \(MobileComposition.display(currentRange.start)) to \(MobileComposition.display(currentRange.end)) seconds"
    }

    private func xPosition(_ seconds: Double, width: CGFloat) -> CGFloat {
        handleInset + CGFloat(seconds / duration) * width
    }

    private func plot(width: CGFloat, peaks: [Float]) -> some View {
        Canvas { context, size in
            let plotHeight = max(1, size.height - 13)
            let mid = plotHeight / 2
            let start = currentRange.map { xPosition($0.start, width: width) }
            let end = currentRange.map { xPosition($0.end, width: width) }
            if let start, let end {
                context.fill(Path(CGRect(x: start, y: 4, width: max(0, end - start), height: plotHeight - 4)),
                             with: .color(StudioPalette.cobalt.opacity(0.27)))
            }

            let signalWidth = width * previewDuration / duration
            let pitch = signalWidth / CGFloat(max(1, peaks.count))
            var normal = Path()
            var selected = Path()
            for (index, peak) in peaks.enumerated() {
                let x = handleInset + (CGFloat(index) + 0.5) * pitch
                let amplitude = max(0.5, CGFloat(peak) * (mid - 6))
                let point = CGPoint(x: x, y: mid - amplitude)
                let bottom = CGPoint(x: x, y: mid + amplitude)
                if let start, let end, (start...end).contains(x) {
                    selected.move(to: point)
                    selected.addLine(to: bottom)
                } else {
                    normal.move(to: point)
                    normal.addLine(to: bottom)
                }
            }
            let stroke = StrokeStyle(lineWidth: min(2.5, pitch * 0.66), lineCap: .round)
            context.stroke(normal, with: .color(.white.opacity(0.74)), style: stroke)
            context.stroke(selected, with: .color(StudioPalette.ink), style: stroke)

            var ticks = Path()
            let count = max(1, Int(duration))
            for index in 0...count {
                let x = handleInset + CGFloat(index) / CGFloat(count) * width
                ticks.move(to: CGPoint(x: x, y: plotHeight + 3))
                ticks.addLine(to: CGPoint(x: x, y: size.height - (index.isMultiple(of: 5) ? 1 : 5)))
            }
            context.stroke(ticks, with: .color(.white.opacity(0.4)), lineWidth: 1)

            if let start, let end {
                for x in [start, end] {
                    let edge = Path(roundedRect: CGRect(x: x - 1.25, y: 2, width: 2.5, height: plotHeight + 3), cornerRadius: 1.25)
                    let handle = Path(roundedRect: CGRect(x: x - 4, y: mid - 8, width: 8, height: 16), cornerRadius: 3)
                    context.fill(edge, with: .color(StudioPalette.ink))
                    context.fill(handle, with: .color(StudioPalette.ink))
                }
            }
        }
    }

    static func clock(_ seconds: TimeInterval) -> String {
        Duration.seconds(seconds.rounded(.down)).formatted(.time(pattern: .minuteSecond))
    }
}
