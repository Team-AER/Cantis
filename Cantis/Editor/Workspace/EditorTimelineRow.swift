import SwiftUI

enum EditorTimelineLayout {
    static let trackHeaderWidth: CGFloat = 244
    static let waveformHeight: CGFloat = 37
    static let rowInset: CGFloat = 6
    static let rowSpacing: CGFloat = 8
    static let rowHeight = waveformHeight + 2 * rowInset
}

enum EditorTrackDrag {
    case moving(CGPoint), dropped(CGPoint), cancelled
}

enum EditorTrackColor {
    static func color(for id: UUID) -> Color {
        let colors = [StudioPalette.ink, StudioPalette.pink, Color(red: 0.47, green: 0.80, blue: 0.71),
                      Color(red: 0.94, green: 0.68, blue: 0.39)]
        return colors[Int(id.uuid.0) % colors.count]
    }
}

struct EditorTimelineRow<Selection: View, Actions: View>: View {
    let track: MixTrack
    let index: Int
    let duration: Double
    let position: Double
    let selected: Bool
    let reorderSpace: Namespace.ID
    let insertionEdge: VerticalEdge?
    let selection: Selection
    let actions: Actions
    let select: () -> Void
    let mute: () -> Void
    let solo: () -> Void
    let seek: (Double) -> Void
    let move: (Double) -> Void
    let adjusting: (Bool) -> Void
    let reorder: (EditorTrackDrag) -> Void
    @State private var dragOrigin: Double?
    @State private var dragSpan = 0.0
    @GestureState private var reordering = false

    var body: some View {
        HStack(spacing: 10) {
            HStack(spacing: 4) {
                reorderHandle
                selection
                toggle("M", name: "Mute", active: track.isMuted, action: mute)
                toggle("S", name: "Solo", active: track.isSolo, action: solo)
                actions
            }
            .frame(width: EditorTimelineLayout.trackHeaderWidth)
            GeometryReader { geometry in
                Canvas { context, size in
                    guard duration > 0, size.width > 0, size.height > 0 else { return }
                    let width = size.width, height = size.height
                    let scale = width / (dragOrigin == nil ? duration : max(0.001, dragSpan))
                    let start = track.offset * scale
                    let length = max(1, track.duration * scale)
                    let rect = CGRect(x: start, y: 1, width: length, height: height - 2)
                    let color = EditorTrackColor.color(for: track.id)
                    let shape = Path(roundedRect: rect, cornerRadius: 4)
                    context.fill(shape, with: .color(color.opacity(track.isMuted ? 0.07 : 0.15)))
                    context.stroke(shape, with: .color(color.opacity(track.isMuted ? 0.2 : 0.45)), lineWidth: 0.75)
                    let peaks = track.peaks
                    if !peaks.isEmpty, track.sourceDuration > 0 {
                        var waveform = Path()
                        let bars = min(480, max(1, Int(length / 3)))
                        for bar in 0..<bars {
                            let fraction = (Double(bar) + 0.5) / Double(bars)
                            let sample = (track.trimStart + fraction * track.duration) / track.sourceDuration
                            let peak = peaks[min(peaks.count - 1, max(0, Int(sample * Double(peaks.count))))]
                            let half = max(0.7, 0.4 * height * min(1, sqrt(Double(peak))))
                            let x = start + fraction * length
                            waveform.move(to: CGPoint(x: x, y: height / 2 - half))
                            waveform.addLine(to: CGPoint(x: x, y: height / 2 + half))
                        }
                        context.stroke(waveform, with: .color(color.opacity(track.isMuted ? 0.35 : 0.9)), lineWidth: 1.6)
                    }
                    var head = Path()
                    let x = min(max(0.5, position * scale), width - 0.5)
                    head.move(to: CGPoint(x: x, y: 0)); head.addLine(to: CGPoint(x: x, y: height))
                    context.stroke(head, with: .color(.white.opacity(0.85)), lineWidth: 1)
                }
                .contentShape(.rect)
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { gesture in
                            let width = geometry.size.width
                            guard width > 0, abs(gesture.translation.width) >= 3 else { return }
                            if dragOrigin == nil {
                                let pressTime = gesture.startLocation.x * duration / width
                                guard pressTime >= track.offset, pressTime <= track.offset + track.duration else { return }
                                select()
                                adjusting(true)
                                dragOrigin = track.offset
                                dragSpan = duration
                            }
                            if let origin = dragOrigin {
                                move(max(0, origin + gesture.translation.width * dragSpan / width))
                            }
                        }
                        .onEnded { gesture in
                            if dragOrigin != nil {
                                adjusting(false)
                                dragOrigin = nil
                            } else if geometry.size.width > 0 {
                                select()
                                seek(duration * gesture.location.x / geometry.size.width)
                            }
                        }
                )
                .help("Click to seek. Drag the clip to move it.")
            }
            .frame(height: EditorTimelineLayout.waveformHeight).accessibilityHidden(true)
        }
        .padding(.vertical, EditorTimelineLayout.rowInset).padding(.horizontal, 9)
        .background(selected ? StudioPalette.ink.opacity(0.07) : StudioPalette.panel, in: .rect(cornerRadius: 7))
        .overlay {
            RoundedRectangle(cornerRadius: 7)
                .strokeBorder(selected ? StudioPalette.ink.opacity(0.55) : StudioPalette.rule)
                .allowsHitTesting(false)
        }
        .overlay(alignment: insertionEdge == .bottom ? .bottom : .top) {
            if let insertionEdge {
                Capsule().fill(StudioPalette.ink)
                    .frame(height: 2)
                    .offset(y: insertionEdge == .bottom ? 4 : -4)
                    .allowsHitTesting(false)
                    .accessibilityHidden(true)
            }
        }
        .accessibilityElement(children: .contain)
    }

    private var reorderHandle: some View {
        Image(systemName: "line.3.horizontal")
            .font(.caption.weight(.medium))
            .foregroundStyle(.secondary)
            .frame(width: 28, height: 32)
            .contentShape(.rect)
            .gesture(DragGesture(minimumDistance: 5, coordinateSpace: .named(reorderSpace))
                .updating($reordering) { _, active, _ in active = true }
                .onChanged { reorder(.moving($0.location)) }
                .onEnded { reorder(.dropped($0.location)) })
            .onChange(of: reordering) { _, active in if !active { reorder(.cancelled) } }
            .help("Drag to reorder tracks")
            .accessibilityHidden(true)
    }

    private func toggle(_ letter: String, name: String, active: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Text(letter).font(.caption.monospaced().weight(.semibold)).frame(width: 28, height: 28)
                .foregroundStyle(active ? .white : .secondary)
                .background(active ? StudioPalette.cobalt.opacity(0.8) : Color.white.opacity(0.055), in: .rect(cornerRadius: 4))
        }
        .buttonStyle(.plain).help("\(name) \(track.name)").accessibilityLabel("\(name) \(track.name)")
        .accessibilityValue(active ? "On" : "Off").accessibilityAddTraits(active ? .isSelected : [])
        .accessibilityIdentifier("editor-\(name.lowercased())-\(index)")
    }
}

struct EditorTimelineRuler: View {
    let duration: Double
    let seek: (Double) -> Void

    var body: some View {
        HStack(spacing: 10) {
            Text("Tracks").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                .frame(width: EditorTimelineLayout.trackHeaderWidth, alignment: .leading)
            GeometryReader { geometry in
                Canvas { context, size in
                    let ticks = size.width >= 270 ? 4 : 2
                    for tick in 0...ticks {
                        let fraction = Double(tick) / Double(ticks)
                        let seconds = fraction * duration
                        let title = duration < 5 ? seconds.formatted(.number.precision(.fractionLength(1))) + "s" : PlayerTime.string(seconds)
                        let text = Text(title).font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                        let anchor: UnitPoint = tick == 0 ? .topLeading : tick == ticks ? .topTrailing : .top
                        let x = fraction * size.width
                        context.draw(text, at: CGPoint(x: x, y: 0), anchor: anchor)
                        var rule = Path()
                        rule.move(to: CGPoint(x: x, y: size.height - 4))
                        rule.addLine(to: CGPoint(x: x, y: size.height))
                        context.stroke(rule, with: .color(StudioPalette.rule), lineWidth: 1)
                    }
                }
                .contentShape(.rect)
                .onTapGesture { point in
                    if geometry.size.width > 0 { seek(point.x * duration / geometry.size.width) }
                }
            }.frame(height: 19)
        }.padding(.horizontal, 9).accessibilityHidden(true)
    }
}
