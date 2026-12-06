import SwiftUI

/// One timeline in source seconds, from the first audition through the editor handoff.
struct WelcomePhraseView: View {
    let piano: OnboardingPiano
    let editing: Bool
    @Binding var start: Double
    @Binding var length: Double
    let onBeginInteraction: () -> Void

    @FocusState private var focused: Bool
    @State private var grabOffset: Double?

    private var hasLoop: Bool { editing && length > 0 && piano.duration > 0 }
    private var maximumStart: Double { max(0, piano.duration - length) }
    private var startTime: Double { min(max(0, start), maximumStart) }
    private var endTime: Double { min(startTime + length, piano.duration) }
    private var position: Double { hasLoop ? startTime : piano.currentTime }
    private var selectionText: String { PlayerTime.string(startTime) + " – " + PlayerTime.string(endTime) }

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(spacing: 8) {
                // The waveform needs no name; the loop does, beside its range.
                if editing {
                    Label("Loop", systemImage: "repeat")
                        .font(.callout.weight(.semibold))
                } else {
                    Text("Drag to listen").font(.caption).foregroundStyle(.secondary)
                }
                if hasLoop {
                    Text(selectionText).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
                Spacer()
                if editing {
                    Picker("Loop length", selection: Binding(get: { length }, set: { newLength, _ in
                        changeLength(newLength)
                    })) {
                        Text("8 s").tag(8.0)
                        Text("16 s").tag(16.0)
                        Text("Full").tag(0.0)
                    }
                    .labelsHidden().pickerStyle(.segmented).frame(width: 158)
                    .accessibilityIdentifier("welcome-loop-length")
                }
            }
            .frame(height: 25)

            GeometryReader { geometry in
                let divisions = geometry.size.width >= 560 ? 8 : 4
                VStack(spacing: 4) {
                    lane(width: geometry.size.width, divisions: divisions)
                    ruler(divisions: divisions)
                        .accessibilityHidden(true)
                }
            }
            .frame(height: 89)
        }
        .foregroundStyle(.primary)
    }

    private func lane(width: CGFloat, divisions: Int) -> some View {
        Canvas { context, size in
            let duration = piano.duration
            guard duration > 0 else { return }
            let playhead = min(max(1, piano.currentTime / duration * size.width), size.width - 1)
            let loop = CGRect(x: startTime / duration * size.width, y: 0,
                              width: (endTime - startTime) / duration * size.width, height: size.height)
            if hasLoop {
                context.fill(Path(loop), with: .color(StudioPalette.cobalt.opacity(0.42)))
            }
            for division in 1..<divisions {
                let x = size.width * Double(division) / Double(divisions)
                context.fill(Path(CGRect(x: x, y: 0, width: 0.7, height: size.height)), with: .color(.white.opacity(0.12)))
            }
            let peaks = waveform(in: size)
            let stroke = StrokeStyle(lineWidth: 1.7, lineCap: .round)
            context.stroke(peaks, with: .color(.white.opacity(hasLoop ? 0.49 : 0.72)), style: stroke)
            var highlighted = context
            highlighted.clip(to: Path(hasLoop ? loop : CGRect(x: 0, y: 0, width: playhead, height: size.height)))
            highlighted.stroke(peaks, with: .color(hasLoop ? .white : StudioPalette.ink), style: stroke)
            if hasLoop {
                let outline = loop.insetBy(dx: 0.7, dy: 0.7)
                context.stroke(Path(roundedRect: outline, cornerRadius: 3), with: .color(StudioPalette.ink), lineWidth: 1.5)
            }
            // A cap distinguishes the live playhead from both ends of the loop.
            let head = Path { p in
                p.move(to: .init(x: playhead - 4, y: 0))
                p.addLine(to: .init(x: playhead + 4, y: 0))
                p.addLine(to: .init(x: playhead + 4, y: 4))
                p.addLine(to: .init(x: playhead, y: 8))
                p.addLine(to: .init(x: playhead - 4, y: 4))
                p.closeSubpath()
            }
            context.fill(Path(CGRect(x: playhead - 1, y: 0, width: 2, height: size.height)), with: .color(StudioPalette.pink))
            context.fill(head, with: .color(StudioPalette.pink))
        }
        .frame(height: 68)
        .background(Color.black.opacity(0.48))
        .clipShape(.rect(cornerRadius: 6))
        .overlay {
            RoundedRectangle(cornerRadius: 6)
                .strokeBorder(focused ? StudioPalette.ink : .white.opacity(0.17), lineWidth: focused ? 1.6 : 0.7)
                .allowsHitTesting(false)
        }
        .contentShape(Rectangle())
        .pointerStyle(hasLoop ? (grabOffset == nil ? .grabIdle : .grabActive) : .rectSelection)
        .gesture(DragGesture(minimumDistance: 0).onChanged { drag in
            guard piano.duration > 0, width > 0 else { return }
            let secondsPerPoint = piano.duration / width
            if grabOffset == nil {
                focused = true
                onBeginInteraction()
                let origin = drag.startLocation.x * secondsPerPoint
                grabOffset = hasLoop && (startTime...endTime).contains(origin) ? origin - startTime : (hasLoop ? length / 2 : 0)
            }
            move(to: drag.location.x * secondsPerPoint - (grabOffset ?? 0))
        }.onEnded { _ in grabOffset = nil })
        .focusable(piano.duration > 0).focused($focused)
        .onKeyPress(.leftArrow) { nudge(-1) }
        .onKeyPress(.rightArrow) { nudge(1) }
        .accessibilityRepresentation {
            let label = hasLoop ? "Piano phrase start" : "Recording position"
            let adjustment = Binding(get: { position }, set: { value in
                onBeginInteraction()
                move(to: value)
            })
            Slider(value: adjustment, in: 0...max(1, hasLoop ? maximumStart : piano.duration), step: 1) {
                Text(label)
            }
            .disabled(piano.duration <= 0)
            .accessibilityValue(hasLoop ? selectionText : PlayerTime.string(piano.currentTime) + " of " + PlayerTime.string(piano.duration))
            .accessibilityIdentifier(hasLoop ? "welcome-phrase-position" : "welcome-piano-position")
        }
    }

    private func waveform(in size: CGSize) -> Path {
        let peaks = piano.waveform
        var path = Path()
        guard !peaks.isEmpty else { return path }
        let count = min(peaks.count, max(1, Int(size.width / 2.7)))
        let mid = size.height / 2
        for index in 0..<count {
            let first = index * peaks.count / count
            let next = (index + 1) * peaks.count / count
            let level = CGFloat(peaks[first..<next].max() ?? 0)
            let height = max(0.45, level * (mid - 6))
            let x = size.width * (CGFloat(index) + 0.5) / CGFloat(count)
            path.move(to: .init(x: x, y: mid - height))
            path.addLine(to: .init(x: x, y: mid + height))
        }
        return path
    }

    private func ruler(divisions: Int) -> some View {
        GeometryReader { geometry in
            ZStack(alignment: .leading) {
                ForEach(0...divisions, id: \.self) { division in
                    let fraction = CGFloat(division) / CGFloat(divisions)
                    Text(PlayerTime.string(piano.duration * fraction))
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .frame(width: 42, alignment: division == 0 ? .leading : (division == divisions ? .trailing : .center))
                        .position(x: max(21, min(geometry.size.width - 21, geometry.size.width * fraction)), y: 8)
                }
            }
        }
        .frame(height: 17)
    }

    private func nudge(_ seconds: Double) -> KeyPress.Result {
        guard piano.duration > 0 else { return .ignored }
        onBeginInteraction()
        move(to: position + seconds)
        return .handled
    }

    private func move(to seconds: Double) {
        guard piano.duration > 0 else { return }
        if hasLoop {
            start = min(maximumStart, max(0, seconds))
            piano.setLoop(start...min(start + length, piano.duration), audition: true)
        } else {
            piano.audition(at: min(piano.duration, max(0, seconds)))
        }
    }

    private func changeLength(_ newLength: Double) {
        guard length != newLength, piano.duration > 0 else { return }
        let previousStart = length == 0 ? piano.currentTime : startTime
        onBeginInteraction()
        length = newLength
        if newLength > 0 {
            start = min(max(0, piano.duration - newLength), previousStart)
            piano.setLoop(start...min(start + newLength, piano.duration), audition: true)
        } else {
            piano.setLoop(nil)
            piano.audition(at: piano.currentTime)
        }
    }
}
