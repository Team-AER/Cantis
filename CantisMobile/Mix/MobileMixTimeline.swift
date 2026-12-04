import SwiftUI

struct MobileMixTimeline: View {
    let mix: MobileMixStudio
    let position: Double
    let labelWidth: CGFloat
    let showsLaneButtons: Bool
    let select: (MixTrack) -> Void
    let scrub: (Double) -> Void
    let finishScrub: () -> Void
    @Environment(\.dynamicTypeSize) private var typeSize

    private static let standardRulerHeight: CGFloat = 44
    private static let laneTitleHeight: CGFloat = 44
    private static let waveformHeight: CGFloat = 82
    private static let rowSpacing: CGFloat = 8

    static func compactHeight(lanes: Int) -> CGFloat {
        standardRulerHeight + CGFloat(lanes) * (rowSpacing + laneTitleHeight + waveformHeight)
    }

    private var rulerHeight: CGFloat { typeSize.isAccessibilitySize ? 60 : Self.standardRulerHeight }
    private var duration: Double { mix.session.duration }
    private var aligned: Bool { labelWidth > 0 }

    var body: some View {
        let hasSolo = mix.session.tracks.contains(where: \.isSolo)
        VStack(spacing: Self.rowSpacing) {
            HStack(spacing: 0) {
                if aligned {
                    Text("Tracks")
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(.secondary)
                        .frame(width: labelWidth, alignment: .leading)
                }
                ruler
            }
            ForEach(Array(mix.session.tracks.enumerated()), id: \.element.id) { index, track in
                lane(track, tint: index.isMultiple(of: 2) ? StudioPalette.ink : StudioPalette.pink,
                     active: !track.isMuted && (!hasSolo || track.isSolo))
                    .id(track.id)
            }
        }
        .overlay {
            GeometryReader { bounds in
                let width = bounds.size.width - labelWidth
                let x = labelWidth + CGFloat(position / duration) * width
                if duration > 0, width > 0 {
                    let needleX = min(bounds.size.width - 1, max(labelWidth, x))
                    Circle().fill(StudioPalette.pink)
                        .frame(width: 7, height: 7)
                        .position(x: needleX, y: rulerHeight - 7)
                    Rectangle()
                        .fill(StudioPalette.pink)
                        .frame(width: 2, height: max(0, bounds.size.height - rulerHeight + 6))
                        .offset(x: needleX, y: rulerHeight - 6)
                }
            }
            .allowsHitTesting(false)
            .accessibilityHidden(true)
        }
        .environment(\.layoutDirection, .leftToRight)
    }

    private var ruler: some View {
        GeometryReader { bounds in
            Canvas { context, size in
                let marks = typeSize.isAccessibilitySize ? 2 : size.width >= 450 ? 5 : size.width >= 230 ? 4 : 3
                let tickBottom = size.height - 13
                for index in 0..<marks {
                    let fraction = Double(index) / Double(marks - 1)
                    let x = fraction * size.width
                    let anchor: UnitPoint = index == 0 ? .leading : index == marks - 1 ? .trailing : .center
                    let label = Text(Self.time(duration * fraction, precise: duration < 4))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                    context.draw(label, at: CGPoint(x: x, y: tickBottom / 2 - 2), anchor: anchor)
                    let tick = min(size.width - 0.5, max(0.5, x))
                    var line = Path()
                    line.move(to: CGPoint(x: tick, y: tickBottom - 6))
                    line.addLine(to: CGPoint(x: tick, y: tickBottom))
                    context.stroke(line, with: .color(StudioPalette.rule), lineWidth: 1)
                }
            }
            .contentShape(Rectangle())
            .simultaneousGesture(scrubGesture(width: bounds.size.width, allowsTap: true))
        }
        .frame(height: rulerHeight)
        .accessibilityHidden(true)
    }

    private func lane(_ track: MixTrack, tint: Color, active: Bool) -> some View {
        let selected = mix.selectedID == track.id
        return Group {
            if aligned {
                HStack(spacing: 0) {
                    HStack(spacing: 0) {
                        laneTitle(track, selected: selected)
                        if showsLaneButtons {
                            laneFlag("Mute", symbol: "speaker.slash", track: track, state: \.isMuted)
                            laneFlag("Solo", symbol: "headphones", track: track, state: \.isSolo)
                        }
                    }
                    .padding(.horizontal, 8)
                    .frame(width: labelWidth)
                    waveform(track, tint: tint, active: active)
                }
                .background(StudioPalette.panel, in: RoundedRectangle(cornerRadius: 10))
                .overlay { outline(selected) }
            } else {
                VStack(alignment: .leading, spacing: 0) {
                    laneTitle(track, selected: selected)
                    waveform(track, tint: tint, active: active)
                        .overlay { outline(selected) }
                }
            }
        }
    }

    private func outline(_ selected: Bool) -> some View {
        RoundedRectangle(cornerRadius: 10)
            .strokeBorder(selected ? StudioPalette.ink : StudioPalette.rule, lineWidth: selected ? 1.5 : 1)
            .allowsHitTesting(false)
    }

    private func laneTitle(_ track: MixTrack, selected: Bool) -> some View {
        Button { select(track) } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(track.name)
                    .font(.headline)
                    .foregroundStyle(selected ? StudioPalette.ink : Color.primary)
                if aligned || track.isMuted || track.isSolo {
                    Text(status(track))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, minHeight: Self.laneTitleHeight, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(track.name)
        .accessibilityValue("\(status(track)), \(Self.time(track.offset, precise: true)) to \(Self.time(track.offset + track.duration, precise: true))")
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityIdentifier(selected ? "mix-selected-track" : "mix-track-\(track.id.uuidString)")
    }

    private func laneFlag(_ title: String, symbol: String, track: MixTrack, state: WritableKeyPath<MixTrack, Bool>) -> some View {
        let active = track[keyPath: state]
        return Button {
            mix.adjusting(false)
            mix.update(track.id) { $0[keyPath: state].toggle() }
        } label: {
            Image(systemName: symbol)
                .foregroundStyle(active ? Color.white : Color.secondary)
                .frame(width: 44, height: 44)
                .background(active ? StudioPalette.cobalt : Color.white.opacity(0.10), in: Circle())
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(title) \(track.name)")
        .accessibilityAddTraits(active ? .isSelected : [])
    }

    private func waveform(_ track: MixTrack, tint: Color, active: Bool) -> some View {
        GeometryReader { bounds in
            MobileMixWaveform(track: track, duration: duration, tint: tint, active: active)
                .equatable()
                .contentShape(Rectangle())
                .onTapGesture { select(track) }
                .simultaneousGesture(scrubGesture(width: bounds.size.width, allowsTap: false))
        }
        .frame(height: Self.waveformHeight)
        .accessibilityHidden(true)
    }

    private func scrubGesture(width: CGFloat, allowsTap: Bool) -> some Gesture {
        DragGesture(minimumDistance: allowsTap ? 0 : 6)
            .onChanged { value in
                guard width > 0, abs(value.translation.width) >= abs(value.translation.height) else { return }
                scrub(duration * min(1, max(0, value.location.x / width)))
            }
            .onEnded { _ in finishScrub() }
    }

    private func status(_ track: MixTrack) -> String {
        let channels = track.channelCount == 2 ? "Stereo" : "Mono"
        if track.isMuted { return channels + " · Muted" }
        if track.isSolo { return channels + " · Solo" }
        return channels
    }

    static func time(_ value: Double, precise: Bool = false) -> String {
        Duration.seconds(max(0, value)).formatted(.time(pattern: .minuteSecond(
            padMinuteToLength: 1, fractionalSecondsLength: precise ? 1 : 0)))
    }
}

struct MobileMixWaveform: View, Equatable {
    let track: MixTrack
    let duration: Double
    let tint: Color
    var active = true

    var body: some View {
        Canvas { context, size in
            let peaks = track.peaks
            guard duration > 0, track.sourceDuration > 0, track.duration > 0, !peaks.isEmpty else { return }
            let rate = size.width / duration
            let start = track.offset * rate
            let clip = CGRect(x: start, y: 2, width: track.duration * rate, height: size.height - 4)
            context.fill(Path(roundedRect: clip, cornerRadius: 6), with: .color(tint.opacity(active ? 0.18 : 0.045)))

            var trace = Path()
            let step = track.sourceDuration / Double(peaks.count)
            let middle = size.height / 2
            for (index, peak) in peaks.enumerated() {
                let from = max(track.trimStart, Double(index) * step)
                let to = min(track.trimEnd, Double(index + 1) * step)
                guard from < to else { continue }
                let x = start + ((from + to) / 2 - track.trimStart) * rate
                let height = max(0.5, CGFloat(min(1, max(0, peak))).squareRoot() * (middle - 5))
                trace.move(to: CGPoint(x: x, y: middle - height))
                trace.addLine(to: CGPoint(x: x, y: middle + height))
            }
            context.stroke(trace, with: .color(tint.opacity(active ? 1 : 0.30)),
                           style: StrokeStyle(lineWidth: 1.6, lineCap: .round))
        }
        .background(StudioPalette.panel, in: RoundedRectangle(cornerRadius: 10))
    }
}
