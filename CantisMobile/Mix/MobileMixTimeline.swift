import SwiftUI

struct MobileMixTimeline: View {
    let mix: MobileMixStudio
    let position: Double
    let labelWidth: CGFloat
    let showsLaneButtons: Bool
    let select: (MixTrack) -> Void
    let beginScrub: () -> Void
    let setPosition: (Double) -> Void
    let finishScrub: () -> Void
    /// Shows a quiet lane that imports audio when the mix has only one track.
    var addTrack: (() -> Void)?
    var editTiming: ((MixTrack) -> Void)?
    var reimagine: ((MixTrack) -> Void)?
    /// Adds dropped files below the given lane, or at the end for `nil`. Returns whether the drop was taken.
    var dropAudio: (([URL], UUID?) -> Bool)?
    var waveformHeight = Self.standardWaveformHeight
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var targetedLane: UUID?
    @State private var slotTargeted = false
    @State private var timelineTargeted = false
    /// The drop slot stays offered briefly after `dragging` ends, so moving between a lane and the gap
    /// below it does not make the slot blink in and out.
    @State private var slotOffered = false

    private static let standardRulerHeight: CGFloat = 44
    private static let laneTitleHeight: CGFloat = 44
    static let standardWaveformHeight: CGFloat = 82
    private static let rowSpacing: CGFloat = 8

    static func compactHeight(lanes: Int, waveformHeight: CGFloat = standardWaveformHeight) -> CGFloat {
        standardRulerHeight + CGFloat(lanes) * (rowSpacing + laneTitleHeight + waveformHeight)
    }

    /// A drag is over the lanes, so the slot at the end is offered as a target too.
    private var dragging: Bool { targetedLane != nil || slotTargeted || timelineTargeted }

    private var rulerHeight: CGFloat { typeSize.isAccessibilitySize ? 60 : Self.standardRulerHeight }
    private var duration: Double { mix.session.duration }
    private var aligned: Bool { labelWidth > 0 }

    /// The slot at the end of the lanes: offered for a second track, and as a target during a drag.
    private var showsSlot: Bool {
        (addTrack != nil && mix.session.tracks.count == 1) || (dropAudio != nil && (dragging || slotOffered))
    }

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
                laneRow(track, index: index, hasSolo: hasSolo)
            }
            if showsSlot {
                addLane(addTrack)
                    .transition(.opacity)
            }
        }
        .animation(MobileStudioMotion.quick, value: showsSlot)
        .dropDestination(for: URL.self) { urls, _ in
            dropAudio?(urls, nil) ?? false
        } isTargeted: { timelineTargeted = $0 }
        .task(id: dragging) {
            guard !dragging else {
                slotOffered = true
                return
            }
            try? await Task.sleep(for: .milliseconds(250))
            if !Task.isCancelled { slotOffered = false }
        }
        .overlay {
            GeometryReader { bounds in
                let width = bounds.size.width - labelWidth
                let x = labelWidth + CGFloat(position / duration) * width
                if duration > 0, width > 0 {
                    let needleX = min(bounds.size.width - 1, max(labelWidth, x))
                    // The needle tracks time without implicit animation; only its head answers play and
                    // pause, swelling slightly with a soft halo while the mix runs.
                    Circle().fill(StudioPalette.pink)
                        .frame(width: 7, height: 7)
                        .background {
                            Circle().fill(StudioPalette.pink.opacity(0.28))
                                .animation(MobileStudioMotion.quick) {
                                    $0.scaleEffect(mix.isPlaying ? 2.4 : 1).opacity(mix.isPlaying ? 1 : 0)
                                }
                        }
                        .animation(MobileMixMotion.select(reduceMotion)) {
                            $0.scaleEffect(mix.isPlaying && !reduceMotion ? 1.3 : 1)
                        }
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
        // Lanes added, removed, split or restored by undo open and close in place; the rest reflow.
        // Keyed on the lane order only, so the playhead's own movement is never animated.
        .animation(MobileMixMotion.layout(reduceMotion), value: mix.session.tracks.map(\.id))
        .environment(\.layoutDirection, .leftToRight)
    }

    private func laneRow(_ track: MixTrack, index: Int, hasSolo: Bool) -> some View {
        let targeted = targetedLane == track.id
        let tint = index.isMultiple(of: 2) ? StudioPalette.ink : StudioPalette.pink
        let line: AnyTransition = reduceMotion ? .opacity : .opacity.combined(with: .scale(scale: 0.3))
        return lane(track, tint: tint, active: !track.isMuted && (!hasSolo || track.isSolo))
            .overlay(alignment: .bottom) {
                // Where the dropped audio will land: directly below this lane. It draws out from the
                // middle as the drag arrives.
                ZStack {
                    if targeted {
                        Capsule()
                            .fill(StudioPalette.ink)
                            .frame(height: 3)
                            .transition(line)
                    }
                }
                .offset(y: Self.rowSpacing / 2 + 1.5)
                .animation(MobileStudioMotion.press, value: targeted)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
            }
            .dropDestination(for: URL.self) { urls, _ in
                dropAudio?(urls, track.id) ?? false
            } isTargeted: { isTargeted in
                if isTargeted { targetedLane = track.id } else if targetedLane == track.id { targetedLane = nil }
            }
            .id(track.id)
            .transition(MobileMixMotion.lane(reduceMotion))
    }

    private var ruler: some View {
        ZStack {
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
            .allowsHitTesting(false)
            .accessibilityHidden(true)
            // The ruler is the scrubber: its track sits on the needle's head, and VoiceOver adjusts it like a slider.
            StudioSlider("Playhead", value: Binding(get: { position }, set: { setPosition($0) }), in: 0...max(0.001, duration),
                         style: .time,
                         valueText: "\(Self.time(position, precise: true)) of \(Self.time(duration, precise: true))",
                         identifier: "mix-playhead", height: rulerHeight, trackInset: 7) { editing in
                if editing { beginScrub() } else { finishScrub() }
            }
        }
        .frame(height: rulerHeight)
    }

    /// The empty lane at the end. It imports from Files when tapped and takes dropped audio as a new last track.
    private func addLane(_ action: (() -> Void)?) -> some View {
        let shape = RoundedRectangle(cornerRadius: 10)
        let label = Label(dragging || slotOffered ? "Drop to add a track" : "Add another track", systemImage: "plus")
            .font(.subheadline.weight(.medium))
            .foregroundStyle(slotTargeted ? StudioPalette.ink : .secondary)
            .frame(maxWidth: .infinity, minHeight: max(waveformHeight, 44))
            .background {
                shape.fill(slotTargeted ? StudioPalette.ink.opacity(0.14) : .clear)
                shape.strokeBorder(slotTargeted ? StudioPalette.ink : StudioPalette.rule,
                                   style: StrokeStyle(lineWidth: slotTargeted ? 2 : 1, dash: slotTargeted ? [] : [5, 4]))
            }
            .contentShape(shape)
            .animation(MobileStudioMotion.press, value: slotTargeted)
        return Group {
            if let action {
                Button(action: action) { label }
                    .buttonStyle(.plain)
                    .contentShape(.hoverEffect, shape)
                    .hoverEffect(.highlight)
                    .accessibilityHint("Imports audio from Files")
                    .accessibilityIdentifier("mix-add-lane")
            } else {
                // Only shown during a drag, which VoiceOver does not use to add tracks.
                label.accessibilityHidden(true)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            dropAudio?(urls, nil) ?? false
        } isTargeted: { slotTargeted = $0 }
        .padding(.top, aligned ? 0 : Self.rowSpacing)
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
                    // Inset from the lane edge so the name never sits on the playhead at 0:00.
                    laneTitle(track, selected: selected)
                        .padding(.leading, 8)
                    waveform(track, tint: tint, active: active)
                        .overlay { outline(selected) }
                }
            }
        }
        .contentShape(.contextMenuPreview, RoundedRectangle(cornerRadius: 10))
        .contextMenu {
            MobileMixLaneMenu(mix: mix, track: track,
                              editTiming: editTiming.map { edit in { edit(track) } },
                              reimagine: reimagine.map { action in { action(track) } })
        }
        .contentShape(.hoverEffect, RoundedRectangle(cornerRadius: 10))
        .hoverEffect(.highlight)
    }

    private func outline(_ selected: Bool) -> some View {
        RoundedRectangle(cornerRadius: 10)
            .strokeBorder(selected ? StudioPalette.ink : StudioPalette.rule, lineWidth: selected ? 1.5 : 1)
            .animation(MobileMixMotion.select(reduceMotion), value: selected)
            .allowsHitTesting(false)
    }

    private func laneTitle(_ track: MixTrack, selected: Bool) -> some View {
        Button { select(track) } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(track.name)
                    .font(.headline)
                    .foregroundStyle(selected ? StudioPalette.ink : Color.primary)
                    .animation(MobileMixMotion.select(reduceMotion), value: selected)
                if aligned || track.isMuted || track.isSolo {
                    Text(status(track))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .contentTransition(.opacity)
                        .transition(.opacity)
                }
            }
            .animation(MobileStudioMotion.quick, value: status(track))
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
        let kind: MobileMixFlagStyle.Kind = state == \MixTrack.isMuted ? .mute : .solo
        return Button {
            mix.adjusting(false)
            mix.update(track.id) { $0[keyPath: state].toggle() }
        } label: {
            Image(systemName: kind.symbol(active: active))
                .contentTransition(reduceMotion ? .opacity : .symbolEffect(.replace))
                .foregroundStyle(active ? kind.tint : Color.secondary)
                .frame(width: 44, height: 44)
        }
        .buttonStyle(MobileMixFlagStyle(kind: kind, active: active, circular: true))
        .accessibilityLabel("\(title) \(track.name)")
        .accessibilityAddTraits(active ? .isSelected : [])
    }

    private func waveform(_ track: MixTrack, tint: Color, active: Bool) -> some View {
        GeometryReader { bounds in
            MobileMixWaveform(track: track, duration: duration, tint: tint, active: active)
                .equatable()
                .contentShape(Rectangle())
                .onTapGesture { select(track) }
                .simultaneousGesture(scrubGesture(width: bounds.size.width))
        }
        .frame(height: waveformHeight)
        .accessibilityHidden(true)
    }

    private func scrubGesture(width: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: 6)
            .onChanged { value in
                guard width > 0, abs(value.translation.width) >= abs(value.translation.height) else { return }
                beginScrub()
                setPosition(duration * min(1, max(0, value.location.x / width)))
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
            context.fill(Path(roundedRect: clip, cornerRadius: 6), with: .color(tint.opacity(0.18)))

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
            context.stroke(trace, with: .color(tint), style: StrokeStyle(lineWidth: 1.6, lineCap: .round))
        }
        // Muted or soloed out, the lane dims rather than switching off.
        .opacity(active ? 1 : 0.3)
        .animation(MobileStudioMotion.quick, value: active)
        .background(StudioPalette.panel, in: RoundedRectangle(cornerRadius: 10))
    }
}
