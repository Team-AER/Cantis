import SwiftUI

/// The input level beside the microphone picker: a short row of bars that light in the studio's ink as the
/// microphone hears more. It moves only while the room listens, so a still meter means the input is closed.
struct MobileRecordMeter: View {
    /// 0…1 on the recorder's decibel scale.
    let level: Float
    var bars = 14

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var lit: Int { Int((Double(level) * Double(bars)).rounded(.up)) }

    var body: some View {
        HStack(alignment: .center, spacing: 3) {
            ForEach(0..<bars, id: \.self) { index in
                Capsule()
                    .fill(index < lit ? StudioPalette.ink : Color.white.opacity(0.25))
                    .frame(width: 3, height: 5 + 17 * CGFloat(index) / CGFloat(max(1, bars - 1)))
            }
        }
        .frame(height: 28)
        .animation(reduceMotion ? nil : .easeOut(duration: 0.12), value: lit)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Input level")
        .accessibilityValue(Double(level).formatted(.percent.precision(.fractionLength(0))))
        .accessibilityIdentifier("record-level")
    }
}

/// The recording's waveform as it is cut: one bar for each stretch of the recording limit, pink where sound has
/// been recorded and a faint stub where the rest of the limit waits. The newest bar follows the input as it moves.
struct MobileRecordLiveWave: View {
    /// Levels since recording began, `ClipRecorder.levelsPerSecond` a second.
    let levels: [Float]
    /// The input level now, for the newest bar.
    let level: Float
    let limit: TimeInterval

    var body: some View {
        Canvas { context, size in
            let pitch: CGFloat = 7
            let count = max(8, Int(size.width / pitch))
            let width = size.width / CGFloat(count)
            let perBar = Double(ClipRecorder.levelsPerSecond) * limit / Double(count)
            let recorded = Int((Double(levels.count) / perBar).rounded(.up))
            for index in 0..<count {
                let x = (CGFloat(index) + 0.5) * width
                let bar = min(4, width * 0.6)
                let height: CGFloat
                let color: Color
                if index < recorded {
                    let start = Int(Double(index) * perBar)
                    let end = min(levels.count, max(start + 1, Int(Double(index + 1) * perBar)))
                    var value = start < end ? (levels[start..<end].max() ?? 0) : 0
                    if index == recorded - 1 { value = max(value, level) }
                    height = 10 + Self.height(value) * (size.height - 12)
                    color = StudioPalette.pink
                } else {
                    height = 4
                    color = .white.opacity(0.2)
                }
                let rect = CGRect(x: x - bar / 2, y: (size.height - height) / 2, width: bar, height: height)
                context.fill(Path(roundedRect: rect, cornerRadius: bar / 2), with: .color(color))
            }
        }
        .frame(height: 64)
        .accessibilityHidden(true)
    }

    /// A level drawn as a bar's share of its height. Levels run on a decibel scale, which crowds a voice near the
    /// top; the curve spreads the loud end so phrases and breaths read as shapes.
    static func height(_ level: Float) -> CGFloat {
        CGFloat(pow(min(1, max(0, level)), 2.2))
    }
}

/// How far the recording has got towards its limit, with a mark where a take moves to the longer slot.
struct MobileRecordRail: View {
    let elapsed: TimeInterval
    let limit: TimeInterval
    let mark: TimeInterval

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        VStack(spacing: 10) {
            GeometryReader { geometry in
                let width = geometry.size.width
                ZStack(alignment: .leading) {
                    Capsule().fill(Color(white: 0.15))
                    Capsule().fill(StudioPalette.pink)
                        .frame(width: max(6, width * min(1, elapsed / limit)))
                    Rectangle().fill(.white)
                        .frame(width: 2, height: 16)
                        .offset(x: width * mark / limit - 1)
                }
                .frame(height: 6)
                .frame(maxHeight: .infinity)
            }
            .frame(height: 16)
            .animation(reduceMotion ? nil : .linear(duration: 0.1), value: elapsed)
            HStack {
                Text(MobileRecordRoom.clock(0))
                Spacer()
                Text(MobileRecordRoom.clock(mark))
                Spacer()
                Text(MobileRecordRoom.clock(limit))
            }
            .font(.footnote.monospacedDigit())
            .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Recorded")
        .accessibilityValue("\(Int(elapsed)) of \(Int(limit)) seconds")
    }
}

/// The big round button that starts and stops a recording: a pink dot that breathes while it waits, and becomes
/// a square while recording. Reduce Motion keeps it still and swaps the shape without the morph.
struct MobileRecordButton: View {
    let recording: Bool
    let action: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle().strokeBorder(.white.opacity(0.85), lineWidth: 3)
                RoundedRectangle(cornerRadius: recording ? 7 : 30, style: .continuous)
                    .fill(StudioPalette.pink)
                    .frame(width: recording ? 30 : 60, height: recording ? 30 : 60)
                    .phaseAnimator([false, true]) { dot, swell in
                        dot.scaleEffect(swell && !recording && !reduceMotion && isEnabled ? 1.06 : 1)
                    } animation: { _ in .easeInOut(duration: 1.2) }
            }
            .frame(width: 78, height: 78)
            .contentShape(Circle())
        }
        .buttonStyle(MobileRecordPressStyle())
        .animation(reduceMotion ? MobileStudioMotion.fade : .spring(response: 0.42, dampingFraction: 0.68), value: recording)
        .opacity(isEnabled ? 1 : 0.45)
        .accessibilityLabel(recording ? "Stop recording" : "Start recording")
        .accessibilityIdentifier("record-button")
    }
}

/// A round control that gives a little under a finger.
struct MobileRecordPressStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.94 : 1)
            .animation(reduceMotion ? nil : MobileStudioMotion.press, value: configuration.isPressed)
            .hoverEffect(.highlight)
    }
}

/// A recording or a take drawn as bars across the card, the played share in `played` and the rest in paper. A tap
/// along it moves the playback there.
struct MobileRecordListenWave: View {
    let peaks: [Float]
    /// 0…1, or nil when nothing is loaded.
    let progress: Double?
    let played: Color
    let seek: (Double) -> Void

    var body: some View {
        GeometryReader { geometry in
            Canvas { context, size in
                let count = max(1, min(peaks.count, Int(size.width / 5)))
                let pitch = size.width / CGFloat(count)
                for index in 0..<count {
                    let start = index * peaks.count / count
                    let end = max(start + 1, (index + 1) * peaks.count / count)
                    let value = peaks.isEmpty ? 0 : CGFloat(peaks[start..<min(end, peaks.count)].max() ?? 0)
                    let height = 6 + value * (size.height - 8)
                    let bar = max(1.5, pitch - 2)
                    let rect = CGRect(x: CGFloat(index) * pitch + (pitch - bar) / 2, y: (size.height - height) / 2,
                                      width: bar, height: height)
                    let done = (progress ?? 0) > (Double(index) + 0.5) / Double(count)
                    context.fill(Path(roundedRect: rect, cornerRadius: bar / 2),
                                 with: .color(done ? played : StudioPalette.paper.opacity(peaks.isEmpty ? 0.2 : 1)))
                }
            }
            .contentShape(Rectangle())
            .onTapGesture { location in
                seek(min(1, max(0, location.x / max(1, geometry.size.width))))
            }
        }
        .frame(height: 56)
    }
}
