import SwiftUI

/// The card at the top of the Record room: an invitation before anything is recorded, the live recording while it
/// records, and the kept recording to listen to and trim afterwards.
struct RecordingCard: View {
    let room: RecordRoomViewModel
    let showInLibrary: (UUID) -> Void

    @Environment(\.openURL) private var openURL
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// Identifies the face the card shows, so faces cross-fade rather than snap.
    private var face: String {
        switch room.stage {
        case .empty: "empty"
        case .denied: "denied"
        case .recording: "recording"
        case .keeping: "keeping"
        case .keepFailed: "keep-failed"
        case .review: "review:" + (room.recording?.id.uuidString ?? "")
        }
    }

    var body: some View {
        ZStack(alignment: .topLeading) {
            switch room.stage {
            case .empty: empty
            case .denied(let message): denied(message)
            case .recording: RecordingLive(recorder: room.recorder, discard: room.discardRecording)
            case .keeping: keeping
            case .keepFailed(let message): keepFailed(message)
            case .review: review
            }
        }
        .id(face)
        .transition(.opacity)
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.rule, lineWidth: 1) }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: face)
    }

    // MARK: Faces

    private var empty: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Nothing recorded yet")
                .font(.system(size: 24, design: .serif).italic())
            Text("Press record or Space, then hum, sing or play. Each recording is kept in Library.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, minHeight: 72, alignment: .topLeading)
    }

    private func denied(_ message: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("The microphone is off")
                .font(.system(size: 24, design: .serif).italic())
            Text(message)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button("Open System Settings…") {
                if let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone") {
                    openURL(url)
                }
            }
            .buttonStyle(.studioSecondary)
            .fixedSize()
        }
        .frame(maxWidth: .infinity, minHeight: 72, alignment: .topLeading)
    }

    private var keeping: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Keeping your recording")
                .font(.system(size: 24, design: .serif).italic())
            ProgressView().controlSize(.small)
        }
        .frame(maxWidth: .infinity, minHeight: 72, alignment: .topLeading)
    }

    /// The recording is safe in its scratch file but not yet in Library: try again, or let it go to record anew.
    private func keepFailed(_ message: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("The recording isn’t in Library yet")
                .font(.system(size: 24, design: .serif).italic())
            Text(message)
                .foregroundStyle(StudioPalette.pink)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            HStack(spacing: 8) {
                Button("Try again", action: room.retryKeep)
                    .buttonStyle(.studioSecondary)
                Button("Discard", action: room.discardUnkept)
                    .buttonStyle(.plain)
                    .foregroundStyle(StudioPalette.ink)
                    .help("Throw this recording away and record again")
            }
            .fixedSize()
        }
        .frame(maxWidth: .infinity, minHeight: 72, alignment: .topLeading)
    }

    @ViewBuilder private var review: some View {
        if let recording = room.recording {
            let playing = room.loaded == .recording && room.isPlaying
            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .firstTextBaseline, spacing: 12) {
                    Text(recording.title)
                        .font(.system(size: 24, design: .serif).italic())
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 8)
                    Text("\(RecordRoomViewModel.when(recording.createdAt)) · \(RecordRoomViewModel.clock(recording.duration)) · kept in Library")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .layoutPriority(1)
                }
                Group {
                    if room.peaks.isEmpty {
                        Color.clear
                    } else {
                        TrimmableWaveform(peaks: room.peaks, duration: recording.duration, start: room.trimStart,
                                          end: room.trimEnd, playhead: room.loaded == .recording ? room.position : nil,
                                          trim: { room.setTrim(start: $0, end: $1) },
                                          seek: { seconds in room.seekRecording(to: seconds) })
                            .transition(.opacity)
                    }
                }
                .frame(height: 84)
                .animation(reduceMotion ? nil : StudioMotion.quick, value: room.peaks.isEmpty)
                HStack(spacing: 12) {
                    Button(action: room.toggleRecording) {
                        Image(systemName: playing ? "pause.fill" : "play.fill")
                            .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                            .font(.system(size: 14, weight: .bold))
                            .frame(width: 38, height: 38)
                            .contentShape(Circle())
                    }
                    .buttonStyle(TransportButtonStyle())
                    .accessibilityLabel(playing ? "Pause the recording" : "Play the recording")
                    .help(playing ? "Pause" : "Play the kept part")
                    // Time into the kept part, as the take card counts it.
                    Text(RecordRoomViewModel.clock(room.loaded == .recording ? max(0, room.position - room.trimStart) : 0))
                        .font(.system(size: 22, weight: .light).monospacedDigit())
                        .contentTransition(.numericText())
                        .accessibilityLabel("Position")
                    Text(room.keepsWhole ? "Drag the ends to trim" : "Drag the ends to trim · \(RecordRoomViewModel.clock(room.keptLength)) kept")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .contentTransition(.opacity)
                    Spacer(minLength: 8)
                    Button("Show in Library") { showInLibrary(recording.id) }
                        .buttonStyle(.studioSecondary)
                        .fixedSize()
                }
            }
        }
    }
}

/// The recording as it is made: a big clock, a rail to the limit and the waveform drawn as it comes in.
private struct RecordingLive: View {
    let recorder: ClipRecorder
    let discard: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    private static let bars = 64

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .center, spacing: 12) {
                RecordingDot()
                Text(RecordRoomViewModel.clock(recorder.elapsed))
                    .font(.system(size: 48, weight: .light).monospacedDigit())
                    .contentTransition(reduceMotion ? .identity : .numericText(value: recorder.elapsed))
                    .animation(reduceMotion ? nil : StudioMotion.quick, value: Int(recorder.elapsed))
                    .accessibilityLabel("Recorded")
                    .accessibilityValue("\(Int(recorder.elapsed)) seconds")
                Spacer()
                Button("Discard", action: discard)
                    .buttonStyle(.plain)
                    .foregroundStyle(StudioPalette.ink)
                    .help("Stop and throw this recording away")
            }
            rail
            waveform.frame(height: 64)
        }
    }

    private var share: Double { recorder.limit > 0 ? min(1, recorder.elapsed / recorder.limit) : 0 }

    private var rail: some View {
        VStack(spacing: 8) {
            GeometryReader { proxy in
                ZStack(alignment: .leading) {
                    Capsule().fill(Color(white: 0.15))
                    Capsule().fill(StudioPalette.pink).frame(width: max(6, proxy.size.width * share))
                }
            }
            .frame(height: 6)
            HStack {
                Text("0:00")
                Spacer()
                Text(RecordRoomViewModel.clock(recorder.limit / 2))
                Spacer()
                Text(RecordRoomViewModel.clock(recorder.limit))
            }
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
        }
        .animation(reduceMotion ? nil : StudioMotion.progress, value: share)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(Int(recorder.elapsed)) of \(Int(recorder.limit)) seconds recorded")
    }

    /// The whole limit laid across the card: bars fill in pink as the recording reaches them.
    private var waveform: some View {
        let filled = min(Self.bars, Int((share * Double(Self.bars)).rounded(.up)))
        let levels = ClipRecorder.envelope(recorder.levels, bins: max(1, filled))
        return Canvas { context, size in
            let pitch = size.width / CGFloat(Self.bars)
            let width = max(1, pitch * 0.55)
            for index in 0..<Self.bars {
                let live = index < filled && index < levels.count
                let height = live ? max(6, CGFloat(levels[index]) * size.height) : 4
                let rect = CGRect(x: CGFloat(index) * pitch + (pitch - width) / 2, y: (size.height - height) / 2,
                                  width: width, height: height)
                context.fill(Path(roundedRect: rect, cornerRadius: width / 2),
                             with: .color(live ? StudioPalette.pink : .white.opacity(0.2)))
            }
        }
        .accessibilityHidden(true)
    }
}

/// The pink dot that pulses while recording. Steady with Reduce Motion.
private struct RecordingDot: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        TimelineView(.animation(minimumInterval: 1.0 / 30, paused: reduceMotion)) { context in
            let phase = context.date.timeIntervalSinceReferenceDate * .pi / 0.6
            Circle()
                .fill(StudioPalette.pink)
                .frame(width: 12, height: 12)
                .opacity(reduceMotion ? 1 : 0.625 + 0.375 * cos(phase))
        }
        .frame(width: 12, height: 12)
        .accessibilityHidden(true)
    }
}
