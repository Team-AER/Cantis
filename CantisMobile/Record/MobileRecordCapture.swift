import SwiftUI

/// Ready and recording: the blank disc, the clock, the input and its level, and the record button. While recording,
/// the disc cuts its grooves from the rim inwards, the rail fills towards the limit and the waveform grows; Stop
/// keeps the recording and Discard throws it away.
struct MobileRecordCapture: View {
    let room: MobileRecordRoom
    /// The disc's width.
    let discWidth: CGFloat

    @Environment(\.openURL) private var openURL
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .largeTitle) private var readyClock: CGFloat = 44
    @ScaledMetric(relativeTo: .largeTitle) private var recordingClock: CGFloat = 56
    /// When the current recording began, for the turning label.
    @State private var began = Date.now

    private var recorder: ClipRecorder { room.recorder }
    private var recording: Bool { recorder.isRecording }

    var body: some View {
        VStack(spacing: recording ? 20 : 14) {
            disc
            clock
            if recording {
                recordingControls
                    .transition(reduceMotion ? .opacity : .opacity.combined(with: .offset(y: 10)))
            } else {
                readyControls
                    .transition(.opacity)
            }
        }
        .frame(maxWidth: .infinity)
        .animation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout, value: recording)
        .onChange(of: recording) { _, now in if now { began = .now } }
    }

    // MARK: Disc and clock

    private var disc: some View {
        let width = recording ? min(discWidth * 1.12, discWidth + 34) : discWidth
        return TimelineView(.animation(minimumInterval: 1 / 30, paused: !recording || reduceMotion)) { context in
            RecordDisc(progress: recorder.elapsed / room.recorder.limit, isCutting: recording,
                       seconds: recording ? context.date.timeIntervalSince(began) : 0)
        }
        .frame(width: width, height: width * 222 / 240)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Disc")
        .accessibilityValue(recording ? "Cutting, \(Int(recorder.elapsed)) of \(Int(recorder.limit)) seconds"
                            : "Blank, ready to record")
        .accessibilityIdentifier("record-disc")
    }

    private var clock: some View {
        HStack(spacing: 12) {
            if recording {
                Circle()
                    .fill(StudioPalette.pink)
                    .frame(width: 12, height: 12)
                    .phaseAnimator([1.0, 0.25]) { dot, opacity in
                        dot.opacity(reduceMotion ? 1 : opacity)
                    } animation: { _ in .easeInOut(duration: 0.6) }
                    .accessibilityHidden(true)
            }
            Text(MobileRecordRoom.clock(recorder.elapsed))
                .font(.system(size: recording ? recordingClock : readyClock, weight: .light).monospacedDigit())
                .contentTransition(reduceMotion ? .identity : .numericText(countsDown: false))
                .lineLimit(1)
                .minimumScaleFactor(0.6)
        }
        .animation(reduceMotion ? nil : MobileStudioMotion.quick, value: Int(recorder.elapsed))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(recording ? "Recording" : "Recorded")
        .accessibilityValue("\(Int(recorder.elapsed)) seconds")
    }

    // MARK: Ready

    private var readyControls: some View {
        VStack(spacing: 14) {
            caption
            if case .denied = recorder.phase {
                Button("Open Settings", systemImage: "gear") {
                    if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                }
                .buttonStyle(MobileStudioButtonStyle(.primary))
                .accessibilityHint("Allow the microphone for Cantis there.")
            } else if room.keepFailed && room.holdsUnkeptRecording && !room.keeping {
                // Library couldn't keep it: the recording waits here until the musician decides.
                HStack(spacing: 10) {
                    Button("Discard", role: .destructive) { room.discardRecording() }
                        .buttonStyle(MobileStudioButtonStyle(.secondary))
                        .accessibilityHint("Throws this recording away.")
                    Button("Try again") { Task { await room.keepFinished() } }
                        .buttonStyle(MobileStudioButtonStyle(.primary))
                        .accessibilityHint("Keeps the recording in Library.")
                        .accessibilityIdentifier("record-keep-again")
                }
            } else {
                inputRow
                MobileRecordButton(recording: false) {
                    Task { await room.startRecording() }
                }
                .disabled(!room.canRecord)
            }
        }
    }

    @ViewBuilder private var caption: some View {
        Group {
            if room.keeping {
                HStack(spacing: 8) {
                    ProgressView()
                    Text("Keeping it in Library…")
                }
                .foregroundStyle(.secondary)
            } else if case .denied(let words) = recorder.phase {
                Text(words).foregroundStyle(.secondary)
            } else if case .failed(let words) = recorder.phase {
                Text(words).foregroundStyle(StudioPalette.pink)
            } else if let message = room.message {
                Text(message).foregroundStyle(StudioPalette.pink)
            } else if room.studio.active != nil {
                Text("You can record again once the take is ready.").foregroundStyle(.secondary)
            } else {
                Text("Hum, sing or play. Up to \(Int(recorder.limit)) seconds.").foregroundStyle(.secondary)
            }
        }
        .font(.subheadline)
        .multilineTextAlignment(.center)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("record-caption")
    }

    private var inputRow: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) {
                inputMenu
                Spacer(minLength: 8)
                MobileRecordMeter(level: recorder.level)
            }
            VStack(spacing: 10) {
                inputMenu
                MobileRecordMeter(level: recorder.level)
            }
        }
    }

    private var inputMenu: some View {
        let name = recorder.currentInputName ?? "Microphone"
        return Menu {
            Button {
                recorder.select(nil)
            } label: {
                if recorder.selectedInput == nil { Label("Automatic", systemImage: "checkmark") } else { Text("Automatic") }
            }
            ForEach(recorder.inputs) { input in
                Button {
                    recorder.select(input)
                } label: {
                    if recorder.selectedInput == input { Label(input.name, systemImage: "checkmark") } else { Text(input.name) }
                }
            }
        } label: {
            HStack(spacing: 8) {
                Text(name).lineLimit(typeSize.isAccessibilitySize ? 2 : 1)
                Image(systemName: "chevron.down").font(.caption.weight(.semibold))
            }
            .font(.subheadline)
            .foregroundStyle(.white)
            .padding(.horizontal, 16)
            .frame(minHeight: 44)
            .background(.white.opacity(0.10), in: Capsule())
            .overlay { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
            .contentShape(Capsule())
            .contentShape(.hoverEffect, Capsule())
            .hoverEffect(.highlight)
        }
        .accessibilityLabel("Microphone")
        .accessibilityValue(name)
        .accessibilityIdentifier("record-input")
    }

    // MARK: Recording

    private var recordingControls: some View {
        VStack(spacing: 20) {
            MobileRecordRail(elapsed: recorder.elapsed, limit: recorder.limit, mark: MobileRecordRoom.shortSlot)
            MobileRecordLiveWave(levels: recorder.levels, level: recorder.level, limit: recorder.limit)
            ZStack {
                HStack {
                    Button("Discard", role: .destructive) { room.discardRecording() }
                        .buttonStyle(MobileStudioButtonStyle(.secondary))
                        .accessibilityHint("Throws this recording away.")
                        .accessibilityIdentifier("record-discard")
                    Spacer(minLength: 0)
                }
                MobileRecordButton(recording: true) { room.stopRecording() }
            }
            Text("Recording stops by itself at \(MobileRecordRoom.clock(recorder.limit)).")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Library's recordings under the record button, with how many takes each has made. A first visit shows nothing
/// here rather than empty rows.
struct MobileRecordEarlier: View {
    let room: MobileRecordRoom
    /// How many rows to show before "All".
    let shown: Int
    let showAll: () -> Void

    @State private var waveforms = MobileSleeveWaveforms()

    var body: some View {
        let recordings = room.earlier
        if !recordings.isEmpty {
            let counts = room.takeCounts
            VStack(alignment: .leading, spacing: 4) {
                HStack(alignment: .firstTextBaseline) {
                    Text("Earlier recordings")
                        .font(.system(.title3, design: .serif).italic())
                        .accessibilityAddTraits(.isHeader)
                    Spacer(minLength: 8)
                    if recordings.count > shown {
                        Button("All \(recordings.count)", action: showAll)
                            .font(.subheadline)
                            .foregroundStyle(StudioPalette.ink)
                            .frame(minHeight: 44)
                            .contentShape(Rectangle())
                            .buttonStyle(.plain)
                            .hoverEffect(.highlight)
                            .accessibilityLabel("All \(recordings.count) recordings")
                            .accessibilityHint("Opens them in Library.")
                    }
                }
                ForEach(recordings.prefix(shown)) { recording in
                    row(recording, takes: counts[recording.id] ?? 0)
                }
            }
        }
    }

    private func row(_ recording: MobilePersonalRecording, takes: Int) -> some View {
        let details = Self.details(recording, takes: takes)
        return Button { room.open(recording) } label: {
            HStack(spacing: 12) {
                MobileRecordSleeve(recording: recording, audio: room.studio.libraryStore.recordingURL(recording),
                                   cache: room.studio.libraryStore.waveformCacheURL(recording), waveforms: waveforms)
                    .frame(width: 44, height: 44)
                VStack(alignment: .leading, spacing: 2) {
                    Text(recording.title).font(.headline).lineLimit(2)
                    Text(details).font(.footnote).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity, minHeight: 60, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(MobileJacketButtonStyle())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(recording.title), \(details)")
        .accessibilityHint("Opens it to trim and reimagine.")
        .accessibilityIdentifier("record-earlier-\(recording.id.uuidString)")
    }

    static func details(_ recording: MobilePersonalRecording, takes: Int, now: Date = .now) -> String {
        var parts = [MobileRecordSleeve.when(recording.createdAt, now: now), MobileRecordRoom.clock(recording.duration)]
        if takes > 0 { parts.append(takes == 1 ? "1 take" : "\(takes) takes") }
        return parts.joined(separator: " · ")
    }
}

/// A recording's printed sleeve: its own waveform on paper once read, the shared print until then.
struct MobileRecordSleeve: View {
    let recording: MobilePersonalRecording
    let audio: URL
    let cache: URL
    let waveforms: MobileSleeveWaveforms

    @State private var peaks: [Float]?

    var body: some View {
        GeometryReader { geometry in
            let side = min(geometry.size.width, geometry.size.height)
            if let peaks = peaks ?? waveforms.cached(audio), !peaks.isEmpty {
                MobileSleeveWaveform(peaks: peaks, progress: nil, cornerRadius: side * 0.055)
            } else {
                RecordSleeve(name: recording.title, tags: [], lifted: false)
            }
        }
        .accessibilityHidden(true)
        .task(id: audio) {
            guard peaks == nil, waveforms.cached(audio) == nil else { return }
            peaks = await waveforms.peaks(for: audio, cache: cache)
        }
    }

    /// "Today, 9:14 PM", "Yesterday, 8:02 AM", or the date further back.
    static func when(_ date: Date, now: Date = .now, calendar: Calendar = .current) -> String {
        let time = date.formatted(date: .omitted, time: .shortened)
        if calendar.isDate(date, inSameDayAs: now) { return "Today, \(time)" }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now), calendar.isDate(date, inSameDayAs: yesterday) {
            return "Yesterday, \(time)"
        }
        return date.formatted(.dateTime.month(.abbreviated).day())
    }
}
