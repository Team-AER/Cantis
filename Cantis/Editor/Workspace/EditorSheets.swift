import SwiftUI

struct EditorRenameSheet: View {
    @State private var title: String
    @Environment(\.dismiss) private var dismiss
    let target: String
    let save: (String) -> Void

    init(title: String, target: String = "mix", save: @escaping (String) -> Void) {
        _title = State(initialValue: title)
        self.save = save
        self.target = target
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Rename " + target).font(.title2.bold())
            TextField(target.capitalized + " name", text: $title).textFieldStyle(.roundedBorder)
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Save") { save(title); dismiss() }.keyboardShortcut(.defaultAction)
                    .disabled(title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }.padding(24).frame(width: 355)
    }
}

struct EditorTimingSheet: View {
    let track: MixTrack
    let references: [MixTrack]
    let analyze: (UUID, Double, Double, Double) async throws -> RhythmAlignment.Hint?
    let matchBPM: (Double, Double, RhythmAlignment.Hint) -> Bool
    let apply: (Double, Double, Double) -> Bool
    @Environment(\.dismiss) private var dismiss
    @State private var start: String
    @State private var end: String
    @State private var offset: String
    @State private var referenceID: UUID?
    @State private var request: TimingRequest?
    @State private var analysis: Analysis = .idle

    init(track: MixTrack, references: [MixTrack],
         analyze: @escaping (UUID, Double, Double, Double) async throws -> RhythmAlignment.Hint?,
         matchBPM: @escaping (Double, Double, RhythmAlignment.Hint) -> Bool,
         apply: @escaping (Double, Double, Double) -> Bool) {
        self.track = track
        self.references = references
        self.analyze = analyze
        self.matchBPM = matchBPM
        self.apply = apply
        _start = State(initialValue: Self.decimal(track.trimStart))
        _end = State(initialValue: Self.decimal(track.trimEnd))
        _offset = State(initialValue: Self.decimal(track.offset))
        _referenceID = State(initialValue: (references.first { !$0.isMuted } ?? references.first)?.id)
    }

    private struct TimingRequest: Equatable {
        let referenceID: UUID
        let start: Double
        let end: Double
        let position: Double
    }

    private enum Analysis {
        case idle, working, ready(RhythmAlignment.Hint?), unavailable
    }

    private static func decimal(_ value: Double) -> String {
        value.formatted(.number.grouping(.never).precision(.fractionLength(0...9)))
    }

    private func number(_ value: String) -> Double? { try? Double(value, format: .number, lenient: false) }

    private var parsed: (Double, Double, Double)? {
        guard let start = number(start), let end = number(end), let position = number(offset),
              start.isFinite, end.isFinite, position.isFinite,
              start >= 0, end > start, end <= track.sourceDuration + 0.000_001, position >= 0 else { return nil }
        return (start, min(track.sourceDuration, end), position)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Trim & position").font(.title2.bold())
            Text(track.name).foregroundStyle(.secondary).lineLimit(2)
            Grid(alignment: .leading, horizontalSpacing: 18, verticalSpacing: 10) {
                row("Source start", text: $start)
                row("Source end", text: $end)
                row("Timeline position", text: $offset)
            }
            Text("Source length \(Self.decimal(track.sourceDuration)) seconds. Trimming keeps the original recording.")
                .font(.caption).foregroundStyle(.secondary)
            if parsed == nil {
                Text("Enter a valid source range and a timeline position of zero or later.")
                    .font(.callout).foregroundStyle(.orange)
            }
            if !references.isEmpty { rhythmControls }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Apply") {
                    if let (start, end, position) = parsed, apply(start, end, position) { dismiss() }
                }.keyboardShortcut(.defaultAction).disabled(parsed == nil)
            }
        }
        .padding(24)
        .frame(width: 415)
        .onChange(of: [start, end, offset]) { resetAnalysis() }
        .onChange(of: referenceID) { resetAnalysis() }
        .task(id: request) {
            guard let request else { return }
            do {
                let result = try await analyze(request.referenceID, request.start, request.end, request.position)
                guard !Task.isCancelled else { return }
                analysis = .ready(result)
            } catch is CancellationError {
                return
            } catch {
                if !Task.isCancelled { analysis = .unavailable }
            }
        }
    }

    private var rhythmControls: some View {
        DisclosureGroup("Timing hint") {
            VStack(alignment: .leading, spacing: 8) {
                Picker("Reference track", selection: $referenceID) {
                    ForEach(references) { reference in
                        Text(reference.name).tag(Optional(reference.id))
                    }
                }
                Text("Compare up to 30 seconds of rhythm near this clip’s start.")
                    .font(.caption).foregroundStyle(.secondary)
                Button("Compare timing") {
                    guard let (start, end, offset) = parsed, let referenceID else { return }
                    let comparison = TimingRequest(referenceID: referenceID, start: start, end: end, position: offset)
                    analysis = .working
                    request = comparison
                }
                .disabled(parsed == nil || referenceID == nil || request != nil)
                .accessibilityIdentifier("editor-compare-timing")
                timingResult
            }.padding(.top, 8)
        }
    }

    @ViewBuilder private var timingResult: some View {
        switch analysis {
        case .idle:
            EmptyView()
        case .working:
            ProgressView("Finding the pulse…").controlSize(.small)
        case .ready(nil):
            Text("Try two passages with a clearer pulse.").foregroundStyle(.secondary)
        case .unavailable:
            Text("Cantis couldn’t read one of these recordings.").foregroundStyle(.secondary)
        case .ready(.some(let hint)):
            Text("Clip: **\(Int(hint.clipBPM.rounded())) BPM**  ·  Reference: **\(Int(hint.referenceBPM.rounded())) BPM**")
                .font(.callout)
            if let position = hint.position {
                if abs(position - (number(offset) ?? position)) < 0.012 {
                    Label("The beats are already close.", systemImage: "checkmark.circle")
                } else {
                    Button("Use position \(Self.decimal(position)) s") { offset = Self.decimal(position) }
                        .accessibilityIdentifier("editor-use-timing-hint")
                }
            } else {
                Text("Use these beat matches to follow timing changes within the reference.")
                let anchors = hint.anchors
                ForEach([0, anchors.count / 2, anchors.count - 1], id: \.self) { index in
                    let anchor = anchors[index]
                    Text("Source \(Self.shortTime(anchor.source)) s → timeline \(Self.shortTime(anchor.target)) s")
                        .font(.caption.monospacedDigit())
                }
            }
            let rate = 1 / hint.stretch
            if abs(rate - 1) >= 0.015 {
                Button("Match BPM") {
                    if let (start, end, _) = parsed, matchBPM(start, end, hint) { dismiss() }
                }
                .help("Change the selected clip’s tempo while keeping its pitch. Undo restores the previous edit.")
                .accessibilityIdentifier("editor-match-bpm")
                Text("Render at about \(Int((100 * rate).rounded()))% speed, with pitch preserved.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func resetAnalysis() {
        request = nil
        analysis = .idle
    }

    private static func shortTime(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(2)))
    }

    private func row(_ title: String, text: Binding<String>) -> some View {
        GridRow {
            Text(title)
            HStack(spacing: 5) {
                TextField(title, text: text).textFieldStyle(.roundedBorder)
                    .frame(width: 100).accessibilityLabel(title + " in seconds")
                Text("s").foregroundStyle(.secondary).accessibilityHidden(true)
            }
        }
    }
}

struct EditorSeparationSheet: View {
    let track: MixTrack
    let modelAvailable: Bool
    let modelBusy: Bool
    let splitChannels: () -> Void
    let separate: (StemSeparationMethod) -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var choice = Choice.tonal

    private enum Choice { case channels, tonal, instrument }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text("Separate track").font(.title2.bold())
            Text(track.name).foregroundStyle(.secondary).lineLimit(2)
            Picker("Separation", selection: $choice) {
                Text("Tonal & transient sounds").tag(Choice.tonal)
                if track.channelCount == 2 { Text("Left & right channels").tag(Choice.channels) }
                Text("Vocals, drums, bass & other").tag(Choice.instrument)
            }
            .labelsHidden().pickerStyle(.radioGroup).accessibilityLabel("Separation method")
            switch choice {
            case .channels:
                Text("Create two mono tracks for the original left and right audio. Each has its own fader.")
                    .font(.callout).foregroundStyle(.secondary)
            case .tonal:
                Text("Create a track for sustained sounds and another for short attacks, such as drum hits.")
                    .font(.callout).foregroundStyle(.secondary)
            case .instrument:
                Text(instrumentDetail).font(.callout).foregroundStyle(.secondary)
            }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button(choice == .instrument && !modelAvailable && MusicStemSeparator.supportsInstruments ? "Download & separate" : "Separate") {
                    dismiss()
                    switch choice {
                    case .channels: splitChannels()
                    case .tonal: separate(.harmonicPercussive)
                    case .instrument: separate(.instruments)
                    }
                }
                .disabled(choice == .instrument && (!MusicStemSeparator.supportsInstruments || modelBusy))
                .keyboardShortcut(.defaultAction)
                .accessibilityIdentifier("editor-confirm-separation")
            }
        }.padding(24).frame(width: 408)
    }

    private var instrumentDetail: String {
        if !MusicStemSeparator.supportsInstruments { return "Instrument separation requires macOS 27 or later." }
        if modelBusy { return "Finish the current model operation before separating instruments." }
        if !modelAvailable { return "Download the 168 MB separation model once. Your audio is processed on this Mac." }
        return "Create four editable tracks for vocals, drums, bass and everything else. Separation runs on this Mac."
    }
}
