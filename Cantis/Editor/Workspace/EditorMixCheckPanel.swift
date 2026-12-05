import SwiftUI

struct EditorMixCheckPanel: View {
    let model: MusicEditorViewModel
    let selectedID: UUID?
    let position: Double
    let showTimeline: () -> Void
    let close: () -> Void

    @State private var analysis: Analysis = .working
    @State private var expanded: Kind?
    @State private var playing: Take?
    @State private var inMono = true
    @State private var applied: MixSession?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private enum Analysis {
        case working, finished(MixSession, MixCheck.Report), unavailable
    }

    private enum Kind: Equatable {
        case headroom, mono, tone
    }

    private enum Take: Equatable {
        case original, suggested
    }

    private struct Finding {
        let kind: Kind
        let title: String
        let position: Double
        let description: String
        let fix: MixCheck.Fix?
    }

    var body: some View {
        let snapshot = model.session
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Label("Mix check", systemImage: "waveform.path")
                    .font(.headline).accessibilityAddTraits(.isHeader)
                Spacer()
                Button(action: close) {
                    Image(systemName: "xmark").font(.caption.weight(.semibold)).padding(4)
                }
                .buttonStyle(.plain).foregroundStyle(.secondary)
                .help("Close Mix check").accessibilityLabel("Close Mix check")
            }
            if applied == snapshot {
                HStack {
                    Label("Mix change applied", systemImage: "checkmark.circle")
                    Spacer()
                    Button("Undo") { model.undo(); applied = nil }
                        .buttonStyle(.link).disabled(!model.canUndo || model.busy)
                        .accessibilityLabel("Undo mix change")
                }
                .font(.callout)
            }
            switch analysis {
            case .finished(let checked, let report) where checked == snapshot:
                findings(report, in: checked)
            case .unavailable:
                Text("Cantis couldn’t read the audio for this mix.").foregroundStyle(.secondary)
            default:
                ProgressView("Checking the mix…").controlSize(.small)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.rule) }
        .task(id: snapshot) {
            analysis = .working
            do {
                // Let continuous fader and timeline edits settle before rescanning.
                try await Task.sleep(for: .milliseconds(220))
                guard !snapshot.tracks.isEmpty else { return }
                let report = try await model.checkMix(snapshot, selectedID: selectedID, near: position)
                guard !Task.isCancelled, model.session == snapshot else { return }
                analysis = .finished(snapshot, report)
                if expanded == nil {
                    if report.headroom != nil { expanded = .headroom }
                    else if report.monoLoss != nil { expanded = .mono }
                    else if report.tones?.friction != nil { expanded = .tone }
                }
            } catch {
                if !Task.isCancelled { analysis = .unavailable }
            }
        }
    }

    @ViewBuilder private func findings(_ report: MixCheck.Report, in snapshot: MixSession) -> some View {
        if !report.hasAudibleSignal {
            Text("There’s no audible audio to check in this mix.").foregroundStyle(.secondary)
        } else {
            if report.headroom == nil, report.monoLoss == nil, report.tones?.friction == nil {
                Label("No strong mix issues found in this pass.", systemImage: "checkmark.circle")
                    .foregroundStyle(.secondary)
            }
            if let peak = report.headroom {
                let gain = peak.attenuationDB.formatted(.number.precision(.fractionLength(1...2)))
                row(Finding(kind: .headroom, title: "Export headroom", position: peak.position,
                            description: "WAV export will lower this mix by \(gain) dB.", fix: peak.fix), in: snapshot)
            }
            if let mono = report.monoLoss {
                row(Finding(kind: .mono, title: "Audio drops in mono", position: mono.lowerBound,
                            description: "The left and right channels partly cancel on a single speaker.",
                            fix: report.monoFix), in: snapshot)
            }
            if let tones = report.tones {
                if let friction = tones.friction {
                    let backing = tones.accompaniment.map { "“\($0)”" } ?? "the other layers"
                    row(Finding(kind: .tone, title: "Possible tonal friction", position: friction.lowerBound,
                                description: "“\(tones.track)” and \(backing) may beat against each other here.",
                                fix: tones.fix), in: snapshot)
                }
                Text("Tone overlap checked from \(Self.time(tones.checked.lowerBound)) to \(Self.time(tones.checked.upperBound)) for “\(tones.track)”.")
                    .font(.caption).foregroundStyle(.secondary)
            } else {
                Text("Select an overlapping track and run Mix check to look for tonal friction.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
    }

    private func row(_ finding: Finding, in snapshot: MixSession) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack(spacing: 10) {
                Button {
                    model.endMixAudition()
                    expanded = expanded == finding.kind ? nil : finding.kind
                    inMono = true
                } label: {
                    HStack(spacing: 6) {
                        Image(systemName: expanded == finding.kind ? "chevron.down" : "chevron.right")
                            .font(.caption2.weight(.semibold)).foregroundStyle(.secondary)
                        Text(finding.title).font(.callout.weight(.semibold))
                    }
                }
                .buttonStyle(.plain)
                .help(expanded == finding.kind ? "Hide listening controls" : "Show listening controls")
                .accessibilityValue(expanded == finding.kind ? "Expanded" : "Collapsed")
                Spacer(minLength: 4)
                Button {
                    if model.jumpToMixFinding(at: finding.position, trackID: finding.fix?.trackID, in: snapshot) {
                        showTimeline()
                        expanded = finding.kind
                    }
                } label: {
                    Label("Go to \(Self.time(finding.position))", systemImage: "scope").monospacedDigit()
                }
                .buttonStyle(.bordered).controlSize(.small)
            }
            if expanded == finding.kind {
                Text(finding.description)
                    .font(.callout).foregroundStyle(.secondary)
                comparison(finding, in: snapshot)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioPalette.backdrop, in: .rect(cornerRadius: 8))
        .disabled(model.busy)
    }

    private func comparison(_ finding: Finding, in snapshot: MixSession) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            if let fix = finding.fix {
                Text(detail(for: fix, in: snapshot)).font(.callout)
            } else {
                Text("Listen in stereo and mono. Cantis didn’t find a clear polarity fix here.").font(.callout)
            }
            if finding.kind == .mono {
                Picker("Listen in", selection: $inMono) {
                    Text("Stereo").tag(false)
                    Text("Mono").tag(true)
                }
                .pickerStyle(.segmented).labelsHidden().fixedSize()
                .accessibilityLabel("Preview in stereo or mono")
                .onChange(of: inMono) { _, _ in
                    if model.playback.isAuditioning, let playing { listen(playing, to: finding, in: snapshot) }
                }
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) {
                    auditionButtons(finding, in: snapshot)
                    applyButton(finding, in: snapshot)
                }
                VStack(alignment: .leading, spacing: 8) {
                    auditionButtons(finding, in: snapshot)
                    applyButton(finding, in: snapshot)
                }
            }
        }
    }

    private func auditionButtons(_ finding: Finding, in snapshot: MixSession) -> some View {
        HStack(spacing: 6) {
            auditionButton(.original, finding: finding, in: snapshot)
            if finding.fix != nil { auditionButton(.suggested, finding: finding, in: snapshot) }
            if model.playback.isAuditioning {
                Button("Stop preview", systemImage: "stop.fill") { model.endMixAudition() }
                    .labelStyle(.iconOnly).help("Stop preview")
                    .buttonStyle(.borderless).controlSize(.small)
            }
        }.fixedSize()
    }

    private func auditionButton(_ take: Take, finding: Finding, in snapshot: MixSession) -> some View {
        let active = model.playback.isAuditioning && playing == take
        let title = take == .suggested ? "B · Suggested" : (finding.fix == nil ? "Listen" : "A · Original")
        return Button(title, systemImage: active ? "speaker.wave.2.fill" : "play.fill") {
            listen(take, to: finding, in: snapshot)
        }
        .buttonStyle(.bordered).controlSize(.small)
        .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
        .tint(active ? StudioPalette.ink : nil)
        .accessibilityValue(active ? "Playing" : "")
        .help("Play this version of the same passage")
    }

    @ViewBuilder private func applyButton(_ finding: Finding, in snapshot: MixSession) -> some View {
        if let fix = finding.fix {
            Button("Apply fix") {
                guard model.applyMixFix(fix, to: snapshot) else { return }
                applied = model.session
                model.jumpToMixFinding(at: finding.position, trackID: fix.trackID, in: model.session)
                showTimeline()
            }
            .buttonStyle(.borderedProminent).controlSize(.small)
        }
    }

    private func listen(_ take: Take, to finding: Finding, in snapshot: MixSession) {
        if model.auditionMix(at: finding.position, in: snapshot, fix: take == .suggested ? finding.fix : nil,
                             inMono: finding.kind == .mono && inMono) {
            playing = take
        }
    }

    private func detail(for fix: MixCheck.Fix, in snapshot: MixSession) -> String {
        let track = snapshot.tracks.first { $0.id == fix.trackID }
        let name = track?.name ?? "this track"
        switch fix {
        case .lowerMix(let gain):
            return "Lower all track faders by \(gain.formatted()) dB to give the mix more headroom."
        case .lowerTrack(_, let gain):
            return "Lower the “\(name)” fader by \(gain.formatted()) dB to soften the overlap."
        case .reversePolarity:
            let target = track?.channelCount == 2 ? "the right channel of “\(name)”" : "“\(name)”"
            let action = track?.isPolarityInverted == true ? "Restore polarity on" : "Reverse polarity on"
            return "\(action) \(target) for the whole clip. This improved mono level in the flagged passage."
        }
    }

    static func time(_ position: Double) -> String {
        Duration.seconds(position).formatted(.time(pattern: .minuteSecond(padMinuteToLength: 1, fractionalSecondsLength: 1)))
    }
}
