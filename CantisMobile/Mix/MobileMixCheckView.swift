import SwiftUI

struct MobileMixCheckRequest: Identifiable {
    let id = UUID()
    let selectedID: UUID?
    let position: Double
}

struct MobileMixCheckView: View {
    let mix: MobileMixStudio
    let request: MobileMixCheckRequest
    let showTimeline: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var checked: MixSession?
    @State private var report: MixCheck.Report?
    @State private var error: String?
    @State private var applied: MixSession?

    var body: some View {
        let snapshot = mix.session
        NavigationStack {
            Form {
                if applied == snapshot {
                    Section {
                        Label("Mix change applied", systemImage: "checkmark.circle")
                        Button("Undo mix change") {
                            mix.undo()
                            applied = nil
                        }
                        .disabled(!mix.canUndo || mix.busy)
                    }
                }

                if mix.playback.isAuditioning {
                    Button("Stop preview", systemImage: "stop.fill") { mix.stop() }
                }

                if let report, checked == snapshot {
                    findings(report, in: snapshot)
                } else if let error {
                    Label(error, systemImage: "exclamationmark.circle")
                } else {
                    ProgressView("Checking the mix…")
                }
            }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .scrollContentBackground(.hidden)
            .background(StudioPalette.backdrop)
            .navigationTitle("Mix check")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Done") { dismiss() } }
            }
        }
        .onDisappear { if mix.playback.isAuditioning { mix.stop() } }
        .task(id: snapshot) {
            checked = nil
            error = nil
            do {
                if snapshot.tracks.isEmpty { throw MixAudioError.emptyMix }
                let scanned = try await mix.checkMix(snapshot, selectedID: request.selectedID, near: request.position)
                try Task.checkCancellation()
                report = scanned
                checked = snapshot
            } catch is CancellationError {
                if !Task.isCancelled { self.error = "Finish the current operation, then reopen Mix check." }
            } catch {
                self.error = error.localizedDescription
            }
        }
    }

    @ViewBuilder private func findings(_ report: MixCheck.Report, in snapshot: MixSession) -> some View {
        if !report.hasAudibleSignal {
            Text("There’s no audible audio to check in this mix.")
                .foregroundStyle(.secondary)
        } else {
            if report.headroom == nil, report.monoLoss == nil, report.tones?.friction == nil {
                Label("No strong mix issues found in this pass", systemImage: "checkmark.circle")
            }
            if let headroom = report.headroom {
                let attenuation = headroom.attenuationDB.formatted(.number.precision(.fractionLength(1...2)))
                finding("Export headroom", message: "WAV export will lower this mix by \(attenuation) dB.",
                        at: headroom.position, fix: headroom.fix, in: snapshot)
            }
            if let monoLoss = report.monoLoss {
                finding("Audio drops in mono", message: "Some of the left and right signals cancel when played on one speaker.",
                        at: monoLoss.lowerBound, fix: report.monoFix, in: snapshot, inMono: true)
            }
            if let tones = report.tones {
                if let friction = tones.friction {
                    let accompaniment = tones.accompaniment.map { "“\($0)”" } ?? "the other layers"
                    finding("Possible tonal friction", message: "“\(tones.track)” and \(accompaniment) may beat against each other here.",
                            at: friction.lowerBound, fix: tones.fix, in: snapshot)
                }
                Text("Checked the overlap for “\(tones.track)” from \(time(tones.checked.lowerBound)) to \(time(tones.checked.upperBound)).")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            } else {
                Text("Select an audible track that overlaps another track to check its tonal balance.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
    }

    private func finding(_ title: String, message: String, at position: Double, fix: MixCheck.Fix?,
                         in snapshot: MixSession, inMono: Bool = false) -> some View {
        Section(title) {
            Text(message)
            Button(inMono ? "Listen in mono" : "Listen to passage", systemImage: "play.fill") {
                mix.previewFinding(at: position, in: snapshot, inMono: inMono)
            }
            if inMono {
                Button("Listen in stereo", systemImage: "play.fill") {
                    mix.previewFinding(at: position, in: snapshot)
                }
            }
            if let fix {
                Button(inMono ? "Preview fix in mono" : "Preview suggested change", systemImage: "play.fill") {
                    mix.previewFinding(at: position, in: snapshot, fix: fix, inMono: inMono)
                }
                Button(fixLabel(fix, in: snapshot)) {
                    if mix.applyMixFix(fix, to: snapshot) { applied = mix.session }
                }
                .buttonStyle(MobileStudioButtonStyle(.primary))
            }
            Button("Go to \(time(position))", systemImage: "scope") {
                mix.jumpToFinding(at: position, trackID: fix?.trackID, in: snapshot)
                showTimeline()
                dismiss()
            }
        }
        .disabled(mix.busy)
    }

    private func fixLabel(_ fix: MixCheck.Fix, in snapshot: MixSession) -> String {
        switch fix {
        case .lowerMix(let amount):
            return "Lower all faders by \(amount.formatted()) dB"
        case .lowerTrack(let id, let amount):
            let name = snapshot.tracks.first { $0.id == id }?.name ?? "track"
            return "Lower \(name) by \(amount.formatted()) dB"
        case .reversePolarity(let id):
            guard let track = snapshot.tracks.first(where: { $0.id == id }) else { return "Reverse track polarity" }
            let target = track.channelCount == 2 ? "the right channel of \(track.name)" : track.name
            return track.isPolarityInverted == true ? "Restore polarity on \(target)" : "Reverse polarity on \(target)"
        }
    }

    private func time(_ seconds: Double) -> String {
        Duration.seconds(seconds).formatted(.time(pattern: .minuteSecond(padMinuteToLength: 1, fractionalSecondsLength: 1)))
    }
}
