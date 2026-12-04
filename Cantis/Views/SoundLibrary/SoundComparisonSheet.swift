import AVFAudio
import SwiftUI

struct SoundComparisonSheet: View {
    let project: SoundProject
    let adapterURL: URL
    let onUse: (String) -> Bool
    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine
    let willAudition: () -> Void
    @Environment(PlayerViewModel.self) private var musicPlayer
    @Environment(SoundTrainingService.self) private var trainer
    @Environment(\.dismiss) private var dismiss
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var caption: String
    @State private var seedText = "42"
    @State private var rendering: Task<Void, Never>?
    @State private var cancelling = false
    @State private var renderingTake = SoundTrainingService.ListeningTake.original
    @State private var stageDescription = ""
    @State private var transport = SoundComparisonPlayer()
    @State private var outputFolder: URL?
    @State private var levelsMatched = false
    @State private var error: String?

    init(project: SoundProject, adapterURL: URL, draftPrompt: String, willAudition: @escaping () -> Void, onUse: @escaping (String) -> Bool) {
        self.project = project
        self.adapterURL = adapterURL
        self.willAudition = willAudition
        self.onUse = onUse
        _caption = State(initialValue: Self.suggestedPrompt(for: project, draft: draftPrompt))
    }

    static func suggestedPrompt(for project: SoundProject, draft: String) -> String {
        func caption(for role: SoundSourceClip.Role) -> String? {
            project.clips.lazy.filter { $0.role == role }.map { $0.caption.trimmingCharacters(in: .whitespacesAndNewlines) }.first { !$0.isEmpty }
        }
        let current = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        return caption(for: .holdout) ?? (current.isEmpty ? nil : current) ?? caption(for: .training)
            ?? "An instrumental groove with a clear melody and a steady pulse."
    }

    private var usesTurbo: Bool { settings.ditVariant == .turbo && settings.activeCustomModelID == nil }

    private var seed: Int? {
        if !settings.advancedStudio { return 42 }
        guard let value = UInt32(seedText.trimmingCharacters(in: .whitespacesAndNewlines)) else { return nil }
        return Int(value)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack {
                StudioTitle(lead: "Compare", accent: "takes.", size: 33)
                Spacer()
                if rendering == nil {
                    Button("Close") { dismiss() }.keyboardShortcut(.cancelAction)
                }
            }
            if transport.ready {
                Text(caption).font(.body).textSelection(.enabled)
                Text(levelsMatched ? "Playback levels are matched. Switch sounds to compare the same moment." : "One preview is too quiet to match. Switch sounds to compare the same moment.")
                    .font(.callout).foregroundStyle(.secondary)
                Picker("Take", selection: Binding(get: { transport.tuned }, set: { transport.select(tuned: $0) })) {
                    Text(settings.advancedStudio ? "A · Turbo" : "A · Original").tag(false)
                    Text("B · \(project.name)").tag(true)
                }.pickerStyle(.segmented)
                HStack(spacing: 12) {
                    Button(transport.playing ? "Pause" : "Play", systemImage: transport.playing ? "pause.fill" : "play.fill") {
                        if !transport.playing { willAudition() }
                        transport.togglePlayback()
                    }
                    .keyboardShortcut(.space, modifiers: [])
                    .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                    StudioSlider("Comparison position", value: Binding(get: { transport.position }, set: { transport.seek(to: $0) }),
                                 in: 0...max(0.01, transport.duration), style: .time,
                                 valueText: PlayerTime.string(transport.position) + " of " + PlayerTime.string(transport.duration))
                    Text(PlayerTime.string(transport.position) + " / " + PlayerTime.string(transport.duration))
                        .font(.caption.monospacedDigit())
                        .accessibilityHidden(true)
                }
                Divider()
                HStack {
                    Button(settings.advancedStudio ? "Change prompt or seed" : "Change description") { clearOutputs() }.buttonStyle(.link)
                    Spacer()
                    Button(usesTurbo ? "Use in draft" : "Use Turbo in draft", systemImage: "waveform") {
                        if !onUse(caption) { error = "The music model is busy. Try again when it finishes." }
                    }
                    .buttonStyle(.borderedProminent).disabled(!engine.canBeginModelOperation)
                }
            } else {
                Text("Hear two 10-second versions of one idea, first with the original sound and then with “\(project.name)”.")
                    .font(.callout).foregroundStyle(.secondary)
                VStack(alignment: .leading, spacing: 7) {
                    Text("Describe the preview").font(.subheadline.weight(.medium))
                    TextField("Comparison prompt", text: $caption, axis: .vertical)
                        .lineLimit(2...4).textFieldStyle(.roundedBorder).accessibilityLabel("Comparison prompt")
                    if settings.advancedStudio {
                        LabeledContent("Shared seed") {
                            TextField("Seed", text: $seedText).textFieldStyle(.roundedBorder).frame(width: 115)
                                .accessibilityLabel("Shared seed")
                        }
                        if seed == nil { Text("Enter a whole-number seed from 0 to 4294967295.").font(.caption).foregroundStyle(.secondary) }
                    }
                }.disabled(rendering != nil)
                if rendering != nil {
                    HStack {
                        ProgressView().controlSize(.small)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(renderingTake == .original ? "Preview 1 of 2 · Original" : "Preview 2 of 2 · " + project.name)
                                .font(.callout.weight(.medium))
                            Text(cancelling ? "Stopping the comparison…" : stageDescription)
                                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                        }
                        .accessibilityElement(children: .combine)
                        .accessibilityIdentifier("comparison-render-progress")
                        Spacer()
                        Button("Cancel render") { cancelling = true; rendering?.cancel() }.disabled(cancelling)
                    }
                } else {
                    Button("Render both takes", systemImage: "waveform") { render() }
                        .buttonStyle(.borderedProminent)
                        .disabled(seed == nil || caption.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !engine.canBeginModelOperation)
                }
            }
            if let error { Text(error).font(.callout).foregroundStyle(.red).textSelection(.enabled) }
        }
        .padding(24).frame(width: 490)
        .interactiveDismissDisabled(rendering != nil)
        .onChange(of: musicPlayer.volume) { _, volume in transport.volume = volume }
        .onDisappear {
            rendering?.cancel()
            clearOutputs()
        }
    }

    private func render() {
        guard let seed, rendering == nil else { return }
        error = nil
        cancelling = false
        renderingTake = .original
        stageDescription = "Preparing audio…"
        rendering = Task {
            defer { rendering = nil }
            do {
                let pair = try await trainer.compare(projectID: project.id, name: project.name, adapterURL: adapterURL,
                                                     caption: caption, seed: seed) { take, stage in
                    renderingTake = take
                    switch stage {
                    case .preparing: stageDescription = "Preparing the preview…"
                    case .step(let current, let total): stageDescription = "Composing · pass \(current) of \(total)"
                    case .renderingAudio: stageDescription = "Rendering the audio…"
                    case .saving: stageDescription = "Saving the preview…"
                    case .completed: stageDescription = "Preview ready."
                    }
                }
                let folder = pair.base.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath()
                let temporary = FileManager.default.temporaryDirectory.standardizedFileURL.resolvingSymlinksInPath()
                guard pair.tuned.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath() == folder,
                      folder.deletingLastPathComponent().path == temporary.path,
                      folder.lastPathComponent.hasPrefix("Cantis-Comparison-"),
                      UUID(uuidString: String(folder.lastPathComponent.dropFirst("Cantis-Comparison-".count))) != nil
                else { throw CocoaError(.fileReadInvalidFileName) }
                outputFolder = folder
                try Task.checkCancellation()
                stageDescription = "Matching playback levels…"
                let listening = try await ComparisonPlaybackLevels.prepare(original: pair.base, personal: pair.tuned, in: folder)
                try Task.checkCancellation()
                try transport.load(base: listening.original, tuned: listening.personal)
                transport.volume = musicPlayer.volume
                levelsMatched = listening.matched
            } catch {
                clearOutputs()
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
        }
    }

    private func clearOutputs() {
        transport.unload()
        if let outputFolder { try? FileManager.default.removeItem(at: outputFolder) }
        outputFolder = nil
    }
}

/// Two rendered files share one listening position; switching a take preserves playback state.
@MainActor @Observable
final class SoundComparisonPlayer {
    private var basePlayer: AVAudioPlayer?
    private var tunedPlayer: AVAudioPlayer?
    private var clock: Task<Void, Never>?
    private(set) var tuned = false
    private(set) var position: TimeInterval = 0
    private(set) var playing = false
    private(set) var duration: TimeInterval = 0
    var ready: Bool { duration > 0 }
    private var current: AVAudioPlayer? { tuned ? tunedPlayer : basePlayer }
    var volume: Float {
        get { current?.volume ?? 1 }
        set { basePlayer?.volume = newValue; tunedPlayer?.volume = newValue }
    }

    func load(base: URL, tuned: URL) throws {
        unload()
        let a = try AVAudioPlayer(contentsOf: base), b = try AVAudioPlayer(contentsOf: tuned)
        guard a.prepareToPlay(), b.prepareToPlay(), min(a.duration, b.duration) > 0 else { throw CocoaError(.fileReadCorruptFile) }
        basePlayer = a
        tunedPlayer = b
        duration = min(a.duration, b.duration)
    }

    func select(tuned next: Bool) {
        guard next != tuned, let old = current else { return }
        let resume = playing
        let time = resume ? old.currentTime : position
        old.pause()
        tuned = next
        seek(to: time)
        if resume { playing = current?.play() == true }
    }

    func seek(to time: TimeInterval) {
        position = max(0, min(time, duration))
        current?.currentTime = position
    }

    func togglePlayback() {
        guard let current else { return }
        if playing {
            position = current.currentTime
            current.pause()
            playing = false
            clock?.cancel()
        } else {
            if position >= duration { seek(to: 0) }
            playing = current.play()
            if playing { watchClock() }
        }
    }

    private func watchClock() {
        clock?.cancel()
        clock = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(for: .milliseconds(100)) } catch { return }
                guard let self, let current, playing else { return }
                if !current.isPlaying || current.currentTime >= duration {
                    current.pause()
                    position = duration
                    playing = false
                    return
                }
                position = current.currentTime
            }
        }
    }

    func unload() {
        clock?.cancel()
        clock = nil
        basePlayer?.stop()
        tunedPlayer?.stop()
        basePlayer = nil
        tunedPlayer = nil
        duration = 0
        position = 0
        tuned = false
        playing = false
    }
}
