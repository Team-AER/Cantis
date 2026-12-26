import AVFAudio
import SwiftUI

/// One side of a comparison: the model on its own, or a version of the sound.
enum ComparisonChoice: Hashable {
    case original
    case version(UUID)
}

struct SoundComparisonSheet: View {
    let project: SoundProject
    let versionURL: (UUID) -> URL
    let onUse: (SoundVersion, String) -> Bool
    let willAudition: () -> Void
    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(PlayerViewModel.self) private var musicPlayer
    @Environment(SoundTrainingService.self) private var trainer
    @Environment(\.dismiss) private var dismiss
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var caption: String
    @State private var seedText = "42"
    @State private var first: ComparisonChoice
    @State private var second: ComparisonChoice
    /// The model both takes render on. Each side is the model on its own or one of the versions tuned for it.
    @State private var model: DiTVariant
    /// The pair that was rendered, which the musician may have changed since.
    @State private var rendered: (first: ComparisonChoice, second: ComparisonChoice)?
    @State private var rendering: Task<Void, Never>?
    @State private var cancelling = false
    @State private var renderingIndex = 0
    @State private var stageDescription = ""
    @State private var transport = SoundComparisonPlayer()
    @State private var outputFolder: URL?
    @State private var levelsMatched = false
    @State private var error: String?

    init(project: SoundProject, version: SoundVersion?, draftPrompt: String, versionURL: @escaping (UUID) -> URL,
         willAudition: @escaping () -> Void, onUse: @escaping (SoundVersion, String) -> Bool) {
        self.project = project
        self.versionURL = versionURL
        self.willAudition = willAudition
        self.onUse = onUse
        _caption = State(initialValue: Self.suggestedPrompt(for: project, draft: draftPrompt))
        _first = State(initialValue: .original)
        // Only versions for a model this build knows can be compared.
        let chosen = [version, project.activeVersion].compactMap(\.self).first { $0.knownModel != nil }
            ?? project.versions.first { $0.knownModel != nil }
        _second = State(initialValue: chosen.map { .version($0.id) } ?? .original)
        _model = State(initialValue: chosen?.knownModel ?? project.tunedModelsInOrder.first ?? .turbo)
    }

    static func suggestedPrompt(for project: SoundProject, draft: String) -> String {
        func caption(for role: SoundSourceClip.Role) -> String? {
            project.clips.lazy.filter { $0.role == role }.map { $0.caption.trimmingCharacters(in: .whitespacesAndNewlines) }.first { !$0.isEmpty }
        }
        let current = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        return caption(for: .holdout) ?? (current.isEmpty ? nil : current) ?? caption(for: .training)
            ?? "An instrumental groove with a clear melody and a steady pulse."
    }

    private var seed: Int? {
        if !settings.advancedStudio { return 42 }
        guard let value = UInt32(seedText.trimmingCharacters(in: .whitespacesAndNewlines)) else { return nil }
        return Int(value)
    }

    private func title(_ choice: ComparisonChoice) -> String {
        switch choice {
        case .original: settings.advancedStudio ? "\(model.plainName) on its own" : "Original"
        case .version(let id): project.version(id)?.name ?? "Missing version"
        }
    }

    private func version(_ choice: ComparisonChoice?) -> SoundVersion? {
        guard case .version(let id) = choice else { return nil }
        return project.version(id)
    }

    private func take(_ choice: ComparisonChoice) -> SoundTrainingService.ListeningTake {
        guard let version = version(choice), let made = version.knownModel else { return .original }
        return .init(title: version.name, sound: .init(id: project.id, name: project.name, url: versionURL(version.id),
                                                       versionID: version.id, versionName: version.name, model: made))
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
            if transport.ready, let rendered {
                Text(caption).font(.body).textSelection(.enabled)
                Text(levelsMatched ? "Playback levels are matched. Switch takes to compare the same moment." : "One preview is too quiet to match. Switch takes to compare the same moment.")
                    .font(.callout).foregroundStyle(.secondary)
                Picker("Take", selection: Binding(get: { transport.tuned }, set: { transport.select(tuned: $0) })) {
                    Text("A · \(title(rendered.first))").tag(false)
                    Text("B · \(title(rendered.second))").tag(true)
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
                    Button(settings.advancedStudio ? "Change takes, prompt or seed" : "Change takes or description") { clearOutputs() }.buttonStyle(.link)
                    Spacer()
                    if let chosen = version(transport.tuned ? rendered.second : rendered.first) ?? version(rendered.second) ?? version(rendered.first) {
                        Button("Use \(chosen.name) in draft", systemImage: "waveform") {
                            if !onUse(chosen, caption) { error = "The music model is busy. Try again when it finishes." }
                        }
                        .buttonStyle(.studioPrimary).disabled(!engine.canBeginModelOperation)
                    }
                }
            } else {
                Text("Hear one 10-second idea twice on the \(model.modelName) with the same seed, once with each take.")
                    .font(.callout).foregroundStyle(.secondary)
                    .contentTransition(.opacity)
                if project.tunedModels.count > 1 {
                    HStack(spacing: 10) {
                        Text("Model").font(.callout).foregroundStyle(.secondary)
                        StudioChips(label: "Model to compare on", options: project.tunedModelsInOrder,
                                    selection: Binding(get: { model }, set: { choose($0) }), title: \.plainName)
                    }
                    .disabled(rendering != nil)
                }
                HStack(alignment: .center, spacing: 14) {
                    takeChooser("A", selection: $first)
                    Text("and").font(.callout).foregroundStyle(.secondary)
                    takeChooser("B", selection: $second)
                    Spacer(minLength: 0)
                }
                .disabled(rendering != nil)
                if first == second {
                    Text("Choose two different takes.").font(.caption).foregroundStyle(.secondary)
                }
                if !engine.canRenderSound(on: model) {
                    Text("Set up the \(model.modelName) and its Core AI pack to compare its versions.")
                        .font(.caption).foregroundStyle(.secondary)
                }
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
                            Text("Preview \(renderingIndex + 1) of 2 · \(title(renderingIndex == 0 ? first : second))")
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
                        .buttonStyle(.studioPrimary)
                        .disabled(seed == nil || first == second || caption.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                  || !engine.canBeginModelOperation || !engine.canRenderSound(on: model))
                }
            }
            if let error { Text(error).font(.callout).foregroundStyle(StudioPalette.pink).textSelection(.enabled) }
        }
        .padding(24).frame(width: 520)
        .interactiveDismissDisabled(rendering != nil)
        .onChange(of: musicPlayer.volume) { _, volume in transport.volume = volume }
        .onDisappear {
            rendering?.cancel()
            clearOutputs()
        }
    }

    /// A take's sleeve beside a menu of the original and every version.
    private func takeChooser(_ letter: String, selection: Binding<ComparisonChoice>) -> some View {
        HStack(spacing: 8) {
            Group {
                if let version = version(selection.wrappedValue) {
                    SoundVersionSleeve(soundName: project.name, number: version.number)
                } else {
                    PressedVinyl().aspectRatio(1, contentMode: .fit).padding(.trailing, 8)
                }
            }
            .frame(width: 34 * SoundVersionSleeve.aspect, height: 34, alignment: .leading)
            Picker("Take \(letter)", selection: selection) {
                Text(title(.original)).tag(ComparisonChoice.original)
                let versions = project.versions(for: model)
                if !versions.isEmpty { Divider() }
                ForEach(versions) { version in
                    Text(version.name).tag(ComparisonChoice.version(version.id))
                }
            }
            .pickerStyle(.menu).labelsHidden().fixedSize()
            .accessibilityLabel("Take \(letter)")
        }
    }

    /// Switch both takes to another model: its own sound against its active version.
    private func choose(_ next: DiTVariant) {
        guard next != model else { return }
        model = next
        first = .original
        second = project.activeVersion(for: next).map { .version($0.id) } ?? .original
    }

    private func render() {
        guard let seed, rendering == nil, first != second else { return }
        let model = model
        error = nil
        cancelling = false
        renderingIndex = 0
        stageDescription = "Preparing audio…"
        let pair = (first: first, second: second)
        rendering = Task {
            defer { rendering = nil }
            do {
                let files = try await trainer.compare(take(pair.first), take(pair.second), model: model, caption: caption, seed: seed) { index, stage in
                    renderingIndex = index
                    switch stage {
                    case .preparing: stageDescription = "Preparing the preview…"
                    case .step(let current, let total): stageDescription = "Composing · pass \(current) of \(total)"
                    case .renderingAudio: stageDescription = "Rendering the audio…"
                    #if os(macOS)
                    case .restoringTreble: stageDescription = "Restoring treble…"
                    #endif
                    case .saving: stageDescription = "Saving the preview…"
                    case .completed: stageDescription = "Preview ready."
                    }
                }
                let folder = files.first.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath()
                let temporary = FileManager.default.temporaryDirectory.standardizedFileURL.resolvingSymlinksInPath()
                guard files.second.deletingLastPathComponent().standardizedFileURL.resolvingSymlinksInPath() == folder,
                      folder.deletingLastPathComponent().path == temporary.path,
                      folder.lastPathComponent.hasPrefix(TemporaryWork.prefix),
                      folder.lastPathComponent.contains("-comparison-"),
                      UUID(uuidString: String(folder.lastPathComponent.suffix(36))) != nil
                else { throw CocoaError(.fileReadInvalidFileName) }
                outputFolder = folder
                try Task.checkCancellation()
                stageDescription = "Matching playback levels…"
                let listening = try await ComparisonPlaybackLevels.prepare(original: files.first, personal: files.second, in: folder)
                try Task.checkCancellation()
                try transport.load(base: listening.original, tuned: listening.personal)
                transport.volume = musicPlayer.volume
                levelsMatched = listening.matched
                rendered = pair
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
        rendered = nil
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
