import AVFoundation
import SwiftUI

enum SoundSheet: Identifiable {
    case new, rename(SoundProject), edit(UUID, SoundSourceClip), compare(SoundProject, SoundVersion?), setup(DiTVariant)
    case version(SoundProject, SoundVersion, SoundVersionEditSheet.Focus)

    var id: String {
        switch self {
        case .new: "new"
        case .rename(let sound): "rename-\(sound.id)"
        case .edit(_, let clip): "edit-\(clip.id)"
        case .compare(let sound, let version): "compare-\(sound.id)-\(version?.id.uuidString ?? "")"
        case .setup(let model): "setup-\(model.rawValue)"
        case .version(_, let version, let focus): "version-\(version.id)-\(focus)"
        }
    }
}

struct SoundEditSheet: View {
    let item: SoundSheet
    let recordingURL: URL?
    let willAudition: () -> Void
    let save: (String, String, SoundSourceClip.Role, TimeInterval) async throws -> Void
    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.dismiss) private var dismiss
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var name: String
    @State private var caption: String
    @State private var role: SoundSourceClip.Role
    @State private var excerptStart: TimeInterval
    @State private var player: AVAudioPlayer?
    @State private var stopTask: Task<Void, Never>?
    @State private var error: String?
    @State private var saving = false
    @FocusState private var focusInput: Bool

    init(item: SoundSheet, recordingURL: URL?, willAudition: @escaping () -> Void, save: @escaping (String, String, SoundSourceClip.Role, TimeInterval) async throws -> Void) {
        self.item = item
        self.recordingURL = recordingURL
        self.willAudition = willAudition
        self.save = save
        if case .rename(let sound) = item { _name = State(initialValue: sound.name) } else { _name = State(initialValue: "") }
        if case .edit(_, let clip) = item {
            _caption = State(initialValue: clip.caption)
            _role = State(initialValue: clip.role)
            _excerptStart = State(initialValue: clip.trainingStart)
        } else {
            _caption = State(initialValue: "")
            _role = State(initialValue: .training)
            _excerptStart = State(initialValue: 0)
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            if case .edit(_, let clip) = item {
                Text(clip.originalName).font(.title2).lineLimit(2).truncationMode(.middle)
                VStack(alignment: .leading, spacing: 6) {
                    Text("Description (optional)").font(.headline)
                    TextField("Description", text: $caption, prompt: Text("A close-miked piano with a soft, uneven pulse"), axis: .vertical)
                        .lineLimit(2...4).textFieldStyle(.roundedBorder).focused($focusInput).accessibilityLabel("Recording description")
                }
                VStack(alignment: .leading, spacing: 6) {
                    Picker("Use this recording for", selection: $role) {
                        ForEach(SoundSourceClip.Role.allCases, id: \.self) { choice in
                            Text(settings.advancedStudio ? choice.rawValue : choice.easyName).tag(choice)
                        }
                    }.pickerStyle(.segmented)
                    Text(roleHelp).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                if role == .training {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("Training passage").font(.headline)
                            Spacer()
                            Text(clip.passageLabel(start: excerptStart)).font(.callout.monospacedDigit())
                        }
                        if clip.latestExcerptStart > 0 {
                            StudioSlider("Training passage start", value: $excerptStart, in: 0...clip.latestExcerptStart,
                                         step: min(1, clip.latestExcerptStart), style: .time,
                                         valueText: clip.passageLabel(start: excerptStart))
                                .onChange(of: excerptStart) { stopPreview() }
                        }
                        Button(player == nil ? "Listen to passage" : "Stop listening", systemImage: player == nil ? "play.fill" : "stop.fill") {
                            if player == nil { playPreview(clip) } else { stopPreview() }
                        }
                        .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                        .disabled(recordingURL == nil)
                    }
                }
            } else {
                Text(nameTitle).font(.title2)
                TextField("Sound name", text: $name, prompt: Text("Midnight tape")).textFieldStyle(.roundedBorder).focused($focusInput).accessibilityLabel("Sound name")
            }
            if let error { Text(error).foregroundStyle(.red).font(.callout).textSelection(.enabled) }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button(saveTitle) {
                    saving = true
                    Task {
                        do { try await save(name, caption, role, excerptStart) } catch { self.error = error.localizedDescription }
                        saving = false
                    }
                }.keyboardShortcut(.defaultAction).disabled(!canSave)
            }
        }
        .padding(24).frame(width: 430).disabled(saving)
        .interactiveDismissDisabled(saving)
        .onAppear { focusInput = true }
        .onChange(of: role) { stopPreview() }
        .onDisappear { stopPreview() }
    }

    private var roleHelp: String {
        switch role {
        case .training: "Choose a passage that captures the sound you want Cantis to learn."
        case .holdout: "Keep this recording for listening later. Its description can be used as your comparison prompt."
        case .excluded: "Keep this recording in the project for another time."
        }
    }

    private func playPreview(_ clip: SoundSourceClip) {
        guard let recordingURL else { return }
        do {
            let audio = try AVAudioPlayer(contentsOf: recordingURL)
            audio.currentTime = excerptStart
            willAudition()
            guard audio.play() else { throw CocoaError(.fileReadUnknown) }
            player = audio
            error = nil
            stopTask = Task {
                try? await Task.sleep(for: .seconds(clip.excerptDuration))
                if !Task.isCancelled { stopPreview() }
            }
        } catch { self.error = "Couldn’t play this recording. \(error.localizedDescription)" }
    }

    private func stopPreview() {
        stopTask?.cancel()
        stopTask = nil
        player?.stop()
        player = nil
    }

    private var nameTitle: String { if case .new = item { "Create a sound" } else { "Rename sound" } }
    private var saveTitle: String { if case .new = item { "Create" } else { "Save" } }
    private var canSave: Bool {
        if case .edit = item { return true }
        return !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }
}
