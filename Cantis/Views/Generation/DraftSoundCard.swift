import SwiftUI

extension EnvironmentValues {
    /// The personal sound library, for views outside the Sounds page that list a sound's versions.
    @Entry var soundLibrary: SoundLibraryStore? = nil
}

/// The personal sound a draft uses, named down to its version, with a menu to switch versions.
struct DraftSoundCard: View {
    let sound: NativeInferenceEngine.DraftSound

    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SoundTrainingService.self) private var training
    @Environment(\.soundLibrary) private var store
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var project: SoundProject?
    @State private var problem: String?

    private var version: SoundVersion? { project?.version(sound.versionID) }
    private var versionName: String? { version?.name ?? sound.versionName }

    var body: some View {
        HStack(spacing: 12) {
            Group {
                if let version {
                    SoundVersionSleeve(soundName: sound.name, number: version.number, active: true, turning: true)
                } else {
                    RecordSleeve(name: sound.name, tags: [])
                }
            }
            .frame(width: 42 * SoundVersionSleeve.aspect, height: 42, alignment: .leading)
            .id(sound.versionID)
            .transition(.opacity)
            VStack(alignment: .leading, spacing: 2) {
                Text("Personal sound").font(.caption).foregroundStyle(.secondary)
                Text(sound.name).font(.headline).lineLimit(2)
                if let problem {
                    Text(problem).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                }
            }
            Spacer()
            if let project, project.versions.count > 1 || versionName != nil {
                Menu {
                    ForEach(project.versions) { option in
                        Button {
                            choose(option, in: project)
                        } label: {
                            if option.id == sound.versionID {
                                Label(option.name, systemImage: "checkmark")
                            } else {
                                Text(option.id == project.activeVersion?.id ? "\(option.name) (active)" : option.name)
                            }
                        }
                        .disabled(option.id == sound.versionID)
                    }
                } label: {
                    Label(versionName ?? "Choose version", systemImage: "opticaldisc")
                        .contentTransition(reduceMotion ? .identity : .opacity)
                }
                .menuStyle(.button).buttonStyle(.studioSecondary).fixedSize()
                .disabled(!engine.canBeginModelOperation || project.versions.count < 2)
                .accessibilityLabel("Version")
                .accessibilityValue(versionName ?? "None")
                .help(project.versions.count < 2 ? "This sound has one version" : "Use another version of \(sound.name) in this draft")
            }
            Button("Remove from draft") { try? engine.selectSound(nil) }
                .buttonStyle(.borderless).font(.callout)
                .disabled(!engine.canBeginModelOperation)
        }
        .padding(12)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 10))
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Personal sound \(sound.name)\(versionName.map { ", \($0)" } ?? "")")
        .animation(reduceMotion ? nil : .smooth(duration: 0.22), value: sound.versionID)
        .task(id: sound) { await load() }
        .onChange(of: training.lastPressing) { Task { await load() } }
    }

    private func load() async {
        guard let store else { return }
        project = try? await store.project(sound.id)
    }

    /// Switching versions changes only the draft. Training's own state and messages stay as they are.
    private func choose(_ version: SoundVersion, in project: SoundProject) {
        guard let store else { return }
        let next = NativeInferenceEngine.DraftSound(id: project.id, name: project.name, url: store.versionURL(version.id, in: project.id),
                                                    versionID: version.id, versionName: version.name)
        do {
            try engine.selectSound(next)
            problem = nil
        } catch {
            problem = error.localizedDescription
        }
    }
}
