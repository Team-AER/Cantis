import SwiftUI

extension EnvironmentValues {
    /// The personal sound library, for views outside the Sounds page that list a sound's versions.
    @Entry var soundLibrary: SoundLibraryStore? = nil
}

/// The personal sound a draft uses, named down to the version the current model will use, with a menu to switch
/// versions. When the sound can't take part, it says why in place and offers the way through: tune it for this
/// model, switch to a model it's tuned for, or bring its file to this Mac.
struct DraftSoundCard: View {
    let sound: NativeInferenceEngine.DraftSound
    /// Record's desk shows a slimmer card.
    var compact = false

    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SoundTrainingService.self) private var training
    @Environment(SettingsViewModel.self) private var settings
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(GenerationViewModel.self) private var draft
    @Environment(SoundSync.self) private var sync: SoundSync?
    @Environment(\.soundLibrary) private var store
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var project: SoundProject?
    @State private var problem: String?

    private var model: DiTVariant { engine.currentVariant }
    private var issue: SoundAdapterError? { engine.draftSoundProblem }
    /// The version a render on the current model uses.
    private var used: SoundSelection.Version? { engine.activeCustomModel == nil ? sound.version(for: model) : nil }
    private var usedNumber: Int? { used.flatMap { project?.version($0.id)?.number } }
    private var tuned: [DiTVariant] { DiTVariant.studioChoices.filter(sound.tunedModels.contains) }

    var body: some View {
        HStack(alignment: issue == nil ? .center : .top, spacing: 12) {
            sleeve
            VStack(alignment: .leading, spacing: compact ? 2 : 3) {
                if !compact { Text("Personal sound").font(.caption).foregroundStyle(.secondary) }
                Text(sound.name).font(.system(compact ? .callout : .headline, design: .serif).italic()).lineLimit(2)
                if let issue {
                    issueView(issue)
                } else {
                    detail
                }
                if let problem {
                    Text(problem).font(.caption).foregroundStyle(StudioPalette.pink).lineLimit(2)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if issue == nil || issue.map(offersVersions) == true { versionMenu }
            Button("Remove from draft", systemImage: "xmark") { try? engine.selectSound(nil) }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .disabled(!engine.canBeginModelOperation)
                .help("Stop using \(sound.name) in this draft")
        }
        .padding(compact ? 10 : 12)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 10))
        .overlay {
            if issue != nil { RoundedRectangle(cornerRadius: 10).strokeBorder(StudioPalette.pink.opacity(0.45)) }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Personal sound \(sound.name)\(used.map { ", \($0.name)" } ?? "")")
        .animation(reduceMotion ? nil : StudioMotion.quick, value: used?.id)
        .animation(reduceMotion ? nil : StudioMotion.layout, value: issue)
        .task(id: sound) {
            draft.soundNotice = nil
            await load()
        }
        .onChange(of: training.lastPressing) { Task { await load() } }
        .onChange(of: sync?.libraryRevision) { Task { await load() } }
        // A version file that arrives, leaves or is replaced is checked again.
        .onChange(of: used.flatMap { sync?.items[$0.id] }) { Task { await load() } }
    }

    private var sleeve: some View {
        let side: CGFloat = compact ? 32 : 42
        return Group {
            if let usedNumber, issue == nil {
                SoundVersionSleeve(soundName: sound.name, number: usedNumber, active: true, turning: true)
            } else {
                // The sound's plain print, greyed while it can't take part.
                SoundVersionSleeve(soundName: sound.name, number: 0)
                    .saturation(issue == nil ? 1 : 0.15).opacity(issue == nil ? 1 : 0.6)
            }
        }
        .frame(width: side * SoundVersionSleeve.aspect, height: side, alignment: .leading)
        .id(used?.id)
        .transition(.opacity)
    }

    /// "Version 4 · tuned for Detailed", and what another model it's tuned for would use.
    @ViewBuilder private var detail: some View {
        if let used {
            Text("\(used.name) · tuned for \(model.plainName)")
                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
                .contentTransition(.opacity)
            let others = tuned.filter { $0 != model }
            if !compact, let other = others.first {
                Text(others.count == 1
                     ? "Also tuned for \(other.plainName). Pick it and Cantis uses \(sound.version(for: other)?.name ?? "its version") instead."
                     : "Also tuned for \(others.map(\.plainName).formatted(.list(type: .or))). Pick one and Cantis uses the version tuned for it.")
                    .font(.caption).foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    // MARK: - When the sound can't be used

    private func offersVersions(_ issue: SoundAdapterError) -> Bool {
        switch issue {
        case .unavailable, .damaged, .differentBase, .wrongModel: true
        case .notTuned, .customModel: false
        }
    }

    @ViewBuilder private func issueView(_ issue: SoundAdapterError) -> some View {
        // The card names the sound above, so a not-tuned sound reads as a short line under it.
        if case .notTuned(_, let missing) = issue {
            Text("Not tuned for \(missing.plainName) yet.")
                .font(.callout).foregroundStyle(.primary)
        } else if case .unavailable(_, let version) = issue {
            Text("\(version) isn’t on this Mac yet.")
                .font(.callout).foregroundStyle(.primary)
        } else {
            Text(issue.localizedDescription)
                .font(.callout).foregroundStyle(.primary)
                .fixedSize(horizontal: false, vertical: true)
        }
        switch issue {
        case .notTuned(_, let missing):
            if !compact {
                Text(tuned.isEmpty ? "Tune it in Sounds to use it with this model." : "It has versions for \(tuned.map(\.plainName).formatted(.list(type: .and))). Tune it for \(missing.plainName), or switch to a model it’s tuned for.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            // One line when it fits; otherwise the tuning action above the model switches.
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) {
                    tuneButton(missing)
                    switchButtons
                }
                VStack(alignment: .leading, spacing: 6) {
                    tuneButton(missing)
                    HStack(spacing: 8) { switchButtons }
                }
                VStack(alignment: .leading, spacing: 6) {
                    tuneButton(missing)
                    switchButtons
                }
            }
            .controlSize(compact ? .small : .regular)
            .padding(.top, 4)
        case .customModel:
            actionRow { switchButtons }
        case .unavailable:
            fileRow
        case .wrongModel, .differentBase, .damaged:
            Text("Choose another version, or tune it again for \(model.plainName).")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            actionRow {
                Button("Tune for \(model.plainName)", systemImage: "waveform.badge.plus") { sidebar.tune(sound.id, for: model) }
                    .buttonStyle(.studioSecondary)
            }
        }
    }

    private func tuneButton(_ model: DiTVariant) -> some View {
        Button("Tune for \(model.plainName)", systemImage: "waveform.badge.plus") { sidebar.tune(sound.id, for: model) }
            .buttonStyle(.studioSecondary)
            .help("Open \(sound.name) in Sounds, ready to tune it for \(model.plainName)")
    }

    /// One button per model the sound is tuned for: switching moves the whole studio to it.
    @ViewBuilder private var switchButtons: some View {
        ForEach(tuned.filter { $0 != model || engine.activeCustomModel != nil }, id: \.self) { other in
            Button("Use \(other.plainName)") {
                withAnimation(reduceMotion ? nil : StudioMotion.select) { _ = settings.selectModel(other, engine: engine) }
            }
            .buttonStyle(.studioSecondary)
            .disabled(!engine.canBeginModelOperation)
            .help("Switch the studio to the \(other.modelName), which uses \(sound.version(for: other)?.name ?? "its version")")
        }
    }

    /// The actions on one line, or stacked when the card is too narrow for them, so no title is cut short.
    private func actionRow<Content: View>(@ViewBuilder _ content: () -> Content) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) { content() }
            VStack(alignment: .leading, spacing: 6) { content() }
        }
        .controlSize(compact ? .small : .regular)
        .padding(.top, 4)
    }

    /// The version this model uses is in iCloud and not on this Mac yet, or has gone.
    @ViewBuilder private var fileRow: some View {
        let badge = used.flatMap { sync?.badge(for: $0.id) }
        switch badge {
        case .receiving(let fraction)?:
            VStack(alignment: .leading, spacing: 4) {
                Text(fraction.map { "Downloading · \($0.formatted(.percent.precision(.fractionLength(0))))" } ?? "Downloading…")
                    .font(.caption).foregroundStyle(.secondary).contentTransition(.numericText())
                PressingGroove(fraction: fraction ?? 0).frame(maxWidth: 200)
            }
        case let badge? where badge.canDownload:
            actionRow {
                Button("Download", systemImage: "icloud.and.arrow.down") { download() }
                    .buttonStyle(.studioSecondary)
            }
        default:
            Text(sync?.isEnabled == true
                 ? "It isn’t in iCloud either. Choose another version, or tune it again."
                 : "Turn on iCloud in Sounds to bring it from your other devices, or choose another version.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private func download() {
        guard let sync, let used else { return }
        problem = nil
        Task {
            do { try await sync.download(used.id, in: sound.id) }
            catch { problem = error.localizedDescription }
        }
    }

    // MARK: - Versions

    /// The versions tuned for the current model. A version for another model is used when the studio switches to it.
    @ViewBuilder private var versionMenu: some View {
        if let project, engine.activeCustomModel == nil {
            let options = project.versions(for: model)
            if !options.isEmpty {
                Menu {
                    Section("For \(model.plainName)") {
                        ForEach(options) { option in
                            Button {
                                choose(option, in: project)
                            } label: {
                                if option.id == used?.id {
                                    Label(option.name, systemImage: "checkmark")
                                } else {
                                    Text(option.id == project.activeVersion(for: model)?.id ? "\(option.name) (active)" : option.name)
                                }
                            }
                            .disabled(option.id == used?.id)
                        }
                    }
                } label: {
                    Label(used?.name ?? "Choose version", systemImage: "opticaldisc")
                        .contentTransition(reduceMotion ? .identity : .opacity)
                }
                .menuStyle(.button).buttonStyle(.studioSecondary).fixedSize()
                .controlSize(compact ? .small : .regular)
                .disabled(!engine.canBeginModelOperation || options.count < 2)
                .accessibilityLabel("Version")
                .accessibilityValue(used?.name ?? "None")
                .help(options.count < 2 ? "\(sound.name) has one version for \(model.plainName)" : "Use another \(model.plainName) version of \(sound.name) in this draft")
            }
        }
    }

    /// Reload the sound and bring the draft in step with it. A sound deleted elsewhere leaves the draft, and the page
    /// says so where the card was.
    private func load() async {
        guard let store else { return }
        if let loaded = try? await store.project(sound.id) { project = loaded }
        if case .removed(let reason) = await DraftSoundUpkeep.refresh(engine: engine, store: store) {
            draft.soundNotice = reason
            AccessibilityNotification.Announcement(reason).post()
        }
    }

    /// Switching versions changes only the draft. Training's own state and messages stay as they are.
    private func choose(_ version: SoundVersion, in project: SoundProject) {
        guard let store else { return }
        let next = NativeInferenceEngine.DraftSound(project: project, chosen: version.id) { store.versionURL($0, in: project.id) }
        do {
            try engine.selectSound(next)
            problem = nil
        } catch {
            problem = error.localizedDescription
        }
    }
}

/// Where the draft's sound card was, after the sound left the draft on its own: one line saying why.
struct DraftSoundNotice: View {
    @Environment(GenerationViewModel.self) private var draft
    @Environment(NativeInferenceEngine.self) private var engine

    var body: some View {
        if engine.draftSound == nil, let notice = draft.soundNotice {
            HStack(spacing: 10) {
                Label(notice, systemImage: "opticaldisc")
                    .font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 8)
                Button("Dismiss", systemImage: "xmark") { draft.soundNotice = nil }
                    .labelStyle(.iconOnly).buttonStyle(.borderless)
            }
            .padding(.horizontal, 12).padding(.vertical, 10)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 10))
            .transition(.opacity)
        }
    }
}
