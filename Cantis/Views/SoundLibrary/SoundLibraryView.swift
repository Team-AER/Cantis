import AppKit
import QuickLook
import SwiftUI
import UniformTypeIdentifiers

struct SoundLibraryView: View {
    let store: SoundLibraryStore
    @Environment(MusicEditorViewModel.self) private var editorTransport
    @Environment(PlayerViewModel.self) private var libraryTransport
    @Environment(SoundTrainingService.self) private var training
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(GenerationViewModel.self) private var draft
    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @State private var projects: [SoundProject] = []
    @State private var selectedID: UUID?
    @State private var sheet: SoundSheet?
    @State private var importingTo: UUID?
    @State private var showingImporter = false
    @State private var dropTargeted = false
    @State private var working = false
    @State private var issues: [String] = []
    @State private var importNotice: ImportNotice?
    @State private var steps = 40
    @State private var previewURL: URL?
    @State private var replacement: SoundProject?
    @State private var removal: SoundSourceClip?
    @State private var deletion: SoundProject?

    private var selected: SoundProject? { projects.first { $0.id == selectedID } }

    private struct ImportNotice {
        let projectID: UUID
        let added: Int
        let skipped: [String]
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                if !issues.isEmpty { issueView }
                if let selected { projectView(selected) } else { library }
            }
            .padding(.vertical, 24)
            .studioPageWidth()
        }
        .background(StudioPalette.backdrop)
        .task {
            await reload()
            if selectedID == nil, training.isBusy { selectedID = training.activeProjectID }
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { Task { await reload() } }
        }
        .onChange(of: training.isBusy) { _, busy in
            if !busy { Task { await reload() } }
        }
        .quickLookPreview($previewURL)
        .sheet(item: $sheet) { item in editor(for: item) }
        .fileImporter(isPresented: $showingImporter, allowedContentTypes: [.audio], allowsMultipleSelection: true) { result in
            let id = importingTo
            importingTo = nil
            guard let id, canEdit(id) else { return }
            switch result {
            case .success(let urls):
                importRecordings(urls, to: id)
            case .failure(let error):
                if (error as NSError).code != NSUserCancelledError { issues = [error.localizedDescription] }
            }
        }
        .confirmationDialog("Start a fresh training run?", isPresented: Binding(get: { replacement != nil }, set: { if !$0 { replacement = nil } }), presenting: replacement) { project in
            Button("Start fresh run") { startTraining(project) }
            Button("Cancel", role: .cancel) {}
        } message: { project in
            if SoundTrainingRun.resumeInfo(in: store.adapterDirectory(project.id)) != nil {
                Text("Starting fresh replaces your paused progress and learns from the current recordings.")
            } else {
                Text("Cantis will replace the saved sound when the new training finishes.")
            }
        }
        .confirmationDialog("Remove this recording?", isPresented: Binding(get: { removal != nil }, set: { if !$0 { removal = nil } }), presenting: removal) { clip in
            Button("Remove from sound", role: .destructive) {
                guard let id = selectedID, canEdit(id) else { return }
                Task {
                    do { try await store.remove(clip.id, from: id); await reload() }
                    catch { await reload(additionalIssues: [error.localizedDescription]) }
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: { clip in Text("Remove the private copy of \(clip.originalName) from this sound? The original recording stays in place.") }
        .confirmationDialog("Delete this sound?", isPresented: Binding(get: { deletion != nil }, set: { if !$0 { deletion = nil } }), titleVisibility: .visible, presenting: deletion) { project in
            Button("Delete sound", role: .destructive) { delete(project) }
            Button("Cancel", role: .cancel) {}
        } message: { project in
            Text("Delete “\(project.name)” and its private recording copies, training progress and adapter? Your original recordings and generated tracks stay in place.")
        }
    }

    private var library: some View {
        Group {
            StudioMasthead(lead: "Sound", accent: "library.") {
                Text("Build a personal sound from your recordings and use it in a music draft.")
                    .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if !projects.isEmpty { createSound }
            } artwork: {
                StudioInstrument(page: .library)
            }
            Divider()
            if projects.isEmpty {
                StudioEmptyShelf(title: "Make your first sound",
                                 message: "Teach Cantis your playing from a few recordings. Until then, start a track from a jacket.") {
                    createSound
                }
            } else {
                Text("Your sounds").font(.headline)
                ForEach(projects) { project in
                    Button {
                        withAnimation(reduceMotion ? nil : .smooth(duration: 0.22)) { selectedID = project.id }
                        steps = 40
                    } label: {
                        HStack(spacing: 14) {
                            RecordSleeve(name: project.name, tags: []).frame(width: 44, height: 44)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(project.name).font(.headline).lineLimit(2)
                                Text("^[\(project.clips.count) recording](inflect: true) · \(libraryStatus(project))")
                                    .font(.caption).foregroundStyle(.secondary)
                            }
                            Spacer()
                            if training.isBusy && training.activeProjectID == project.id { ProgressView().controlSize(.small) }
                            Image(systemName: "chevron.right").foregroundStyle(.secondary)
                        }.contentShape(Rectangle())
                    }.buttonStyle(.plain)
                    Divider()
                }
            }
        }
    }

    private var createSound: some View {
        Button("Create a sound", systemImage: "plus") { sheet = .new }
            .buttonStyle(.studioPrimary)
            .fixedSize()
    }

    @ViewBuilder
    private func projectView(_ project: SoundProject) -> some View {
        let locked = !canEdit(project.id)
        HStack {
            Button("Sound library", systemImage: "chevron.left") { selectedID = nil }
                .buttonStyle(.plain).foregroundStyle(StudioPalette.ink)
            Spacer()
            StudioModePicker()
        }
        HStack(spacing: 16) {
            RecordSleeve(name: project.name, tags: [], lifted: true).frame(width: 64, height: 64)
            VStack(alignment: .leading, spacing: 5) {
                Text(project.name).font(.system(.largeTitle, design: .serif).italic()).accessibilityAddTraits(.isHeader)
                Text(settings.advancedStudio ? "Personal sound · ACE-Step v1.5 Turbo" : "Personal sound · On this Mac")
                    .font(.caption).foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
            Menu {
                Button("Rename…") { sheet = .rename(project) }.disabled(locked)
                Divider()
                Button("Delete sound…", systemImage: "trash", role: .destructive) { deletion = project }
                    .disabled(!canDelete(project.id))
            } label: {
                Image(systemName: "ellipsis.circle").font(.title3)
            }
            .menuStyle(.borderlessButton).fixedSize()
            .accessibilityLabel("Actions for \(project.name)").help("Sound actions")
        }
        trainingPanel(project)
        Divider()
        recordingList(project, locked: locked)
    }

    @ViewBuilder
    private func recordingList(_ project: SoundProject, locked: Bool) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Recordings").font(.title3.weight(.semibold))
                Spacer()
                if working { ProgressView().controlSize(.small).accessibilityLabel("Updating recordings") }
                if !project.clips.isEmpty {
                    Button("Add clips…", systemImage: "plus") { chooseRecordings(for: project.id) }.disabled(locked)
                }
            }
            if let notice = importNotice, notice.projectID == project.id {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Label("\(notice.added) added · \(notice.skipped.count) skipped", systemImage: "info.circle")
                            .font(.callout.weight(.medium))
                        Spacer()
                        Button("Dismiss import details", systemImage: "xmark") { importNotice = nil }
                            .labelStyle(.iconOnly).buttonStyle(.borderless)
                    }
                    ForEach(Array(notice.skipped.enumerated()), id: \.offset) { _, message in
                        Text(message).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                    }
                }.padding(10).background(StudioPalette.panel, in: .rect(cornerRadius: 7))
            }
            if project.clips.isEmpty {
                Button { chooseRecordings(for: project.id) } label: {
                    HStack(spacing: 14) {
                        Image(systemName: "waveform.badge.plus").font(.title2).foregroundStyle(StudioPalette.ink)
                        VStack(alignment: .leading, spacing: 4) {
                            Text("Add clips…").font(.headline)
                            Text("Drop audio files here or choose recordings with a sound you want to teach Cantis.")
                                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer()
                    }.padding(16).contentShape(.rect)
                }
                .buttonStyle(.plain).disabled(locked)
                .background(StudioPalette.panel, in: .rect(cornerRadius: 9))
                .accessibilityLabel("Add clips…")
                Text("Cantis keeps a private copy on this Mac.").font(.caption).foregroundStyle(.secondary)
            } else {
                Text("Select a recording to describe its sound, choose a passage, or set it aside for comparison.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                ForEach(project.clips) { clip in
                    HStack(spacing: 10) {
                        Button("Listen", systemImage: "play.circle") {
                            pauseForAudition()
                            previewURL = store.clipURL(clip, in: project.id)
                        }
                            .labelStyle(.iconOnly).font(.title3).buttonStyle(.plain).help("Listen to the full recording")
                            .accessibilityLabel("Listen to \(clip.originalName)")
                        Button { sheet = .edit(project.id, clip) } label: {
                            HStack {
                                VStack(alignment: .leading, spacing: 3) {
                                    Text(clip.originalName).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                                    Text(clip.caption.isEmpty ? "Add a description…" : clip.caption).font(.caption).foregroundStyle(.secondary).lineLimit(2)
                                    Text(clip.usageSummary).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                                }
                                Spacer(minLength: 0)
                                Image(systemName: "pencil").foregroundStyle(.secondary)
                            }.contentShape(.rect)
                        }.buttonStyle(.plain).disabled(locked)
                        .accessibilityLabel("Edit \(clip.originalName)").accessibilityValue(clip.usageSummary)
                        Menu {
                            Button("Remove from sound…", role: .destructive) { removal = clip }
                        } label: { Image(systemName: "ellipsis.circle") }
                        .menuStyle(.borderlessButton).fixedSize().disabled(locked)
                        .accessibilityLabel("More actions for \(clip.originalName)")
                    }
                    Divider()
                }
            }
        }
        .overlay { if dropTargeted && !locked { RoundedRectangle(cornerRadius: 9).strokeBorder(StudioPalette.ink, lineWidth: 2).allowsHitTesting(false) } }
        .dropDestination(for: URL.self) { urls, _ in
            guard !locked, !urls.isEmpty, urls.allSatisfy(\.isFileURL) else { return false }
            importRecordings(urls, to: project.id)
            return true
        } isTargeted: { dropTargeted = $0 }
    }

    private func chooseRecordings(for id: UUID) {
        importingTo = id
        showingImporter = true
    }

    private func importRecordings(_ urls: [URL], to id: UUID) {
        guard !urls.isEmpty, canEdit(id) else { return }
        importNotice = nil
        working = true
        Task {
            defer { working = false }
            do {
                let failures = try await store.addClips(urls, to: id)
                if !failures.isEmpty {
                    importNotice = ImportNotice(projectID: id, added: urls.count - failures.count, skipped: failures)
                }
                await reload()
            } catch { issues = [error.localizedDescription] }
        }
    }

    private func libraryStatus(_ project: SoundProject) -> String {
        if training.isBusy && training.activeProjectID == project.id { return "Training" }
        let folder = store.adapterDirectory(project.id)
        if SoundTrainingRun.resumeInfo(in: folder) != nil { return "Paused" }
        if FileManager.default.fileExists(atPath: folder.appendingPathComponent("adapter.safetensors").path) { return "Ready to use" }
        return "Draft"
    }

    private var recipeSteps: Int { settings.advancedStudio ? steps : 40 }
    private var usesTurbo: Bool { settings.ditVariant == .turbo && settings.activeCustomModelID == nil }

    @ViewBuilder
    private func trainingPanel(_ project: SoundProject) -> some View {
        let folder = store.adapterDirectory(project.id)
        let adapter = folder.appendingPathComponent("adapter.safetensors")
        let saved = FileManager.default.fileExists(atPath: adapter.path)
        let active = training.activeProjectID == project.id
        let running = active && training.isBusy
        let checkpoint = running ? nil : SoundTrainingRun.resumeInfo(in: folder)
        let hasTurbo = engine.isDownloaded(.turbo)
        let blocked = !canEdit(project.id) || !engine.canBeginModelOperation || project.trainingClips.isEmpty
        if saved || running || checkpoint != nil || !project.clips.isEmpty {
            VStack(alignment: .leading, spacing: 12) {
                if running {
                    Label("Learning your sound", systemImage: "waveform").font(.headline)
                    Text(training.message).font(.callout.monospacedDigit()).accessibilityIdentifier("sound-training-status")
                    if let fraction = training.fraction {
                        ProgressView(value: fraction).accessibilityLabel("Training progress")
                        Button("Pause training", systemImage: "pause.fill") { training.pause() }
                    } else {
                        ProgressView().progressViewStyle(.linear).accessibilityLabel("Training in progress")
                        Button("Cancel training", role: .cancel) { training.cancel() }
                    }
                    Text("You can browse your library while Cantis learns.").font(.caption).foregroundStyle(.secondary)
                } else {
                    if active, training.lastSavedAdapter == nil, !training.message.isEmpty, checkpoint == nil {
                        Text(training.message).font(.callout).textSelection(.enabled).accessibilityIdentifier("sound-training-status")
                    }
                    if let checkpoint {
                        Label("Training paused", systemImage: "pause.circle").font(.headline)
                        if active && !training.message.isEmpty {
                            Text(training.message).font(.callout).textSelection(.enabled)
                                .accessibilityIdentifier("sound-training-status")
                        } else {
                            Text("Saved after \(checkpoint.completedSteps) of \(checkpoint.totalSteps) updates. Resume to continue from here.")
                            .font(.callout).foregroundStyle(.secondary)
                        }
                        if hasTurbo {
                            HStack {
                                Button("Resume training", systemImage: "play.fill") { startTraining(project, resume: true) }
                                    .buttonStyle(.studioPrimary).disabled(blocked)
                                Button("Start fresh…") { replacement = project }.buttonStyle(.studioSecondary)
                                    .disabled(blocked || !(1...1000).contains(recipeSteps))
                            }
                        } else { turboSetup }
                    }
                    if saved {
                        if checkpoint != nil { Divider() }
                        Label(checkpoint == nil ? "Your sound is ready" : "Previously saved sound", systemImage: "checkmark.circle")
                            .font(.headline)
                        if !hasTurbo {
                            if checkpoint == nil { turboSetup }
                        } else if engine.canRenderTurboSound {
                            Text("Compare a 10-second preview with the original, or use this sound in your song.")
                                .font(.callout).foregroundStyle(.secondary)
                            HStack {
                                Button("Compare takes…", systemImage: "headphones") { sheet = .compare(project) }
                                    .buttonStyle(.studioPrimary)
                                Button(usesTurbo ? "Use in draft" : "Use Turbo in draft", systemImage: "waveform") {
                                    _ = useInDraft(project, adapter: adapter,
                                                   suggestedPrompt: SoundComparisonSheet.suggestedPrompt(for: project, draft: draft.prompt))
                                }
                                .buttonStyle(.studioSecondary)
                            }.disabled(!engine.canBeginModelOperation)
                        } else if MusicRenderer.isAvailable {
                            Text("Add the Turbo model’s Core AI pack to listen and generate.").font(.callout).foregroundStyle(.secondary)
                            if usesTurbo { CoreAIPackInstallButton(replacing: false) }
                            else { Button("Select Turbo") { selectTurbo() }.disabled(!engine.canBeginModelOperation) }
                        } else {
                            Text("Listening and generation require macOS 27 or later. Your trained sound is saved on this Mac.")
                                .font(.callout).foregroundStyle(.secondary)
                        }
                        if settings.advancedStudio {
                            Button("Show adapter in Finder") { NSWorkspace.shared.activateFileViewerSelecting([adapter]) }
                                .buttonStyle(.link)
                        }
                        if checkpoint == nil && hasTurbo {
                            DisclosureGroup("Train again") {
                                VStack(alignment: .leading, spacing: 10) {
                                    recipeControls(project)
                                    Button("Start fresh…") { replacement = project }.disabled(blocked || !(1...1000).contains(recipeSteps))
                                }.padding(.top, 8).frame(maxWidth: .infinity, alignment: .leading)
                            }.font(.callout)
                        }
                    } else if checkpoint == nil {
                        Text("Train this sound").font(.headline)
                        recipeControls(project)
                        if hasTurbo {
                            Button("Train sound", systemImage: "waveform.badge.plus") { startTraining(project) }
                                .buttonStyle(.studioPrimary).disabled(blocked || !(1...1000).contains(recipeSteps))
                        } else { turboSetup }
                    }
                    if project.trainingClips.isEmpty && (!saved || checkpoint != nil) {
                        Text("Choose a recording to train on below.").font(.callout).foregroundStyle(.secondary)
                    } else if training.isBusy { Text("Training another sound on this Mac.").font(.caption).foregroundStyle(.secondary) }
                    else if engine.isGenerating { Text("You can start after your track finishes generating.").font(.caption).foregroundStyle(.secondary) }
                }
            }
            .padding(16).frame(maxWidth: .infinity, alignment: .leading)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 10))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(StudioPalette.rule) }
        }
    }

    @ViewBuilder
    private var turboSetup: some View {
        if engine.activeDownloadVariant == .turbo {
            ProgressView("Downloading Turbo", value: engine.downloadProgress)
        } else {
            Button("Set up Turbo…", systemImage: "arrow.down.circle") { sheet = .setup }
        }
    }

    @ViewBuilder
    private func recipeControls(_ project: SoundProject) -> some View {
        let count = project.trainingClips.count
        if count > 0 {
            Text("Cantis will learn from ^[\(count) recording](inflect: true), using up to 12 seconds from each.")
                .font(.callout).foregroundStyle(.secondary)
        }
        if settings.advancedStudio {
            HStack(spacing: 7) {
                Text("Training updates")
                TextField("Training updates", value: $steps, format: .number.grouping(.never))
                    .textFieldStyle(.roundedBorder).frame(width: 62).accessibilityLabel("Number of training updates")
                Stepper("Training updates", value: $steps, in: 1...1000).labelsHidden()
            }
            if !(1...1000).contains(steps) { Text("Choose 1–1,000 updates.").font(.caption).foregroundStyle(.secondary) }
        }
    }

    private func selectTurbo() {
        settings.selectModel(.turbo, engine: engine)
    }

    private func useInDraft(_ project: SoundProject, adapter: URL, suggestedPrompt: String) -> Bool {
        guard engine.canBeginModelOperation else { return false }
        if !usesTurbo { selectTurbo() }
        guard training.useSound(projectID: project.id, name: project.name, adapterURL: adapter) else {
            issues = [training.message]
            return false
        }
        draft.useSoundDescription(suggestedPrompt)
        sheet = nil
        sidebar.selectedSection = .generate
        return true
    }

    private var issueView: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label("Sound library needs attention", systemImage: "exclamationmark.circle").font(.headline)
            ForEach(Array(issues.enumerated()), id: \.offset) { _, message in Text(message).font(.callout).textSelection(.enabled) }
            HStack {
                Button("Reload library") { Task { await reload() } }
                Button("Dismiss") { issues = [] }.buttonStyle(.link)
            }
        }
        .padding(12).frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioPalette.pink.opacity(0.1), in: .rect(cornerRadius: 8))
    }

    @ViewBuilder
    private func editor(for item: SoundSheet) -> some View {
        switch item {
        case .setup: ModelDownloadSheet(variant: .turbo)
        case .compare(let project):
            let adapter = store.adapterDirectory(project.id).appendingPathComponent("adapter.safetensors")
            SoundComparisonSheet(project: project, adapterURL: adapter, draftPrompt: draft.prompt, willAudition: pauseForAudition) { suggestedPrompt in
                useInDraft(project, adapter: adapter, suggestedPrompt: suggestedPrompt)
            }
        case .new, .rename, .edit:
            SoundEditSheet(item: item, recordingURL: editingURL(for: item), willAudition: pauseForAudition) { name, caption, role, excerptStart in
                switch item {
                case .new: selectedID = try await store.create(name: name).id
                case .rename(let value):
                    guard canEdit(value.id) else { throw LibraryInUseError() }
                    try await store.rename(value.id, to: name)
                case .edit(let id, let clip):
                    guard canEdit(id) else { throw LibraryInUseError() }
                    try await store.edit(clip.id, in: id, caption: caption, role: role, excerptStart: excerptStart)
                case .setup, .compare: return
                }
                await reload()
                sheet = nil
            }
        }
    }

    private func pauseForAudition() {
        if libraryTransport.isPlaying { libraryTransport.playPause() }
        if editorTransport.isPlaybackRequested { editorTransport.pausePlayback() }
    }

    private func editingURL(for item: SoundSheet) -> URL? {
        guard case .edit(let id, let clip) = item else { return nil }
        return store.clipURL(clip, in: id)
    }

    private func canEdit(_ id: UUID) -> Bool {
        !working && previewURL == nil && engine.modelWork != .comparison && !(training.activeProjectID == id && training.isBusy)
    }

    private func canDelete(_ id: UUID) -> Bool {
        canEdit(id) && sheet == nil && importingTo == nil && !showingImporter && !training.isBusy && engine.canBeginModelOperation
    }

    private func delete(_ project: SoundProject) {
        guard canDelete(project.id) else {
            issues = ["Finish the current sound operation before deleting this sound."]
            return
        }
        working = true
        Task {
            defer { working = false }
            do {
                try await engine.retireSound(project.id) { try await store.delete(project.id) }
                if selectedID == project.id { selectedID = nil }
                await reload()
            } catch {
                await reload(additionalIssues: [error.localizedDescription])
            }
        }
    }

    private func startTraining(_ project: SoundProject, resume: Bool = false) {
        guard canEdit(project.id), !training.isBusy, engine.canBeginModelOperation else { return }
        let clips = project.trainingClips.map { SoundTrainingClip(url: store.clipURL($0, in: project.id), caption: $0.caption, excerptStart: $0.trainingStart) }
        let output = store.adapterDirectory(project.id)
        let base = engine.mlxModelDirectory(for: .turbo)
        if resume {
            training.resume(projectID: project.id, name: project.name, clips: clips, outputDirectory: output, baseDirectory: base)
        } else {
            training.start(projectID: project.id, name: project.name, clips: clips, outputDirectory: output, baseDirectory: base, steps: recipeSteps)
        }
    }

    private struct LibraryInUseError: LocalizedError {
        var errorDescription: String? { "Finish the current sound operation before editing its recordings." }
    }

    private func reload(additionalIssues: [String] = []) async {
        do {
            let listing = try await store.list()
            projects = listing.projects
            issues = additionalIssues + listing.issues
        } catch { issues = additionalIssues + [error.localizedDescription] }
    }
}
