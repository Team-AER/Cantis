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
    /// One importer serves recordings and versions, so the page never stacks two file dialogs.
    @State private var importKind = ImportKind.recordings
    @State private var exportFile: SoundVersionFile?

    private enum ImportKind { case recordings, version }
    @State private var working = false
    @State private var issues: [String] = []
    @State private var importNotice: (projectID: UUID, notice: SoundRecordingsList.Notice)?
    @State private var previewURL: URL?
    @State private var replacement: SoundProject?
    @State private var removal: SoundSourceClip?
    @State private var deletion: SoundProject?
    @State private var plan = SoundTrainingPlan()
    @State private var arrival = SoundShelfArrival()

    private var selected: SoundProject? { projects.first { $0.id == selectedID } }

    /// Rows open and fold with the app's list timing. Reduce Motion fades them in place.
    private var rowAnimation: Animation { reduceMotion ? StudioMotion.reduced : StudioMotion.layout }
    /// Marks move between rows with the mode picker's spring.
    private var markAnimation: Animation { reduceMotion ? StudioMotion.reduced : StudioMotion.select }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                if !issues.isEmpty { issueView }
                if let selected {
                    detail(selected)
                } else {
                    SoundLibraryList(projects: projects, store: store, create: { sheet = .new }) { project in
                        withAnimation(reduceMotion ? nil : StudioMotion.quick) { selectedID = project.id }
                    }
                }
            }
            .padding(.vertical, 24)
            .studioPageWidth()
        }
        .background(StudioPalette.backdrop)
        .task {
            arrival.acknowledge(training.lastPressing)
            await reload()
            if selectedID == nil, training.isBusy { selectedID = training.activeProjectID }
            if selectedID == nil, training.simulatesTraining { selectedID = projects.first?.id }
            #if DEBUG
            // --ui-demo-train: the same action as Train, once.
            if DemoDriver.claimTraining(), let selected {
                try? await Task.sleep(for: .seconds(2))
                startTraining(selected)
            }
            #endif
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { Task { await reload() } }
        }
        .onChange(of: training.isBusy) { _, busy in
            if !busy { Task { await reload() } }
        }
        .onChange(of: training.lastPressing) { _, pressing in
            guard let pressing else { return }
            if pressing.projectID == selectedID {
                arrival.greet(pressing, previousActiveID: selected?.activeVersion?.id, reduceMotion: reduceMotion)
            } else {
                arrival.acknowledge(pressing)
            }
            Task { await reload() }
        }
        .onDisappear { arrival.cancel() }
        .onChange(of: selectedID) {
            arrival.cancel()
            plan.reset()
        }
        .quickLookPreview($previewURL)
        .sheet(item: $sheet) { item in editor(for: item) }
        .fileImporter(isPresented: $showingImporter, allowedContentTypes: importTypes,
                      allowsMultipleSelection: importKind == .recordings) { result in
            let id = importingTo
            importingTo = nil
            guard let id, canEdit(id) else { return }
            switch result {
            case .success(let urls) where importKind == .version:
                if let url = urls.first { importVersion(url, into: id) }
            case .success(let urls):
                importRecordings(urls, to: id)
            case .failure(let error):
                if (error as NSError).code != NSUserCancelledError { issues = [error.localizedDescription] }
            }
        }
        .fileExporter(isPresented: exportPresented,
                      document: exportFile, contentType: SoundVersionFile.type, defaultFilename: exportFile?.filename) { result in
            if case .failure(let error) = result, (error as NSError).code != NSUserCancelledError {
                issues = ["Couldn’t export this version. \(error.localizedDescription)"]
            }
            exportFile = nil
        }
        .fileDialogMessage(fileDialogText)
        .soundLibraryDialogs(self)
    }

    /// The page's confirmation dialogs, applied apart from `body` so older compilers type-check it in time.
    fileprivate func dialogs<Content: View>(on content: Content) -> some View {
        content
        .confirmationDialog("Start a fresh training run?", isPresented: replacementPresented, presenting: replacement) { project in
            Button("Start fresh run") { startTraining(project) }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("Starting fresh replaces your paused progress and learns from the current recordings. Your versions stay on the shelf.")
        }
        .confirmationDialog("Remove this recording?", isPresented: removalPresented, presenting: removal) { clip in
            Button("Remove from sound", role: .destructive) {
                guard let id = selectedID, canEdit(id) else { return }
                Task {
                    do { try await store.remove(clip.id, from: id); await reload() }
                    catch { await reload(additionalIssues: [error.localizedDescription]) }
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: { clip in Text("Remove the private copy of \(clip.originalName) from this sound? The original recording stays in place. Versions already trained on it keep what they learned.") }
        .confirmationDialog("Delete this sound?", isPresented: deletionPresented, titleVisibility: .visible, presenting: deletion) { project in
            Button("Delete sound", role: .destructive) { delete(project) }
            Button("Cancel", role: .cancel) {}
        } message: { project in
            Text("Delete “\(project.name)”, its private recording copies, training progress and ^[\(project.versions.count) version](inflect: true)? Your original recordings and generated tracks stay in place.")
        }
    }

    private var importTypes: [UTType] { importKind == .version ? [SoundVersionFile.type] : [.audio] }

    private var fileDialogText: String {
        if let exportFile {
            return "Cantis saves “\(exportFile.versionName)” with its name, note, loss curve and recording descriptions. Recording file names stay on this Mac."
        }
        return importKind == .version ? "Choose a sound version exported from Cantis." : "Choose recordings with the sound you want to teach Cantis."
    }

    /// Split out of `body` so older compilers type-check it in time.
    private var exportPresented: Binding<Bool> {
        Binding(get: { exportFile != nil }, set: { if !$0 { exportFile = nil } })
    }

    private var replacementPresented: Binding<Bool> {
        Binding(get: { replacement != nil }, set: { if !$0 { replacement = nil } })
    }

    private var removalPresented: Binding<Bool> {
        Binding(get: { removal != nil }, set: { if !$0 { removal = nil } })
    }

    private var deletionPresented: Binding<Bool> {
        Binding(get: { deletion != nil }, set: { if !$0 { deletion = nil } })
    }

    // MARK: - Sound

    @ViewBuilder
    private func detail(_ project: SoundProject) -> some View {
        let locked = !canEdit(project.id)
        VStack(alignment: .leading, spacing: 24) {
            header(project, locked: locked)
            SoundTrainingPanel(project: project, store: store, arrival: arrival, plan: plan, editable: canEdit(project.id),
                               train: { resume in startTraining(project, resume: resume) },
                               confirmFreshStart: { replacement = project },
                               setUpTurbo: { sheet = .setup })
            SoundVersionsShelf(project: project, arrival: arrival, canListen: canListen, editable: !locked,
                               actions: versionActions(project), selectTurbo: selectTurbo)
            Divider()
            SoundRecordingsList(
                project: project, locked: locked, working: working,
                notice: importNotice?.projectID == project.id ? importNotice?.notice : nil,
                dismissNotice: { importNotice = nil },
                choose: { chooseRecordings(for: project.id) },
                importRecordings: { importRecordings($0, to: project.id) },
                listen: { clip in
                    pauseForAudition()
                    previewURL = store.clipURL(clip, in: project.id)
                },
                edit: { sheet = .edit(project.id, $0) },
                remove: { removal = $0 }
            )
        }
        .coordinateSpace(.named(SoundShelfArrival.space))
        .overlay(alignment: .topLeading) {
            if arrival.stage == .flight, arrival.projectID == project.id, let version = arrival.version {
                SleeveFlight(progress: arrival.flight, from: arrival.source, fromRotation: SoundShelfArrival.jacketRotation,
                             to: arrival.destination, soundName: project.name, number: version.number)
            }
        }
    }

    @ViewBuilder
    private func header(_ project: SoundProject, locked: Bool) -> some View {
        HStack {
            Button("Sound library", systemImage: "chevron.left") { selectedID = nil }
                .buttonStyle(.plain).foregroundStyle(StudioPalette.ink)
                .keyboardShortcut("[", modifiers: .command)
            Spacer()
            StudioModePicker()
        }
        HStack(spacing: 16) {
            RecordSleeve(name: project.name, tags: [], lifted: true).frame(width: 64, height: 64)
            VStack(alignment: .leading, spacing: 5) {
                Text(project.name).font(.system(.largeTitle, design: .serif).italic()).accessibilityAddTraits(.isHeader)
                Text(subtitle(project)).font(.caption).foregroundStyle(.secondary)
                    .contentTransition(.opacity)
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
    }

    private func subtitle(_ project: SoundProject) -> String {
        var parts = ["Personal sound", settings.advancedStudio ? "ACE-Step v1.5 Turbo" : "On this Mac"]
        if let active = project.version(arrival.activeID(in: project)) { parts.append("\(active.name) active") }
        return parts.joined(separator: " · ")
    }

    // MARK: - Listening

    private var usesTurbo: Bool { settings.ditVariant == .turbo && settings.activeCustomModelID == nil }
    private var canListen: Bool { engine.canRenderTurboSound || training.simulatesTraining }

    private func selectTurbo() {
        settings.selectModel(.turbo, engine: engine)
    }

    @discardableResult
    private func useInDraft(_ project: SoundProject, version: SoundVersion, suggestedPrompt: String) -> Bool {
        guard engine.canBeginModelOperation else { return false }
        if !usesTurbo { selectTurbo() }
        let sound = NativeInferenceEngine.DraftSound(id: project.id, name: project.name, url: store.versionURL(version.id, in: project.id),
                                                     versionID: version.id, versionName: version.name)
        var used = false
        withAnimation(markAnimation) { used = training.useSound(sound) }
        guard used else {
            issues = [training.message]
            return false
        }
        draft.useSoundDescription(suggestedPrompt)
        sheet = nil
        sidebar.open(.generate, in: draft)
        return true
    }

    // MARK: - Versions

    private func versionActions(_ project: SoundProject) -> SoundVersionActions {
        SoundVersionActions(
            use: { version in
                useInDraft(project, version: version, suggestedPrompt: SoundComparisonSheet.suggestedPrompt(for: project, draft: draft.prompt))
            },
            makeActive: { makeActive($0, in: project) },
            compare: { sheet = .compare(project, $0) },
            edit: { sheet = .version(project, $0, $1) },
            export: { export($0, of: project) },
            importVersion: { chooseVersionFile(for: project) },
            delete: { deleteVersion($0, of: project) },
            continueFrom: { version in withAnimation(rowAnimation) { plan.startingFromID = version.id } },
            reveal: { NSWorkspace.shared.activateFileViewerSelecting([store.versionURL($0.id, in: project.id)]) }
        )
    }

    private func makeActive(_ version: SoundVersion, in project: SoundProject) {
        guard canEdit(project.id), let index = projects.firstIndex(where: { $0.id == project.id }) else { return }
        withAnimation(markAnimation) { projects[index].activeVersionID = version.id }
        Task {
            do { try await store.setActiveVersion(version.id, in: project.id) }
            catch { await reload(additionalIssues: [error.localizedDescription]) }
        }
    }

    private func deleteVersion(_ version: SoundVersion, of project: SoundProject) {
        guard canEdit(project.id), engine.canBeginModelOperation, !(training.isBusy && training.activeProjectID == project.id) else {
            issues = ["Finish the current sound operation before deleting this version."]
            return
        }
        working = true
        Task {
            defer { working = false }
            do {
                var remaining: SoundProject?
                try await engine.retireSound(project.id, version: version.id) {
                    remaining = try await store.deleteVersion(version.id, from: project.id)
                }
                if plan.startingFromID == version.id { plan.startingFromID = nil }
                if let remaining, let index = projects.firstIndex(where: { $0.id == project.id }) {
                    withAnimation(rowAnimation) { projects[index] = remaining }
                }
            } catch {
                await reload(additionalIssues: [error.localizedDescription])
            }
        }
    }

    private func export(_ version: SoundVersion, of project: SoundProject) {
        Task {
            do {
                let data = try await store.exportData(version.id, in: project.id)
                exportFile = SoundVersionFile(data: data, versionName: version.name,
                                              filename: SoundVersionArchive.exportName(sound: project.name, version: version.name))
            } catch { issues = ["Couldn’t export \(version.name). \(error.localizedDescription)"] }
        }
    }

    private func chooseVersionFile(for project: SoundProject) {
        guard canEdit(project.id) else { return }
        importKind = .version
        importingTo = project.id
        showingImporter = true
    }

    private func importVersion(_ url: URL, into id: UUID) {
        working = true
        Task {
            defer { working = false }
            do {
                try await store.importVersion(from: url, into: id)
                await reload(animation: rowAnimation)
            } catch { issues = ["Couldn’t import this version. \(error.localizedDescription)"] }
        }
    }

    // MARK: - Recordings

    private func chooseRecordings(for id: UUID) {
        importKind = .recordings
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
                    importNotice = (id, .init(added: urls.count - failures.count, skipped: failures))
                }
                await reload()
            } catch { issues = [error.localizedDescription] }
        }
    }

    // MARK: - Sheets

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
        case .compare(let project, let version):
            SoundComparisonSheet(project: project, version: version, draftPrompt: draft.prompt,
                                 versionURL: { store.versionURL($0, in: project.id) }, willAudition: pauseForAudition) { chosen, prompt in
                useInDraft(project, version: chosen, suggestedPrompt: prompt)
            }
        case .version(let project, let version, let focus):
            SoundVersionEditSheet(soundName: project.name, version: version, parentName: project.version(version.parentID)?.name,
                                  focus: focus, editable: canEdit(project.id)) { name, note in
                guard canEdit(project.id) else { throw LibraryInUseError() }
                if name.trimmingCharacters(in: .whitespacesAndNewlines) != version.name {
                    try await store.renameVersion(version.id, in: project.id, to: name)
                }
                if note.trimmingCharacters(in: .whitespacesAndNewlines) != version.note {
                    try await store.editVersionNote(version.id, in: project.id, note: note)
                }
                await reload()
                sheet = nil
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
                case .setup, .compare, .version: return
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

    // MARK: - Operations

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
        let advanced = settings.advancedStudio
        let typed = plan.versionName.trimmingCharacters(in: .whitespacesAndNewlines)
        // The default name is the library's to give, so a version keeps its number if another arrives first.
        let name = advanced && typed != project.nextVersionName ? typed : ""
        let start = advanced ? project.version(plan.startingFromID) : nil
        let request = SoundTrainingService.Request(
            projectID: project.id, soundName: project.name,
            clips: project.trainingClips.map {
                SoundTrainingClip(url: store.clipURL($0, in: project.id), caption: $0.caption, excerptStart: $0.trainingStart)
            },
            clipRecords: project.trainingClips.map { .init(id: $0.id, name: $0.originalName, caption: $0.caption) },
            outputDirectory: store.adapterDirectory(project.id), baseDirectory: engine.mlxModelDirectory(for: .turbo),
            steps: advanced ? plan.steps : SoundTrainingRecipe.defaultSteps,
            learningRate: advanced ? plan.learningRate : SoundTrainingRecipe.defaultLearningRate,
            versionName: name, displayName: name.isEmpty ? project.nextVersionName : name,
            startingFrom: start.map { .init(id: $0.id, url: store.versionURL($0.id, in: project.id)) }
        )
        if resume { training.resume(request, store: store) } else { training.start(request, store: store) }
        plan.versionName = ""
    }

    private struct LibraryInUseError: LocalizedError {
        var errorDescription: String? { "Finish the current sound operation before editing its recordings." }
    }

    private func reload(additionalIssues: [String] = [], animation: Animation? = nil) async {
        do {
            let listing = try await store.list()
            withAnimation(animation) { projects = listing.projects }
            issues = additionalIssues + listing.issues
        } catch { issues = additionalIssues + [error.localizedDescription] }
    }
}

private extension View {
    func soundLibraryDialogs(_ page: SoundLibraryView) -> some View {
        page.dialogs(on: self)
    }
}
