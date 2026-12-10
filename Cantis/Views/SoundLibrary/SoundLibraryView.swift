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
    /// Present when the app syncs sounds; a change from iCloud bumps its revision and the library reloads.
    @Environment(SoundSync.self) private var sync: SoundSync?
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
    /// "Keep only on this Mac" waits for a yes, since it takes the sound off the other devices.
    @State private var keepConfirmation: SoundProject?
    /// Versions from another device being greeted on the shelf.
    @State private var arrived: Set<UUID> = []
    /// The pressing whose trip to iCloud the page follows, until it's there.
    @State private var sending: SoundTrainingService.Pressing?
    /// The model a tuning request from Compose asked for, applied once its sound is open.
    @State private var requestedModel: DiTVariant?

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
            #if DEBUG
            if selectedID == nil, training.simulatesTraining, !DemoDriver.keepsSoundShelf {
                selectedID = projects.indices.contains(DemoDriver.openedSound) ? projects[DemoDriver.openedSound].id : projects.first?.id
            }
            #endif
            takeTuningRequest()
            #if DEBUG
            // --ui-demo-replace: the confirmation for replacing a paused run with one for another model.
            if let model = DemoDriver.replacementModel, let selected,
               SoundTrainingRun.resumeInfo(in: store.adapterDirectory(selected.id)) != nil {
                try? await Task.sleep(for: .seconds(1.5))
                plan.model = model
                try? await Task.sleep(for: .seconds(1))
                replacement = selected
            }
            // --ui-demo-compare: opens the listening comparison on the open sound.
            if DemoDriver.opensComparison, let selected {
                try? await Task.sleep(for: .seconds(1))
                sheet = .compare(selected, nil)
            }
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
        .soundLibraryCloud(self)
        .onChange(of: training.isBusy) { _, busy in
            if !busy { Task { await reload() } }
        }
        .onChange(of: training.lastPressing) { _, pressing in
            guard let pressing else { return }
            if pressing.projectID == selectedID {
                arrival.greet(pressing, previousActiveID: pressing.version.knownModel.flatMap { selected?.activeVersion(for: $0)?.id },
                              reduceMotion: reduceMotion)
            } else {
                arrival.acknowledge(pressing)
            }
            sending = pressing
            Task { await reload() }
        }
        .onDisappear { arrival.cancel() }
        .onChange(of: selectedID) {
            arrival.cancel()
            sending = nil
            plan.reset(model: requestedModel)
            requestedModel = nil
            greetArrivals()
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

    /// What the page follows from iCloud and Compose, applied apart from `body` so the compiler type-checks it in time.
    fileprivate func cloudObservers<Content: View>(on content: Content) -> some View {
        content
        // Changes from other devices open and fold rows as the musician's own do.
        .onChange(of: sync?.libraryRevision) { Task { await reload(animation: rowAnimation) } }
        .onChange(of: sidebar.soundTuning) { takeTuningRequest() }
        .onChange(of: sendingBadge) { _, badge in followSending(badge) }
        .onChange(of: sync?.arrivals.map(\.id)) { greetArrivals() }
        .onChange(of: selected?.versions.map(\.id)) { greetArrivals() }
    }

    private var sendingBadge: SoundCloudBadge? {
        guard let sending else { return nil }
        return sync?.badge(for: sending.version.id)
    }

    /// Once the new version is in iCloud the note says so for a moment, then leaves.
    private func followSending(_ badge: SoundCloudBadge?) {
        let watched = sending
        switch badge {
        case .inCloud?:
            Task {
                try? await Task.sleep(for: .seconds(4))
                guard sending == watched else { return }
                withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.settle) { sending = nil }
            }
        case .onlyHere?: sending = nil
        default: return
        }
    }

    /// The page's confirmation dialogs, applied apart from `body` so older compilers type-check it in time.
    fileprivate func dialogs<Content: View>(on content: Content) -> some View {
        content
        .confirmationDialog(replacementTitle, isPresented: replacementPresented, presenting: replacement) { project in
            // Starting fresh throws away the paused updates.
            Button(replacementAction(project), role: .destructive) { startTraining(project) }
            Button("Cancel", role: .cancel) {}
        } message: { project in
            Text(replacementMessage(project))
        }
        .confirmationDialog("Keep this sound only on this Mac?", isPresented: keepPresented, titleVisibility: .visible,
                            presenting: keepConfirmation) { project in
            Button("Keep only on this Mac") { setKeepOnThisMac(true, project) }
            Button("Cancel", role: .cancel) {}
        } message: { project in
            Text("“\(project.name)” is removed from iCloud and from your other devices. Its recordings and versions stay on this Mac, and you can send it again later.")
        }
        .confirmationDialog("Remove this recording?", isPresented: removalPresented, presenting: removal) { clip in
            Button(selectedID.flatMap { sync?.deletionNote(sound: $0, item: clip.id) } == nil ? "Remove from sound" : "Remove everywhere",
                   role: .destructive) {
                guard let id = selectedID, canEdit(id) else { return }
                Task {
                    do { try await store.remove(clip.id, from: id); await reload() }
                    catch { await reload(additionalIssues: [error.localizedDescription]) }
                }
            }
            Button("Cancel", role: .cancel) {}
        } message: { clip in
            Text("Remove the private copy of \(clip.originalName) from this sound? The original recording stays in place. Versions already trained on it keep what they learned.\(cloudNote(item: clip.id))")
        }
        .confirmationDialog("Delete this sound?", isPresented: deletionPresented, titleVisibility: .visible, presenting: deletion) { project in
            Button(sync?.deletionNote(sound: project.id) == nil ? "Delete sound" : "Delete everywhere", role: .destructive) { delete(project) }
            Button("Cancel", role: .cancel) {}
        } message: { project in
            Text("Delete “\(project.name)”, its private recording copies, training progress and ^[\(project.versions.count) version](inflect: true)? Your original recordings and generated tracks stay in place.\(cloudNote(sound: project.id))")
        }
    }

    /// The sentence a delete adds when the sound or file is in iCloud, so it also leaves the other devices.
    private func cloudNote(sound: UUID? = nil, item: UUID? = nil) -> String {
        guard let id = sound ?? selectedID, let note = sync?.deletionNote(sound: id, item: item) else { return "" }
        return " " + note
    }

    /// The model the next run of `project` tunes, as the training panel shows it.
    private func tuningModel(_ project: SoundProject) -> DiTVariant {
        plan.model(for: project, studio: engine.currentVariant, advanced: settings.advancedStudio,
                   paused: SoundTrainingRun.resumeInfo(in: store.adapterDirectory(project.id))?.model)
    }

    private var replacementTitle: String {
        guard let project = replacement, let paused = SoundTrainingRun.resumeInfo(in: store.adapterDirectory(project.id)) else {
            return "Start a fresh training run?"
        }
        let model = tuningModel(project)
        return model == paused.model ? "Start a fresh training run?" : "Replace the paused run for \(paused.model.plainName)?"
    }

    private func replacementAction(_ project: SoundProject) -> String {
        let model = tuningModel(project)
        guard let paused = SoundTrainingRun.resumeInfo(in: store.adapterDirectory(project.id)), paused.model != model else {
            return "Start fresh run"
        }
        return "Tune for \(model.plainName)"
    }

    private func replacementMessage(_ project: SoundProject) -> String {
        let model = tuningModel(project)
        guard let paused = SoundTrainingRun.resumeInfo(in: store.adapterDirectory(project.id)), paused.model != model else {
            return "Starting fresh replaces your paused progress and learns from the current recordings. Your versions stay on the shelf."
        }
        return "A sound keeps one paused run. Tuning it for \(model.plainName) now replaces the paused run for \(paused.model.plainName) and its \(paused.completedSteps) of \(paused.totalSteps) updates. Your versions stay on the shelf."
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

    private var keepPresented: Binding<Bool> {
        Binding(get: { keepConfirmation != nil }, set: { if !$0 { keepConfirmation = nil } })
    }

    // MARK: - Sound

    @ViewBuilder
    private func detail(_ project: SoundProject) -> some View {
        let locked = !canEdit(project.id)
        VStack(alignment: .leading, spacing: 24) {
            header(project, locked: locked)
            if let reason = sync?.held(project.id) {
                SoundHeldNote(reason: reason, editable: !locked) { setKeepOnThisMac(false, project) }
                    .transition(reduceMotion ? .opacity : .opacity.combined(with: .move(edge: .top)))
            }
            SoundTrainingPanel(project: project, store: store, arrival: arrival, plan: plan, editable: canEdit(project.id),
                               train: { resume in startTraining(project, resume: resume) },
                               confirmFreshStart: { replacement = project },
                               setUp: { sheet = .setup($0) })
            if let note = sendingNote(project) {
                note.transition(reduceMotion ? .opacity : .opacity.combined(with: .move(edge: .top)))
            }
            SoundVersionsShelf(project: project, arrival: arrival, canListen: canListen, editable: !locked,
                               actions: versionActions(project), arrived: arrived)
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
                remove: { removal = $0 },
                download: { clip in
                    guard let sync else { return }
                    Task {
                        do { try await sync.download(clip.id, in: project.id) }
                        catch { issues = ["Couldn’t download \(clip.originalName). \(error.localizedDescription)"] }
                    }
                }
            )
        }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: sendingNoteShown(project))
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: sync?.held(project.id))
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
                if let reason = sync?.held(project.id) {
                    Button(reason.action, systemImage: "icloud.and.arrow.up") { setKeepOnThisMac(false, project) }
                        .disabled(locked)
                } else if let sync, sync.isEnabled {
                    let keeping = sync.soundState(project.id).keepOnThisDevice
                    Toggle("Keep only on this Mac", isOn: Binding(get: { keeping }, set: { keep in
                        if keep { keepConfirmation = project } else { setKeepOnThisMac(false, project) }
                    }))
                    .disabled(locked)
                }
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

    /// "6 recordings · tuned for Detailed and Fast · in iCloud".
    private func subtitle(_ project: SoundProject) -> String {
        var parts = [project.clips.count == 1 ? "1 recording" : "\(project.clips.count) recordings"]
        parts.append(project.tunedModelNames.map { "tuned for \($0)" } ?? "not tuned yet")
        if let cloud = sync?.summary(of: project) {
            if let note = cloud.note { parts.append(note) } else if cloud.inCloud { parts.append("in iCloud") }
        }
        return parts.joined(separator: " · ")
    }

    // MARK: - iCloud

    private func setKeepOnThisMac(_ keep: Bool, _ project: SoundProject) {
        guard let sync else { return }
        Task {
            do { try await sync.setKeepOnThisDevice(keep, sound: project.id) }
            catch { issues = ["Couldn’t change where “\(project.name)” is kept. \(error.localizedDescription)"] }
        }
    }

    private func download(_ version: SoundVersion, in project: SoundProject) {
        guard let sync else { return }
        Task {
            do { try await sync.download(version.id, in: project.id) }
            catch { issues = ["Couldn’t download \(version.name). \(error.localizedDescription)"] }
        }
    }

    /// The sending moment shows once the new sleeve has settled on the shelf, while sync is on and the sound goes to
    /// iCloud.
    private func sendingState(_ project: SoundProject) -> (SoundVersion, SoundCloudBadge)? {
        guard let sending, sending.projectID == project.id, arrival.stage == nil,
              let version = project.version(sending.version.id), let badge = sync?.badge(for: version.id) else { return nil }
        switch badge {
        case .sending, .inCloud, .issue, .tooLarge: return (version, badge)
        default: return nil
        }
    }

    private func sendingNoteShown(_ project: SoundProject) -> Bool { sendingState(project) != nil }

    private func sendingNote(_ project: SoundProject) -> SoundSendingNote? {
        guard let (version, badge) = sendingState(project) else { return nil }
        return SoundSendingNote(version: version, badge: badge, keepOnThisMac: { keepConfirmation = project })
    }

    /// Greet versions from other devices on the open sound's shelf, once each.
    private func greetArrivals() {
        guard let sync, let selected else { return }
        for item in sync.arrivals where item.sound == selected.id && selected.version(item.id) != nil && !arrived.contains(item.id) {
            arrived.insert(item.id)
            AccessibilityNotification.Announcement("\(item.name) of \(selected.name) arrived from another device.").post()
            Task {
                try? await Task.sleep(for: .seconds(3.2))
                withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.settle) { _ = arrived.remove(item.id) }
                sync.consumeArrival(item.id)
            }
        }
    }

    /// Compose asked for a sound to be tuned for a model: open it with that model chosen.
    private func takeTuningRequest() {
        guard let request = sidebar.soundTuning, projects.contains(where: { $0.id == request.sound }) else { return }
        sidebar.soundTuning = nil
        if selectedID == request.sound {
            plan.reset(model: request.model)
        } else {
            requestedModel = request.model
            withAnimation(reduceMotion ? nil : StudioMotion.quick) { selectedID = request.sound }
        }
    }

    // MARK: - Listening

    private func canListen(_ model: DiTVariant) -> Bool { engine.canRenderSound(on: model) || training.simulatesTraining }

    /// Put the sound in Compose's draft with `version` chosen. The studio moves to the version's model, since that is
    /// the version the musician asked to hear; renders on another model use that model's active version.
    @discardableResult
    private func useInDraft(_ project: SoundProject, version: SoundVersion, suggestedPrompt: String) -> Bool {
        guard engine.canBeginModelOperation, let model = version.knownModel else { return false }
        if engine.currentVariant != model || engine.activeCustomModel != nil {
            guard settings.selectModel(model, engine: engine) else { return false }
        }
        let sound = NativeInferenceEngine.DraftSound(project: project, chosen: version.id) { store.versionURL($0, in: project.id) }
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
            continueFrom: { version in
                guard let model = version.knownModel else { return }
                withAnimation(rowAnimation) {
                    plan.startingFromID = version.id
                    plan.model = model
                }
            },
            reveal: { NSWorkspace.shared.activateFileViewerSelecting([store.versionURL($0.id, in: project.id)]) },
            download: { download($0, in: project) }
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
        case .setup(let model): ModelDownloadSheet(variant: model)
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
        let start = plan.continuing(in: project, advanced: advanced)
        let request = SoundTrainingService.Request(
            projectID: project.id, soundName: project.name,
            clips: project.trainingClips.map {
                SoundTrainingClip(url: store.clipURL($0, in: project.id), caption: $0.caption, excerptStart: $0.trainingStart)
            },
            clipRecords: project.trainingClips.map { .init(id: $0.id, name: $0.originalName, caption: $0.caption) },
            outputDirectory: store.adapterDirectory(project.id),
            model: tuningModel(project),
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

    func soundLibraryCloud(_ page: SoundLibraryView) -> some View {
        page.cloudObservers(on: self)
    }
}
