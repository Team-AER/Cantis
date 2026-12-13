import SwiftUI

/// The choices for the next run. Easy studio trains with the defaults; Advanced can change them.
@MainActor @Observable
final class SoundTrainingPlan {
    var steps = SoundTrainingRecipe.defaultSteps
    var learningRate = SoundTrainingRecipe.defaultLearningRate
    var versionName = ""
    var startingFromID: UUID?
    /// The model the musician chose to tune. Nil tunes the studio's current model.
    var model: DiTVariant?

    var hasValidSteps: Bool { SoundTrainingRecipe.stepRange.contains(steps) }

    /// The version the next run continues from. Only Advanced continues a version: Easy always starts fresh, so a
    /// choice made in Advanced waits there and changes nothing in Easy.
    func continuing(in project: SoundProject, advanced: Bool) -> SoundVersion? {
        guard advanced, let version = project.version(startingFromID), version.knownModel != nil else { return nil }
        return version
    }

    /// The model the next run tunes: the version it continues from decides, then the musician's choice, then the
    /// model of the sound's paused run, then the studio's current model when a sound can tune it, else Fast.
    func model(for project: SoundProject, studio: DiTVariant, advanced: Bool, paused: DiTVariant? = nil) -> DiTVariant {
        if let start = continuing(in: project, advanced: advanced), let model = start.knownModel { return model }
        if let model, SoundAdapter.canTune(model) { return model }
        if let paused { return paused }
        return SoundAdapter.canTune(studio) ? studio : .turbo
    }

    /// Back to the defaults, tuning `model` if one is given (as when Compose asks for a sound to be tuned).
    func reset(model: DiTVariant? = nil) {
        steps = SoundTrainingRecipe.defaultSteps
        learningRate = SoundTrainingRecipe.defaultLearningRate
        versionName = ""
        startingFromID = nil
        self.model = model
    }
}

/// Training reads as pressing a record: the active version's jacket and record sit at the left.
/// While Cantis learns, the jacket fades to blank and the record slips out and turns faster as the
/// run advances, as a render does in Compose. A finished run spins down and prints the new
/// version's jacket, which then leaves for the shelf.
struct SoundTrainingPanel: View {
    let project: SoundProject
    let store: SoundLibraryStore
    let arrival: SoundShelfArrival
    let plan: SoundTrainingPlan
    /// False while recordings or a listening comparison are busy.
    let editable: Bool
    let train: (_ resume: Bool) -> Void
    let confirmFreshStart: () -> Void
    /// Offers a model's existing set-up, for a model that isn't installed.
    let setUp: (DiTVariant) -> Void

    @Environment(SoundTrainingService.self) private var training
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// The furthest the running job has reached. Preparing and saving report no fraction, and the
    /// record keeps its speed through them instead of stopping.
    @State private var peak = 0.0

    private enum Phase: Hashable { case running, pressed, paused, idle }

    var body: some View {
        let folder = store.adapterDirectory(project.id)
        let running = training.isBusy && training.activeProjectID == project.id
        let pressed = running ? nil : arrival.pressed(in: project.id, latest: training.lastPressing)
        let checkpoint = running || pressed != nil ? nil : SoundTrainingRun.resumeInfo(in: folder)
        let phase: Phase = running ? .running : pressed != nil ? .pressed : checkpoint != nil ? .paused : .idle
        if phase != .idle || !project.clips.isEmpty || !project.versions.isEmpty {
            HStack(alignment: .center, spacing: 22) {
                SoundPress(soundName: project.name, number: pressNumber(running: running, pressed: pressed),
                           phase: pressPhase(running: running, pressed: pressed), progress: min(peak, 0.99))
                    .frame(width: 196, height: 112)
                    .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(SoundShelfArrival.space)) } action: { frame in
                        arrival.source = Self.jacket(in: frame)
                    }
                VStack(alignment: .leading, spacing: 10) {
                    switch phase {
                    case .running: runningStatus
                    case .pressed: if let pressed { pressedStatus(pressed) }
                    case .paused: if let checkpoint { pausedStatus(checkpoint) }
                    case .idle: idleStatus
                    }
                    footnote(phase)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .transition(.opacity)
                .id(phase)
            }
            .padding(16).frame(maxWidth: .infinity, alignment: .leading)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 10))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(StudioPalette.rule) }
            .animation(reduceMotion ? nil : StudioMotion.layout, value: phase)
            .onChange(of: running, initial: true) { _, now in if now { peak = 0 } }
            .onChange(of: training.fraction) { _, value in if let value { peak = max(peak, value) } }
        }
    }

    private func pressPhase(running: Bool, pressed: SoundVersion?) -> SoundPress.Phase {
        if running { return .running }
        guard pressed != nil else { return .idle }
        return arrival.stage == .flight || arrival.stage == .landed ? .away : .pressed
    }

    private func pressNumber(running: Bool, pressed: SoundVersion?) -> Int {
        if running { return project.nextVersionNumber }
        if let pressed { return pressed.number }
        // The press shows the active version of the model being tuned, or the plain print before its first.
        return project.activeVersion(for: model)?.number ?? 0
    }

    /// Where the press rests its jacket.
    static func jacket(in frame: CGRect) -> CGRect {
        let side = min(frame.height * 0.83, frame.width * 0.53)
        return CGRect(x: frame.midX - side * 0.24 - side / 2, y: frame.midY - side / 2, width: side, height: side)
    }

    /// The model the next run tunes.
    private var model: DiTVariant {
        plan.model(for: project, studio: engine.currentVariant, advanced: settings.advancedStudio,
                   paused: SoundTrainingRun.resumeInfo(in: store.adapterDirectory(project.id))?.model)
    }
    private var continuing: SoundVersion? { plan.continuing(in: project, advanced: settings.advancedStudio) }
    private func isInstalled(_ model: DiTVariant) -> Bool {
        #if DEBUG
        // `--ui-demo-missing-model`: the demo shows that model's set-up state.
        if DemoDriver.missingModel == model { return false }
        #endif
        return engine.isDownloaded(model) || training.simulatesTraining
    }
    private var blocked: Bool { !editable || !engine.canBeginModelOperation || project.trainingClips.isEmpty }

    // MARK: - Phases

    @ViewBuilder private var runningStatus: some View {
        let name = training.pressingName ?? project.nextVersionName
        Text(training.trainingModel.map { "Pressing \(name) for \($0.plainName)" } ?? "Pressing \(name)").font(.headline)
        Text(training.message)
            .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            .contentTransition(reduceMotion ? .identity : .numericText())
            .animation(reduceMotion ? nil : StudioMotion.quick, value: training.message)
            .accessibilityIdentifier("sound-training-status")
        PressingGroove(fraction: peak)
        HStack {
            if training.fraction != nil {
                Button("Pause training", systemImage: "pause.fill") { training.pause() }
                    .buttonStyle(.studioSecondary)
                    .help("Keep the progress so far and resume later")
            } else {
                Button("Cancel training", role: .cancel) { training.cancel() }
                    .buttonStyle(.studioSecondary)
            }
        }
    }

    /// Held from the finish until the sleeve has landed and settled, then the panel returns to idle.
    @ViewBuilder private func pressedStatus(_ version: SoundVersion) -> some View {
        let landed = arrival.stage == .landed
        Label("\(version.name) pressed", systemImage: "checkmark.circle").font(.headline)
        Text(landed ? "It’s now the active version for \(version.knownModel?.plainName ?? "its model"). Drafts keep the version they use."
                    : "Saving the new version…")
            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            .contentTransition(.opacity)
            .animation(reduceMotion ? nil : StudioMotion.layout, value: landed)
    }

    @ViewBuilder private func pausedStatus(_ checkpoint: SoundTrainingRun.ResumeInfo) -> some View {
        Label("Tuning for \(checkpoint.model.plainName) paused", systemImage: "pause.circle").font(.headline)
        if training.activeProjectID == project.id && !training.message.isEmpty {
            Text(training.message).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                .accessibilityIdentifier("sound-training-status")
        } else {
            Text("Saved after \(checkpoint.completedSteps) of \(checkpoint.totalSteps) updates. Resume to press the version for \(checkpoint.model.plainName) from here.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        PressingGroove(fraction: Double(checkpoint.completedSteps) / Double(max(1, checkpoint.totalSteps)))
        modelChooser
        HStack {
            if isInstalled(checkpoint.model) {
                Button("Resume training", systemImage: "play.fill") { train(true) }
                    .buttonStyle(.studioPrimary).disabled(blocked)
                    .help("Carry on tuning for \(checkpoint.model.plainName)")
            } else {
                setUpButton(checkpoint.model)
            }
            if isInstalled(model) {
                Button(model == checkpoint.model ? "Start fresh…" : "Tune for \(model.plainName) instead…") { confirmFreshStart() }
                    .buttonStyle(.studioSecondary)
                    .disabled(blocked || (settings.advancedStudio && !plan.hasValidSteps))
            } else if model != checkpoint.model {
                setUpButton(model)
            }
        }
    }

    @ViewBuilder private var idleStatus: some View {
        if training.activeProjectID == project.id, training.lastPressing == nil, !training.message.isEmpty {
            Text(training.message).font(.callout).textSelection(.enabled).accessibilityIdentifier("sound-training-status")
        }
        Text(project.versions.isEmpty ? "Press your first version" : "Press a new version").font(.headline)
        if !project.trainingClips.isEmpty {
            Text(planSummary)
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                .contentTransition(.opacity)
                .animation(reduceMotion ? nil : StudioMotion.quick, value: model)
        }
        if settings.advancedStudio {
            // Advanced lines the model up with the rest of the recipe.
            SoundTrainingKnobs(project: project, plan: plan, model: model, modelNote: modelNote, locked: training.isBusy)
                .transition(.opacity)
        } else {
            modelChooser
        }
        if isInstalled(model) {
            Button("Tune for \(model.plainName)", systemImage: "waveform.badge.plus") { train(false) }
                .buttonStyle(.studioPrimary)
                .disabled(blocked || (settings.advancedStudio && !plan.hasValidSteps))
                .keyboardShortcut(.return, modifiers: .command)
                .help("Press \(versionTitle) tuned for \(model.plainName) (⌘↩)")
                .accessibilityIdentifier("sound-tune-button")
        } else {
            setUpButton(model)
        }
    }

    /// What the next run does, in a sentence.
    private var planSummary: String {
        let count = project.trainingClips.count
        let recordings = count == 1 ? "1 recording" : "\(count) recordings"
        if let start = continuing {
            return "Cantis will carry on from \(start.name) on \(model.plainName), learning from \(recordings). Your versions stay on the shelf."
        }
        if project.versions.isEmpty {
            return "Cantis will learn from \(recordings), using up to 12 seconds from each, and press \(versionTitle) for \(model.plainName)."
        }
        if project.versions(for: model).isEmpty {
            return "\(versionTitle) will be its first version for \(model.plainName), learned from \(recordings). Your other versions stay on the shelf."
        }
        return "Cantis will learn from \(recordings) again and press \(versionTitle) for \(model.plainName). Your versions stay on the shelf."
    }

    /// Fast, Detailed or Exploratory. Continuing a version keeps that version's model.
    @ViewBuilder private var modelChooser: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("Tune for").font(.callout).foregroundStyle(.secondary)
            StudioChips(label: "Model to tune", options: DiTVariant.studioChoices.filter(SoundAdapter.canTune),
                        selection: Binding(get: { model }, set: { plan.model = $0 }), title: \.plainName)
                .disabled(continuing != nil || training.isBusy)
                .help(continuing.map { "Continuing \($0.name) keeps it on \($0.knownModel?.plainName ?? "its model")" } ?? "The model this version is tuned for")
        }
        if let modelNote {
            Text(modelNote).font(.caption).foregroundStyle(.secondary)
        }
    }

    /// Why the model choice is fixed, or what it needs.
    private var modelNote: String? {
        if let continuing {
            return "Continuing \(continuing.name) keeps it on \(model.plainName)."
        }
        if !isInstalled(model) {
            let resuming = SoundTrainingRun.resumeInfo(in: store.adapterDirectory(project.id))?.model == model
            return "The \(model.modelName) isn’t on this Mac yet. Set it up to \(resuming ? "resume" : "tune for it")."
        }
        return nil
    }

    @ViewBuilder private func setUpButton(_ model: DiTVariant) -> some View {
        if engine.activeDownloadVariant == model {
            VStack(alignment: .leading, spacing: 6) {
                PressingGroove(fraction: engine.downloadProgress)
                Text("Downloading the \(model.modelName)…").font(.caption).foregroundStyle(.secondary)
            }
        } else {
            Button("Set up the \(model.modelName)…", systemImage: "arrow.down.circle") { setUp(model) }
                .buttonStyle(.studioSecondary)
                .disabled(engine.activeDownloadVariant != nil)
        }
    }

    private var versionTitle: String {
        let name = plan.versionName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard settings.advancedStudio, !name.isEmpty, name != project.nextVersionName else { return project.nextVersionName }
        return "“\(name)”"
    }

    @ViewBuilder private func footnote(_ phase: Phase) -> some View {
        switch phase {
        case .running:
            Text("You can browse your library while Cantis learns.").font(.caption).foregroundStyle(.secondary)
        case .pressed:
            EmptyView()
        case .paused, .idle:
            if project.trainingClips.isEmpty {
                Text("Choose a recording to train on below.").font(.callout).foregroundStyle(.secondary)
            } else if training.isBusy {
                Text("Training another sound on this Mac.").font(.caption).foregroundStyle(.secondary)
            } else if engine.isGenerating {
                Text("You can start after your track finishes generating.").font(.caption).foregroundStyle(.secondary)
            }
        }
    }

}

/// The Advanced recipe: a name for the version, how long to train, how fast to learn and where to
/// start. The adapter's rank stays fixed because the model pack is built for it.
private struct SoundTrainingKnobs: View {
    let project: SoundProject
    @Bindable var plan: SoundTrainingPlan
    /// The model the run tunes, and why it can't change or what it needs.
    let model: DiTVariant
    let modelNote: String?
    let locked: Bool

    /// Every control in the right-hand column shares this width, so the form reads as one column.
    private static let controlWidth: CGFloat = 190

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 8) {
            GridRow(alignment: .center) {
                label("Tune for")
                VStack(alignment: .leading, spacing: 4) {
                    StudioChips(label: "Model to tune", options: DiTVariant.studioChoices.filter(SoundAdapter.canTune),
                                selection: Binding(get: { model }, set: { plan.model = $0 }), title: \.plainName)
                        .disabled(plan.startingFromID != nil || locked)
                    if let modelNote { Text(modelNote).font(.caption).foregroundStyle(.secondary) }
                }
            }
            GridRow(alignment: .firstTextBaseline) {
                label("Name")
                TextField("Version name", text: $plan.versionName)
                    .textFieldStyle(.roundedBorder).frame(width: Self.controlWidth)
                    .accessibilityLabel("Name for the new version")
            }
            GridRow(alignment: .firstTextBaseline) {
                label("Updates")
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    TextField("Training updates", value: $plan.steps, format: .number.grouping(.never))
                        .textFieldStyle(.roundedBorder).frame(width: 64).accessibilityLabel("Number of training updates")
                    Stepper("Training updates", value: $plan.steps, in: SoundTrainingRecipe.stepRange).labelsHidden()
                    Text(plan.hasValidSteps ? "of up to 1,000" : "Choose 1–1,000")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            GridRow(alignment: .firstTextBaseline) {
                label("Learning rate")
                Picker("Learning rate", selection: $plan.learningRate) {
                    ForEach(SoundTrainingRecipe.learningRates) { rate in
                        Text("\(rate.name) · \(SoundTrainingRecipe.rateText(rate.value))").tag(rate.value)
                    }
                }
                .labelsHidden().pickerStyle(.menu).frame(width: Self.controlWidth, alignment: .leading)
                .help("Higher rates learn faster from few updates but can overshoot the sound")
            }
            if !project.versions.isEmpty {
                GridRow(alignment: .firstTextBaseline) {
                    label("Start from")
                    Picker("Start from", selection: $plan.startingFromID) {
                        Text("Nothing, start fresh").tag(UUID?.none)
                        ForEach(project.tunedModelsInOrder, id: \.self) { model in
                            Section(model.plainName) {
                                ForEach(project.versions(for: model)) { version in
                                    Text("Continue \(version.name)").tag(UUID?.some(version.id))
                                }
                            }
                        }
                    }
                    .labelsHidden().pickerStyle(.menu).frame(width: Self.controlWidth, alignment: .leading)
                    .help("Continuing keeps what a version learned and trains it further on the current recordings")
                }
            }
        }
        .font(.callout)
        .onAppear { if plan.versionName.isEmpty { plan.versionName = project.nextVersionName } }
        .onChange(of: project.nextVersionNumber) { old, new in
            let name = plan.versionName.trimmingCharacters(in: .whitespacesAndNewlines)
            if name.isEmpty || name == SoundVersion.defaultName(old) { plan.versionName = SoundVersion.defaultName(new) }
        }
        .onChange(of: project.versions.map(\.id)) { _, ids in
            if let start = plan.startingFromID, !ids.contains(start) { plan.startingFromID = nil }
        }
    }

    private func label(_ title: String) -> some View {
        Text(title).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
    }
}

/// A slim groove that fills from pink to cobalt, as the turntable's meter does.
struct PressingGroove: View {
    let fraction: Double
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        GeometryReader { proxy in
            ZStack(alignment: .leading) {
                Capsule().fill(StudioPalette.rule)
                Capsule()
                    .fill(LinearGradient(colors: [StudioPalette.pink, StudioPalette.cobalt], startPoint: .leading, endPoint: .trailing))
                    .frame(width: max(4, proxy.size.width * min(max(fraction, 0), 1)))
            }
        }
        .frame(height: 4)
        .frame(maxWidth: 320)
        .animation(reduceMotion ? nil : StudioMotion.progress, value: fraction)
        .accessibilityElement()
        .accessibilityLabel("Training progress")
        .accessibilityValue(Text(fraction, format: .percent.precision(.fractionLength(0))))
    }
}
