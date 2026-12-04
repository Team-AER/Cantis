import SwiftUI

/// The choices for the next run. Easy studio trains with the defaults; Advanced can change them.
@MainActor @Observable
final class SoundTrainingPlan {
    var steps = SoundTrainingRecipe.defaultSteps
    var learningRate = SoundTrainingRecipe.defaultLearningRate
    var versionName = ""
    var startingFromID: UUID?

    var hasValidSteps: Bool { SoundTrainingRecipe.stepRange.contains(steps) }

    func reset() {
        steps = SoundTrainingRecipe.defaultSteps
        learningRate = SoundTrainingRecipe.defaultLearningRate
        versionName = ""
        startingFromID = nil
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
    let setUpTurbo: () -> Void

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
            .animation(reduceMotion ? nil : .smooth(duration: 0.3), value: phase)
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
        return project.activeVersion?.number ?? 0
    }

    /// Where the press rests its jacket.
    static func jacket(in frame: CGRect) -> CGRect {
        let side = min(frame.height * 0.83, frame.width * 0.53)
        return CGRect(x: frame.midX - side * 0.24 - side / 2, y: frame.midY - side / 2, width: side, height: side)
    }

    private var usesTurbo: Bool { settings.ditVariant == .turbo && settings.activeCustomModelID == nil }
    private var hasTurbo: Bool { engine.isDownloaded(.turbo) || training.simulatesTraining }
    private var blocked: Bool { !editable || !engine.canBeginModelOperation || project.trainingClips.isEmpty }

    // MARK: - Phases

    @ViewBuilder private var runningStatus: some View {
        Text("Pressing \(training.pressingName ?? project.nextVersionName)").font(.headline)
        Text(training.message)
            .font(.callout.monospacedDigit()).foregroundStyle(.secondary)
            .contentTransition(reduceMotion ? .identity : .numericText())
            .animation(reduceMotion ? nil : .smooth(duration: 0.18), value: training.message)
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
        Text(landed ? "On the shelf below, now the active version. Drafts keep the version they use."
                    : "Printing its sleeve and placing it on the shelf…")
            .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            .contentTransition(.opacity)
            .animation(reduceMotion ? nil : .smooth(duration: 0.3), value: landed)
    }

    @ViewBuilder private func pausedStatus(_ checkpoint: SoundTrainingRun.ResumeInfo) -> some View {
        Label("Training paused", systemImage: "pause.circle").font(.headline)
        if training.activeProjectID == project.id && !training.message.isEmpty {
            Text(training.message).font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                .accessibilityIdentifier("sound-training-status")
        } else {
            Text("Saved after \(checkpoint.completedSteps) of \(checkpoint.totalSteps) updates. Resume to press the version from here.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        PressingGroove(fraction: Double(checkpoint.completedSteps) / Double(max(1, checkpoint.totalSteps)))
        if hasTurbo {
            HStack {
                Button("Resume training", systemImage: "play.fill") { train(true) }
                    .buttonStyle(.studioPrimary).disabled(blocked)
                Button("Start fresh…") { confirmFreshStart() }
                    .buttonStyle(.studioSecondary)
                    .disabled(blocked || (settings.advancedStudio && !plan.hasValidSteps))
            }
        } else { turboSetup }
    }

    @ViewBuilder private var idleStatus: some View {
        if training.activeProjectID == project.id, training.lastPressing == nil, !training.message.isEmpty {
            Text(training.message).font(.callout).textSelection(.enabled).accessibilityIdentifier("sound-training-status")
        }
        Text(project.versions.isEmpty ? "Press your first version" : "Press a new version").font(.headline)
        let count = project.trainingClips.count
        if count > 0 {
            Text(project.versions.isEmpty
                 ? "Cantis will learn from ^[\(count) recording](inflect: true), using up to 12 seconds from each."
                 : "Cantis will learn from ^[\(count) recording](inflect: true) again. Your versions stay on the shelf.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        if settings.advancedStudio {
            SoundTrainingKnobs(project: project, plan: plan)
                .transition(.opacity)
        }
        if hasTurbo {
            Button(project.versions.isEmpty ? "Train sound" : "Train \(versionTitle)", systemImage: "waveform.badge.plus") { train(false) }
                .buttonStyle(.studioPrimary)
                .disabled(blocked || (settings.advancedStudio && !plan.hasValidSteps))
                .keyboardShortcut(.return, modifiers: .command)
                .help("Train a new version (⌘↩)")
        } else { turboSetup }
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

    @ViewBuilder private var turboSetup: some View {
        if engine.activeDownloadVariant == .turbo {
            PressingGroove(fraction: engine.downloadProgress)
            Text("Downloading Turbo…").font(.caption).foregroundStyle(.secondary)
        } else {
            Button("Set up Turbo…", systemImage: "arrow.down.circle") { setUpTurbo() }
                .buttonStyle(.studioSecondary)
        }
    }
}

/// The Advanced recipe: a name for the version, how long to train, how fast to learn and where to
/// start. The adapter's rank stays fixed because the model pack is built for it.
private struct SoundTrainingKnobs: View {
    let project: SoundProject
    @Bindable var plan: SoundTrainingPlan

    /// Every control in the right-hand column shares this width, so the form reads as one column.
    private static let controlWidth: CGFloat = 190

    var body: some View {
        Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 8) {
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
                        Text("A fresh adapter").tag(UUID?.none)
                        Divider()
                        ForEach(project.versions) { version in
                            Text("Continue \(version.name)").tag(UUID?.some(version.id))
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
        .animation(reduceMotion ? nil : .smooth(duration: 0.18), value: fraction)
        .accessibilityElement()
        .accessibilityLabel("Training progress")
        .accessibilityValue(Text(fraction, format: .percent.precision(.fractionLength(0))))
    }
}
