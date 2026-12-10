import Foundation
import Observation

@MainActor @Observable
final class SoundTrainingService {
    private let engine: NativeInferenceEngine
    private var task: Task<Void, Never>?
    private(set) var activeProjectID: UUID?
    private(set) var message = ""
    private(set) var fraction: Double?
    /// The name the running job's version will be pressed under.
    private(set) var pressingName: String?
    /// The model the running job tunes.
    private(set) var trainingModel: DiTVariant?
    /// The newest version a run pressed. The sound page greets it as it arrives on the shelf.
    private(set) var lastPressing: Pressing?
    var isBusy: Bool { task != nil }

    struct Pressing: Equatable {
        let projectID: UUID
        let version: SoundVersion
    }

    /// Everything a run needs. `versionName` may be empty, in which case the library names the version.
    /// `model` is the built-in model to tune: Fast, Detailed or Exploratory.
    struct Request: Sendable {
        let projectID: UUID
        let soundName: String
        let clips: [SoundTrainingClip]
        let clipRecords: [SoundVersion.TrainingClip]
        let outputDirectory: URL
        /// The tuned model's weights. Nil uses the installed copy of `model`.
        var baseDirectory: URL? = nil
        var model: DiTVariant = .turbo
        var steps = SoundTrainingRecipe.defaultSteps
        var learningRate = SoundTrainingRecipe.defaultLearningRate
        var versionName = ""
        var displayName = ""
        var startingFrom: SoundTrainingRun.StartingPoint?
    }

    /// True while the debug demo stands in for the trainer.
    var simulatesTraining: Bool {
        #if DEBUG
        DemoSounds.isEnabled
        #else
        false
        #endif
    }

    init(engine: NativeInferenceEngine) { self.engine = engine }

    func start(_ request: Request, store: SoundLibraryStore) {
        launch(request, store: store, resume: false)
    }

    /// Resume with the paused job's own recipe: its model, updates, learning rate and starting version.
    func resume(_ request: Request, store: SoundLibraryStore) {
        guard let info = SoundTrainingRun.resumeInfo(in: request.outputDirectory) else {
            message = "This sound has no paused training run."
            return
        }
        var paused = request
        if paused.model != info.model {
            paused.model = info.model
            paused.baseDirectory = nil
        }
        paused.steps = info.totalSteps
        paused.learningRate = info.learningRate
        paused.startingFrom = info.startingVersionID.map {
            SoundTrainingRun.StartingPoint(id: $0, url: store.versionURL($0, in: request.projectID))
        }
        // The name chosen before the pause belongs to this run.
        if let name = info.versionName, !name.isEmpty {
            paused.versionName = name
            paused.displayName = name
        }
        launch(paused, store: store, resume: true)
    }

    /// The weights folder a request tunes.
    func baseDirectory(for request: Request) -> URL {
        request.baseDirectory ?? engine.mlxModelDirectory(for: request.model)
    }

    private func launch(_ request: Request, store: SoundLibraryStore, resume: Bool) {
        guard !isBusy else { return }
        activeProjectID = request.projectID
        lastPressing = nil
        fraction = nil
        guard SoundAdapter.canTune(request.model) else {
            message = "Personal sounds tune the Fast, Detailed and Exploratory models."
            return
        }
        let base = baseDirectory(for: request)
        #if DEBUG
        let needsWeights = !simulatesTraining
        #else
        let needsWeights = true
        #endif
        if needsWeights, !SoundTrainingRun.weightsPresent(in: base) {
            message = "Download the \(request.model.modelName) to tune \(request.soundName) for it."
            return
        }
        guard engine.beginTraining() else {
            message = "Finish the current model operation before training."
            return
        }
        pressingName = request.displayName.isEmpty ? nil : request.displayName
        trainingModel = request.model
        message = "Preparing \(request.soundName)…"
        let annotations = SoundVersionArchive.annotations(name: request.versionName, parentID: request.startingFrom?.id,
                                                          clips: request.clipRecords)
        #if DEBUG
        let simulated = simulatesTraining
        #endif
        task = Task {
            let worker = Task.detached(priority: .userInitiated) {
                #if DEBUG
                if simulated {
                    return try await DemoSounds.simulateRun(request, annotations: annotations) { text, value in
                        await self.report(text, value)
                    }
                }
                #endif
                return try await SoundTrainingRun.run(
                    clips: request.clips, base: base, output: request.outputDirectory, steps: request.steps,
                    model: request.model, resume: resume, learningRate: request.learningRate, startingFrom: request.startingFrom,
                    annotations: annotations
                ) { text, value in
                    await self.report(text, value)
                }
            }
            defer {
                engine.endTraining()
                fraction = nil
                pressingName = nil
                trainingModel = nil
                task = nil
            }
            do {
                let outcome = try await withTaskCancellationHandler {
                    try await worker.value
                } onCancel: {
                    worker.cancel()
                }
                let summary = SoundVersion.summarize(outcome.losses)
                let version = SoundVersion(
                    id: outcome.jobID, name: request.versionName, createdAt: .now, steps: outcome.steps,
                    learningRate: outcome.learningRate, rank: SoundTrainingRecipe.rank, alpha: Double(SoundTrainingRecipe.alpha),
                    clips: request.clipRecords, finalLoss: summary.final, lossCurve: summary.curve,
                    parentID: outcome.startingVersionID, origin: .trained, model: outcome.model
                )
                do {
                    let saved = try await store.commitVersion(version, to: request.projectID)
                    lastPressing = Pressing(projectID: request.projectID, version: saved)
                    message = "\(saved.name) is pressed and on the shelf."
                } catch {
                    // The file is in place. The next library listing puts it on the shelf.
                    message = "Training finished, but Cantis couldn’t add the version to the shelf yet. \(error.localizedDescription)"
                }
            } catch is CancellationError {
                if let info = SoundTrainingRun.resumeInfo(in: request.outputDirectory) {
                    message = "Training paused at update \(info.completedSteps) of \(info.totalSteps)."
                } else {
                    message = "Training stopped before the first update."
                }
            } catch {
                message = error.localizedDescription
            }
        }
    }

    private func report(_ text: String, _ value: Double?) {
        guard task?.isCancelled != true else { return }
        message = text
        fraction = value
    }

    func pause() { cancel() }

    func cancel() {
        guard isBusy else { return }
        task?.cancel()
        message = "Stopping after the current operation…"
    }

    /// One side of a listening comparison: the original model, or a version of a personal sound.
    struct ListeningTake: Hashable, Sendable {
        let title: String
        let sound: NativeInferenceEngine.DraftSound?

        static let original = ListeningTake(title: "Original", sound: nil)
    }

    /// The model a comparison of these takes renders on: the model of the first version either take picked.
    static func comparisonModel(_ first: ListeningTake, _ second: ListeningTake) -> DiTVariant {
        first.sound?.chosenVersion?.model ?? second.sound?.chosenVersion?.model
            ?? first.sound?.versions.first?.model ?? second.sound?.versions.first?.model ?? .turbo
    }

    /// Render the same 10-second idea twice with one seed on `model` (by default, the model of the versions being
    /// compared), with that model's own steps and guidance. A take whose sound isn't tuned for `model` throws
    /// `SoundAdapterError.notTuned`. Progress reports which take (0 or 1) is rendering.
    func compare(_ first: ListeningTake, _ second: ListeningTake, model: DiTVariant? = nil, caption: String, seed: Int,
                 onProgress: @MainActor (Int, GenerationProgress) -> Void = { _, _ in }) async throws -> (first: URL, second: URL) {
        let model = model ?? Self.comparisonModel(first, second)
        for take in [first, second] {
            if let sound = take.sound, sound.version(for: model) == nil {
                throw SoundAdapterError.notTuned(sound: sound.name, model: model)
            }
        }
        guard SoundAdapter.canTune(model) else { throw NativeEngineError.generationFailed("Choose Fast, Detailed or Exploratory to compare.") }
        guard !isBusy, engine.beginTraining(.comparison) else {
            throw NativeEngineError.generationFailed("Finish the current model operation before comparing.")
        }
        defer { engine.endTraining() }
        let directory = try TemporaryWork.folder("comparison")
        let preview = NativeInferenceEngine(settings: engine.settings,
                                            preview: .init(model: model, directory: engine.mlxModelDirectory(for: model)))
        let request = GenerationParameters(prompt: caption, lyrics: "", tags: [], duration: 10, variance: 0.5,
                                           seed: seed, variant: model)
        do {
            await preview.checkStatus()
            func render(_ take: ListeningTake, index: Int) async throws -> URL {
                try Task.checkCancellation()
                onProgress(index, .preparing(message: "Preparing audio…"))
                try preview.selectSound(take.sound)
                var file: URL?
                for try await event in preview.generate(request: request, outputDirectory: directory) {
                    try Task.checkCancellation()
                    onProgress(index, event)
                    if case .completed(let url) = event { file = url }
                }
                try Task.checkCancellation()
                await preview.drainPreview()
                guard let file else { throw NativeEngineError.generationFailed("The preview could not be completed.") }
                return file
            }
            return try await withTaskCancellationHandler {
                let a = try await render(first, index: 0)
                let b = try await render(second, index: 1)
                return (a, b)
            } onCancel: {
                Task { @MainActor in preview.cancelGeneration() }
            }
        } catch {
            preview.cancelGeneration()
            await preview.drainPreview()
            try? FileManager.default.removeItem(at: directory)
            throw error
        }
    }

    func useSound(_ sound: NativeInferenceEngine.DraftSound) -> Bool {
        guard !isBusy else { return false }
        activeProjectID = sound.id
        do {
            try engine.selectSound(sound)
            message = ""
            return true
        } catch {
            message = error.localizedDescription
            return false
        }
    }
}
