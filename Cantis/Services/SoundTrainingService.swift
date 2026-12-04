import Foundation
import Observation

@MainActor @Observable
final class SoundTrainingService {
    private let engine: NativeInferenceEngine
    private var task: Task<Void, Never>?
    private(set) var activeProjectID: UUID?
    private(set) var message = ""
    private(set) var fraction: Double?
    private(set) var lastSavedAdapter: URL?
    var isBusy: Bool { task != nil }

    init(engine: NativeInferenceEngine) { self.engine = engine }

    func start(projectID: UUID, name: String, clips: [SoundTrainingClip], outputDirectory: URL, baseDirectory: URL, steps: Int = 40) {
        launch(projectID: projectID, name: name, clips: clips, outputDirectory: outputDirectory,
               baseDirectory: baseDirectory, steps: steps, resume: false)
    }

    func resume(projectID: UUID, name: String, clips: [SoundTrainingClip], outputDirectory: URL, baseDirectory: URL) {
        guard let info = SoundTrainingRun.resumeInfo(in: outputDirectory) else {
            message = "This sound has no paused training run."
            return
        }
        launch(projectID: projectID, name: name, clips: clips, outputDirectory: outputDirectory,
               baseDirectory: baseDirectory, steps: info.totalSteps, resume: true)
    }

    private func launch(projectID: UUID, name: String, clips: [SoundTrainingClip], outputDirectory: URL,
                        baseDirectory: URL, steps: Int, resume: Bool) {
        guard !isBusy else { return }
        activeProjectID = projectID
        lastSavedAdapter = nil
        fraction = nil
        guard engine.beginTraining() else {
            message = "Finish the current model operation before training."
            return
        }
        message = "Preparing \(name)…"
        task = Task {
            let worker = Task.detached(priority: .userInitiated) {
                try await SoundTrainingRun.run(clips: clips, base: baseDirectory, output: outputDirectory, steps: steps, resume: resume) { text, value in
                    await self.report(text, value)
                }
            }
            defer {
                engine.endTraining()
                fraction = nil
                task = nil
            }
            do {
                lastSavedAdapter = try await withTaskCancellationHandler {
                    try await worker.value
                } onCancel: {
                    worker.cancel()
                }
                message = "Training complete. Your sound is ready to use."
            } catch is CancellationError {
                if let info = SoundTrainingRun.resumeInfo(in: outputDirectory) {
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

    enum ListeningTake { case original, personal }

    func compare(projectID: UUID, name: String, adapterURL: URL, caption: String, seed: Int,
                 onProgress: @MainActor (ListeningTake, GenerationProgress) -> Void = { _, _ in }) async throws -> (base: URL, tuned: URL) {
        guard !isBusy, engine.beginTraining(.comparison) else {
            throw NativeEngineError.generationFailed("Finish the current model operation before comparing.")
        }
        defer { engine.endTraining() }
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-Comparison-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        let preview = NativeInferenceEngine(settings: engine.settings, turboPreviewDirectory: engine.mlxModelDirectory(for: .turbo))
        let request = GenerationParameters(prompt: caption, lyrics: "", tags: [], duration: 10, variance: 0.5,
                                           seed: seed, variant: preview.currentVariant)
        do {
            await preview.checkStatus()
            func render(_ sound: NativeInferenceEngine.DraftSound?) async throws -> URL {
                try Task.checkCancellation()
                let take: ListeningTake = sound == nil ? .original : .personal
                onProgress(take, .preparing(message: "Preparing audio…"))
                try preview.selectSound(sound)
                var file: URL?
                for try await event in preview.generate(request: request, outputDirectory: directory) {
                    try Task.checkCancellation()
                    onProgress(take, event)
                    if case .completed(let url) = event { file = url }
                }
                try Task.checkCancellation()
                await preview.drainPreview()
                guard let file else { throw NativeEngineError.generationFailed("The preview could not be completed.") }
                return file
            }
            return try await withTaskCancellationHandler {
                let original = try await render(nil)
                let tuned = try await render(.init(id: projectID, name: name, url: adapterURL))
                return (original, tuned)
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

    func useSound(projectID: UUID, name: String, adapterURL: URL) -> Bool {
        guard !isBusy else { return false }
        activeProjectID = projectID
        do {
            try engine.selectSound(.init(id: projectID, name: name, url: adapterURL))
            message = ""
            return true
        } catch {
            message = error.localizedDescription
            return false
        }
    }
}
