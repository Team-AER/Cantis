import CryptoKit
import Foundation
@preconcurrency import MLX
import MLXNN

struct SoundTrainingClip: Sendable {
    let url: URL
    let caption: String
    var excerptStart: TimeInterval = 0

    func exampleKey(preparation: String, audioDigest: String) throws -> String {
        var components = [preparation, audioDigest, caption]
        // Preserve the cached examples and paused jobs created by the original 0:00 recipe.
        if excerptStart != 0 { components.append("start=" + String(excerptStart)) }
        return try SoundTrainingWorkspace.digest(components)
    }
}

enum SoundTrainingRun {
    static let clipSeconds = SoundSourceClip.maximumExcerptDuration

    static func weightsPresent(in directory: URL) -> Bool {
        ModelDownloader.weightsPresent(in: directory)
    }

    struct ResumeInfo {
        let completedSteps, totalSteps: Int
        let learningRate: Double
        let startingVersionID: UUID?
        let versionName: String?
        /// The model the paused run tunes.
        var model: DiTVariant = .turbo
    }

    static func resumeInfo(in directory: URL) -> ResumeInfo? {
        SoundTrainingWorkspace.pending(output: directory).map {
            ResumeInfo(completedSteps: $0.completedSteps, totalSteps: $0.totalSteps,
                       learningRate: $0.learningRate ?? SoundTrainingRecipe.defaultLearningRate,
                       startingVersionID: $0.startingVersionID, versionName: $0.versionName, model: $0.tunedModel)
        }
    }

    /// A version whose weights a run continues from.
    struct StartingPoint: Sendable {
        let id: UUID
        let url: URL
    }

    /// A finished run. Its adapter is the new version's file and is named after the job.
    struct Outcome: Sendable {
        let url: URL
        let jobID: UUID
        let steps: Int
        let learningRate: Double
        let losses: [Float]
        let startingVersionID: UUID?
        var model: DiTVariant = .turbo
    }

    /// The default Fast recipe digests exactly as before versions, so runs paused by an earlier build still resume.
    /// Detailed and Exploratory name their own objective, so a job can never resume on another model.
    static func recipe(keys: [String], learningRate: Double, startingVersionID: UUID?, model: DiTVariant = .turbo) throws -> String {
        var parts = [model == .turbo ? "turbo-r8-alpha16-dropout0.1-adamw-v1"
                                     : "\(model.rawValue)-r8-alpha16-dropout0.1-cfg0.15-logitnormal-adamw-v1"]
        if abs(learningRate - SoundTrainingRecipe.defaultLearningRate) > SoundTrainingRecipe.defaultLearningRate * 1e-6 {
            parts.append("lr=" + String(learningRate))
        }
        if let startingVersionID { parts.append("from=" + startingVersionID.uuidString) }
        return try SoundTrainingWorkspace.digest(parts + keys)
    }

    /// The SHA-256 of the model's decoder checkpoint: the identity every version made on it records.
    static func baseIdentity(_ directory: URL) throws -> String {
        try ModelIdentity.digest(of: directory.appendingPathComponent("dit/dit_weights.safetensors"))
    }

    private static func digest(_ url: URL) throws -> String {
        try ModelIdentity.digest(of: url)
    }

    /// Tune `model` (Fast, Detailed or Exploratory) on `clips`. `base` is that model's weights folder.
    static func run(
        clips: [SoundTrainingClip], base: URL, output: URL, steps: Int, model: DiTVariant = .turbo, resume: Bool = false,
        learningRate: Double = SoundTrainingRecipe.defaultLearningRate, startingFrom: StartingPoint? = nil,
        annotations: [String: String] = [:],
        progress: @Sendable (String, Double?) async -> Void
    ) async throws -> Outcome {
        guard !clips.isEmpty, SoundTrainingRecipe.stepRange.contains(steps) else {
            throw NativeEngineError.generationFailed("Add a training recording and choose 1–1,000 updates.")
        }
        guard learningRate.isFinite, (1e-6...1e-2).contains(learningRate) else {
            throw NativeEngineError.generationFailed("Choose one of the offered learning rates.")
        }
        guard SoundAdapter.canTune(model), let config = model.modelConfig else {
            throw NativeEngineError.generationFailed("Personal sounds tune the Fast, Detailed and Exploratory models.")
        }
        MLXMemoryBudget.configure()
        let workspace = try SoundTrainingWorkspace(output: output)
        defer { MLX.Memory.clearCache() }
        await progress("Preparing the music model…", nil)
        let identity = try baseIdentity(base)
        let preprocessingFiles = ["dit/silence_latent.safetensors", "vae/vae_weights.safetensors",
                                  "text/text_weights.safetensors", "text/text_vocab.json", "text/text_merges.txt"]
        let dependencies = try preprocessingFiles.map { try digest(base.appendingPathComponent($0)) }
        let preparation = try SoundTrainingWorkspace.digest(["clip-posterior-v1", String(clipSeconds), identity] + dependencies)
        let keys = try clips.map { try $0.exampleKey(preparation: preparation, audioDigest: digest($0.url)) }
        let recipeDigest = try Self.recipe(keys: keys, learningRate: learningRate, startingVersionID: startingFrom?.id, model: model)
        var job = try workspace.begin(output: output, recipe: recipeDigest, steps: steps, exampleKeys: Set(keys), resume: resume,
                                      learningRate: learningRate, startingVersionID: startingFrom?.id,
                                      versionName: annotations[SoundVersionArchive.Key.name], model: model)
        try Task.checkCancellation()
        let dit = ACEStepDiT(config: config)
        try DiTWeightLoader.load(baseDir: base, into: dit)
        dit.train(false)
        let examples = try await prepare(clips, keys: keys, base: base, cache: workspace.examples,
                                         dit: dit, model: model, progress: progress)
        MLX.Memory.clearCache()

        let trainer = try SoundLoRATrainer(decoder: dit.decoder, model: model, nullCondition: dit.nullConditionEmb,
                                           baseIdentity: identity, rank: SoundTrainingRecipe.rank,
                                           alpha: SoundTrainingRecipe.alpha, dropout: SoundTrainingRecipe.dropout,
                                           learningRate: Float(learningRate), seed: job.seed)
        if job.completedSteps > 0 {
            try trainer.restoreCheckpoint(from: workspace.checkpoint(job))
            guard trainer.completedSteps == job.completedSteps else {
                throw AdapterTrainingError.invalid("The saved update count does not match this training checkpoint.")
            }
        } else if let startingFrom {
            guard FileManager.default.fileExists(atPath: startingFrom.url.path) else {
                throw AdapterTrainingError.invalid("The version this run continues from is no longer on the shelf. Start a new run.")
            }
            // A header naming another model, or another copy of this one, can't be continued; anything else is damage.
            let header = try? SafetensorsReader(url: startingFrom.url)
            if let metadata = header?.metadata, let made = SoundAdapter.model(in: metadata), made != model {
                throw AdapterTrainingError.invalid("This version was made for \(made.plainName), so a \(model.plainName) run can’t continue from it.")
            }
            if let base = header?.metadata["baseIdentity"], base != identity {
                throw AdapterTrainingError.invalid("This version was trained on a different copy of the \(model.modelName), so training can’t continue from it.")
            }
            do { try trainer.restoreAdapter(from: startingFrom.url) }
            catch { throw AdapterTrainingError.invalid("This version’s file is damaged or incomplete, so training can’t continue from it.") }
        }
        var losses = Array((job.losses ?? []).prefix(job.completedSteps))
        do {
            for index in job.completedSteps..<steps {
                try Task.checkCancellation()
                let tensors = try loadArrays(url: examples[index % examples.count])
                guard let target = tensors["target"], let context = tensors["context"], let conditioning = tensors["conditioning"] else {
                    throw AdapterTrainingError.invalid("The prepared recording is incomplete. Start training again.")
                }
                await progress("Training · update \(index + 1) of \(steps)", Double(index) / Double(steps))
                losses.append(try trainer.step(target: target, context: context, conditioning: conditioning))
                if trainer.completedSteps.isMultiple(of: 5) || trainer.completedSteps == 1 {
                    try workspace.record(trainer, losses: losses, job: &job)
                }
            }
            try Task.checkCancellation()
            await progress("Saving your sound…", nil)
            let staged = workspace.root.appendingPathComponent("publish-\(job.id.uuidString).safetensors")
            defer { try? FileManager.default.removeItem(at: staged) }
            var notes = annotations.merging(SoundVersionArchive.lossAnnotations(losses)) { _, new in new }
            if let startingFrom { notes[SoundVersionArchive.Key.parent] = startingFrom.id.uuidString }
            try trainer.saveAdapter(to: staged, trainingJobID: job.id, annotations: notes)
            try Task.checkCancellation()
            let destination = SoundTrainingWorkspace.publishedVersion(job, output: output)
            try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
            if rename(staged.path, destination.path) != 0 {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            workspace.finish(job)
            return Outcome(url: destination, jobID: job.id, steps: steps, learningRate: learningRate,
                           losses: losses, startingVersionID: startingFrom?.id, model: model)
        } catch {
            try workspace.record(trainer, losses: losses, job: &job)
            throw error
        }
    }

    private static func prepare(
        _ clips: [SoundTrainingClip], keys: [String], base: URL, cache: URL, dit: ACEStepDiT, model: DiTVariant,
        progress: @Sendable (String, Double?) async -> Void
    ) async throws -> [URL] {
        try Task.checkCancellation()
        let examples = keys.map { cache.appendingPathComponent($0 + ".safetensors") }
        let missing = examples.indices.filter { i in
            guard let saved = try? SafetensorsReader(url: examples[i]), saved.metadata["exampleKey"] == keys[i],
                  saved.keys == ["target", "context", "conditioning"],
                  let shape = try? saved.shape(of: "target"), shape.count == 3, shape[0] == 1, shape[1] > 0,
                  shape[2] == 64, (try? saved.shape(of: "context")) == [1, shape[1], 128],
                  let conditioning = try? saved.shape(of: "conditioning"), conditioning.count == 3, conditioning[0] == 1,
                  conditioning[1] > 0, conditioning[2] == dit.decoder.config.encoderHiddenSize else { return true }
            return false
        }
        guard !missing.isEmpty else { return examples }
        let vae = DCHiFiGANVAE()
        try VAEWeightLoader.load(baseDir: base, into: vae)
        let encoder = Qwen3EncoderModel()
        try Qwen3EncoderWeightLoader.load(baseDir: base, into: encoder)
        let tokenizer = try Qwen3Tokenizer.textEncoder(baseDir: base)
        let silence = try SilenceLatentLoader.load(baseDir: base)
        let timbre = try SilenceLatentLoader.slice(silence, frames: 750)
        for index in missing {
            let clip = clips[index]
            try Task.checkCancellation()
            await progress("Preparing recording \(index + 1) of \(clips.count)…", nil)
            let audio = try AudioFileLoader.load(url: clip.url, start: clip.excerptStart, maxDuration: clipSeconds)
            let seed = UInt64(keys[index].prefix(16), radix: 16) ?? 0
            let target = withRandomState(.init(seed: seed)) { vae.encoder.encode(audio: audio, samplePosterior: true) }
            let frames = target.shape[1]
            let src = try SilenceLatentLoader.slice(silence, frames: frames)
            let context = concatenated([src, MLXArray.ones([1, frames, 64])], axis: -1)
            let request = GenerationParameters(prompt: clip.caption, lyrics: "", tags: [],
                duration: Double(frames) / 25, variance: 0.5, seed: nil, variant: model)
            let (hidden, _) = TrainingConditioning.encode(
                request: request, dit: dit, textEncoder: encoder, textTokenizer: tokenizer, timbreLatent: timbre
            )
            try Task.checkCancellation()
            let data = try MLX.saveToData(arrays: ["target": target, "context": context, "conditioning": hidden],
                                          metadata: ["exampleKey": keys[index]])
            try data.write(to: examples[index], options: .atomic)
        }
        return examples
    }
}
