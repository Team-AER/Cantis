import Foundation
import MLX
import MLXNN
import MLXOptimizers
import MLXRandom

enum AdapterTrainingError: LocalizedError {
    case invalid(String)

    var errorDescription: String? {
        switch self {
        case .invalid(let message): message
        }
    }
}

/// The checkpoint orientation is A[rank, input] and B[output, rank], including
/// grouped-query K/V projections whose input and output dimensions differ.
final class TrainingLoRALinear: Linear {
    let loraA: MLXArray
    let loraB: MLXArray
    let dropout: Dropout
    let gain: Float

    init(base: Linear, rank: Int, alpha: Float, dropout: Float) {
        let (width, input) = base.shape
        let bound = 1 / sqrt(Float(input))
        loraA = MLXRandom.uniform(-bound..<bound, [rank, input])
        loraB = MLXArray.zeros([width, rank])
        gain = alpha / Float(rank)
        self.dropout = Dropout(p: dropout)
        super.init(weight: base.weight, bias: base.bias)
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let base = super.callAsFunction(x)
        let update = matmul(matmul(dropout(x).asType(.float32), loraA.T), loraB.T)
        return base + (gain * update).asType(base.dtype)
    }
}

/// How a training update picks its timestep and conditioning, following upstream ACE-Step v1.5 for each model.
enum SoundTrainingObjective: Sendable, Equatable {
    /// Fast: one of the eight timesteps of the shifted (shift 3) Turbo inference schedule, chosen uniformly, with the
    /// caption always present. Upstream `acestep/training/trainer.py` (`sample_discrete_timestep`), the trainer for
    /// the CFG-distilled Turbo model.
    case turboSchedule
    /// Detailed and Exploratory: the models' own pre-training objective. `t = sigmoid(N(0, 1) * sigma + mu)` with the
    /// config's `timestep_mu` -0.4 and `timestep_sigma` 1.0, `r = t` (`use_meanflow=False`), and classifier-free
    /// guidance dropout that swaps the whole conditioning for the learned null embedding with probability 0.15.
    /// Upstream `sample_t_r` and `AceStepConditionGenerationModel.forward` in `acestep/models/{sft,base}/
    /// modeling_acestep_v15_base.py`, reimplemented for adapters in `acestep/training_v2/timestep_sampling.py`
    /// and `fixed_lora_module.py`.
    case flowMatching

    static let timestepMu: Float = -0.4
    static let timestepSigma: Float = 1.0
    static let conditionDropout: Float = 0.15

    static func `for`(_ model: DiTVariant) -> Self { model == .turbo ? .turboSchedule : .flowMatching }
}

/// Own a dedicated loaded decoder on one training executor. Inputs are single
/// unpadded examples from the training preprocessing pipeline.
final class SoundLoRATrainer {
    let decoder: AceStepDiTModel
    let model: DiTVariant
    let objective: SoundTrainingObjective
    let baseIdentity: String
    let rank: Int
    let alpha: Float
    let dropout: Float
    let learningRate: Float
    private var seed: UInt64
    private let schedule: [Float]
    /// The learned unconditional embedding, `[1, 1, encoderHiddenSize]`. Only the flow-matching objective uses it.
    private let nullCondition: MLXArray?
    private var moments: [String: (first: MLXArray, second: MLXArray)] = [:]
    private(set) var completedSteps = 0

    /// `model` is the built-in model whose decoder this is. Detailed and Exploratory need the checkpoint's
    /// `null_condition_emb` for guidance dropout.
    init(decoder: AceStepDiTModel, model: DiTVariant = .turbo, nullCondition: MLXArray? = nil, baseIdentity: String,
         rank: Int = 8, alpha: Float = 16, dropout: Float = 0.1, learningRate: Float = 1e-4,
         seed: UInt64 = .random(in: .min ... .max)) throws {
        let objective = SoundTrainingObjective.for(model)
        guard SoundAdapter.canTune(model), decoder.config.usesCFGDistillation == (model == .turbo), !baseIdentity.isEmpty,
              rank > 0, rank <= decoder.config.hiddenSize, SoundAdapter.isValidAlpha(alpha),
              dropout.isFinite, (0..<1).contains(dropout),
              learningRate.isFinite, (0...1).contains(learningRate), learningRate > 0 else {
            throw AdapterTrainingError.invalid("Invalid sound training settings, model or base identity.")
        }
        if objective == .flowMatching {
            guard let nullCondition, nullCondition.shape == [1, 1, decoder.config.encoderHiddenSize] else {
                throw AdapterTrainingError.invalid("This model’s unconditional embedding is missing.")
            }
        }
        if decoder.layers.contains(where: { $0.selfAttn.qProj is TrainingLoRALinear }) {
            throw AdapterTrainingError.invalid("The training decoder already contains an adapter.")
        }
        self.decoder = decoder
        self.model = model
        self.objective = objective
        self.nullCondition = objective == .flowMatching ? nullCondition : nil
        self.baseIdentity = baseIdentity
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self.learningRate = learningRate
        self.seed = seed
        schedule = try buildTurboSchedule(numSteps: 8, shift: 3)

        try withRandomState(.init(seed: seed)) {
            try Self.install(in: decoder, rank: rank, alpha: alpha, dropout: dropout)
        }
        decoder.freeze()
        for (_, module) in decoder.namedModules() where module is TrainingLoRALinear {
            try module.unfreeze(recursive: false, keys: ["loraA", "loraB"], strict: true)
        }
        guard factorArrays.count == decoder.layers.count * 16 else {
            throw AdapterTrainingError.invalid("Unexpected trainable projection count.")
        }
        decoder.train(true)
    }

    private static func projections(in attention: AceStepAttention) -> [(String, Linear)] {
        [("qProj", attention.qProj), ("kProj", attention.kProj),
         ("vProj", attention.vProj), ("oProj", attention.oProj)]
    }

    private static func install(in decoder: AceStepDiTModel, rank: Int, alpha: Float, dropout: Float) throws {
        for layer in decoder.layers {
            for attention in [layer.selfAttn, layer.crossAttn] {
                let replacements: [(String, Module)] = projections(in: attention).map { name, base in
                    (name, TrainingLoRALinear(base: base, rank: rank, alpha: alpha, dropout: dropout))
                }
                try attention.update(modules: .unflattened(replacements), verify: .noUnusedKeys)
            }
        }
    }

    /// Load an inference adapter into a fresh decoder after checking the entire
    /// archive. Load the original decoder again to remove or replace the adapter.
    static func applyAdapter(from url: URL, model: DiTVariant = .turbo, baseIdentity: String, to decoder: AceStepDiTModel) throws {
        let (tensors, metadata) = try MLX.loadArraysAndMetadata(url: url)
        guard decoder.config.usesCFGDistillation == (model == .turbo), !baseIdentity.isEmpty,
              SoundAdapter.model(in: metadata) == model, metadata["baseIdentity"] == baseIdentity,
              let rank = metadata["rank"].flatMap(Int.init), (1...decoder.config.hiddenSize).contains(rank),
              let alpha = metadata["alpha"].flatMap(Float.init), SoundAdapter.isValidAlpha(alpha) else {
            throw AdapterTrainingError.invalid("The adapter is incompatible with this decoder.")
        }
        var updates: [String: MLXArray] = [:]
        for (index, layer) in decoder.layers.enumerated() {
            for (kind, attention) in [("selfAttn", layer.selfAttn), ("crossAttn", layer.crossAttn)] {
                for (name, base) in projections(in: attention) {
                    guard !(base is TrainingLoRALinear) else {
                        throw AdapterTrainingError.invalid("Load a fresh base decoder before applying an adapter.")
                    }
                    let prefix = "layers.\(index).\(kind).\(name)."
                    let (output, input) = base.shape
                    for (suffix, shape) in [("loraA", [rank, input]), ("loraB", [output, rank])] {
                        let key = prefix + suffix
                        updates[key] = try validated(tensors["decoder." + key], key: key, shape: shape)
                    }
                }
            }
        }
        guard updates.count == tensors.count else {
            throw AdapterTrainingError.invalid("Unexpected tensors in the adapter archive.")
        }
        try install(in: decoder, rank: rank, alpha: alpha, dropout: 0)
        try decoder.update(parameters: .unflattened(updates), verify: [.noUnusedKeys, .shapeMismatch])
        decoder.train(false)
    }

    private static func validated(_ tensor: MLXArray?, key: String, shape: [Int]) throws -> MLXArray {
        guard let tensor, tensor.shape == shape, tensor.dtype == .float32,
              isFinite(tensor).all().item(Bool.self) else {
            throw AdapterTrainingError.invalid("Missing or incompatible adapter tensor \(key).")
        }
        return tensor
    }

    private var factorArrays: [String: MLXArray] {
        Dictionary(uniqueKeysWithValues: decoder.trainableParameters().flattened())
    }

    private lazy var lossAndGradient = valueAndGrad(model: decoder) { (model: AceStepDiTModel, arrays: [MLXArray]) -> [MLXArray] in
        let prediction = model(hiddenStates: arrays[0], contextLatents: arrays[1],
                               timestep: arrays[3], timestepR: arrays[3], encoderHiddenStates: arrays[2])
        return [(prediction.asType(.float32) - arrays[4]).square().mean()]
    }

    /// Supplied noise, timestep and guidance dropout support deterministic comparison with an independent forward.
    /// `dropsCondition` applies to the flow-matching objective only.
    func step(target: MLXArray, context: MLXArray, conditioning: MLXArray,
              noise: MLXArray? = nil, timestep: Float? = nil, dropsCondition: Bool? = nil) throws -> Float {
        try withRandomState(.init(seed: seed &+ UInt64(completedSteps) &+ 1)) {
            try runStep(target: target, context: context, conditioning: conditioning, noise: noise, timestep: timestep,
                        dropsCondition: dropsCondition)
        }
    }

    /// The timestep, the conditioning and the noise for one update, drawn in this order from the update's random state.
    func sample(clean: MLXArray, conditioning: MLXArray, noise: MLXArray?, timestep: Float?,
                        dropsCondition: Bool?) throws -> (time: Float, conditioning: MLXArray, epsilon: MLXArray) {
        switch objective {
        case .turboSchedule:
            let time = timestep ?? schedule[MLXRandom.randInt(Int32(0)..<Int32(schedule.count)).item(Int.self)]
            guard time.isFinite, schedule.contains(where: { abs($0 - time) < 1e-6 }) else {
                throw AdapterTrainingError.invalid("Timestep is outside the eight-step Turbo training schedule.")
            }
            return (time, conditioning, noise?.asType(.float32) ?? MLXRandom.normal(clean.shape))
        case .flowMatching:
            guard let nullCondition else { throw AdapterTrainingError.invalid("This model’s unconditional embedding is missing.") }
            // Upstream draws the guidance dropout first, then the noise, then the timestep.
            let drop = dropsCondition ?? (MLXRandom.uniform(low: 0, high: 1, [1]).item(Float.self) < SoundTrainingObjective.conditionDropout)
            let epsilon = noise?.asType(.float32) ?? MLXRandom.normal(clean.shape)
            let time = timestep ?? sigmoid(MLXRandom.normal([1]) * SoundTrainingObjective.timestepSigma
                                           + SoundTrainingObjective.timestepMu).item(Float.self)
            guard time.isFinite, time > 0, time < 1 else {
                throw AdapterTrainingError.invalid("Timestep is outside the flow-matching training range.")
            }
            let condition = drop ? broadcast(nullCondition.asType(conditioning.dtype), to: conditioning.shape) : conditioning
            return (time, condition, epsilon)
        }
    }

    private func runStep(target: MLXArray, context: MLXArray, conditioning: MLXArray,
                         noise: MLXArray?, timestep: Float?, dropsCondition: Bool?) throws -> Float {
        let config = decoder.config
        guard target.dtype.isFloatingPoint, context.dtype.isFloatingPoint, conditioning.dtype.isFloatingPoint,
              target.ndim == 3, target.shape[0] == 1, target.shape[1] > 0,
              target.shape[2] == config.audioAcousticHiddenDim,
              context.shape == [1, target.shape[1], config.inChannels - config.audioAcousticHiddenDim],
              conditioning.ndim == 3, conditioning.shape[0] == 1, conditioning.shape[1] > 0,
              conditioning.shape[2] == config.encoderHiddenSize,
              noise == nil || noise?.shape == target.shape else {
            throw AdapterTrainingError.invalid("Training requires one unpadded clip and matching conditioning tensors.")
        }
        let clean = target.asType(.float32)
        let (time, condition, epsilon) = try sample(clean: clean, conditioning: conditioning, noise: noise, timestep: timestep,
                                                    dropsCondition: dropsCondition)
        try Task.checkCancellation()
        let dtype = decoder.projIn.weight.dtype
        let noisy = (time * epsilon + (1 - time) * clean).asType(dtype)
        let (loss, rawGradients) = lossAndGradient(decoder, [
            noisy, context.asType(dtype), condition.asType(dtype), MLXArray([time]), epsilon - clean,
        ])
        let (gradients, norm) = clipGradNorm(gradients: rawGradients, maxNorm: 1)
        let lossValue = loss[0].item(Float.self)
        guard lossValue.isFinite, norm.item(Float.self).isFinite else {
            throw AdapterTrainingError.invalid("Nonfinite training loss or gradients. This step was discarded.")
        }
        try Task.checkCancellation()
        // Key moments by projection so a checkpoint can resume AdamW with the same state.
        let step = completedSteps + 1
        let meanCorrection = 1 - pow(Float(0.9), Float(step))
        let varianceCorrection = 1 - pow(Float(0.999), Float(step))
        var updates: [String: MLXArray] = [:]
        let factors = factorArrays
        var updatedMoments: [String: (first: MLXArray, second: MLXArray)] = [:]
        for (name, gradient) in gradients.flattened() {
            guard let factor = factors[name] else {
                throw AdapterTrainingError.invalid("Unexpected trainable tensor \(name).")
            }
            let previous = moments[name]
            let mean = 0.9 * (previous?.first ?? MLXArray.zeros(like: factor)) + 0.1 * gradient
            let variance = 0.999 * (previous?.second ?? MLXArray.zeros(like: factor)) + 0.001 * gradient.square()
            let direction = (mean / meanCorrection) / (sqrt(variance / varianceCorrection) + 1e-8)
            updates[name] = factor * (1 - learningRate * 0.01) - learningRate * direction
            updatedMoments[name] = (mean, variance)
        }
        eval(Array(updates.values) + updatedMoments.values.flatMap { [$0.first, $0.second] })
        try decoder.update(parameters: .unflattened(updates), verify: [.noUnusedKeys, .shapeMismatch])
        moments = updatedMoments
        completedSteps = step
        return lossValue
    }

    /// Annotations describe the version for the library. They never replace the adapter's own keys.
    func saveAdapter(to url: URL, trainingJobID: UUID? = nil, annotations: [String: String] = [:]) throws {
        try save(to: url, checkpoint: false, trainingJobID: trainingJobID, annotations: annotations)
    }
    func saveCheckpoint(to url: URL) throws { try save(to: url, checkpoint: true) }
    func restoreAdapter(from url: URL) throws { try restore(from: url, checkpoint: false) }
    func restoreCheckpoint(from url: URL) throws { try restore(from: url, checkpoint: true) }

    private func save(to url: URL, checkpoint: Bool, trainingJobID: UUID? = nil, annotations: [String: String] = [:]) throws {
        var tensors: [String: MLXArray] = [:]
        for (key, factor) in factorArrays {
            tensors["decoder." + key] = factor
            if checkpoint, let state = moments[key] {
                tensors["adam.first." + key] = state.first
                tensors["adam.second." + key] = state.second
            }
        }
        var metadata = SoundAdapter.header(for: model, checkpoint: checkpoint).merging([
            "baseIdentity": baseIdentity, "rank": String(rank), "alpha": String(alpha),
            "dropout": String(dropout), "learningRate": String(learningRate), "steps": String(completedSteps), "seed": String(seed),
        ]) { own, _ in own }
        if let trainingJobID { metadata["trainingJobID"] = trainingJobID.uuidString }
        metadata.merge(annotations) { own, _ in own }
        try MLX.saveToData(arrays: tensors, metadata: metadata).write(to: url, options: .atomic)
    }

    private func restore(from url: URL, checkpoint: Bool) throws {
        let (tensors, meta) = try MLX.loadArraysAndMetadata(url: url)
        // Fast checkpoints and versions written before other models could be tuned keep resuming and continuing.
        let fileModel = checkpoint ? SoundAdapter.checkpointModel(in: meta) : SoundAdapter.model(in: meta)
        guard fileModel == model, meta["baseIdentity"] == baseIdentity, meta["rank"].flatMap(Int.init) == rank,
              meta["alpha"].flatMap(Float.init) == alpha, let steps = meta["steps"].flatMap(Int.init),
              (0..<Int.max).contains(steps),
              !checkpoint || (meta["dropout"].flatMap(Float.init) == dropout
                && meta["learningRate"].flatMap(Float.init) == learningRate && meta["seed"].flatMap(UInt64.init) != nil) else {
            throw AdapterTrainingError.invalid("The adapter metadata does not match this base or training configuration.")
        }
        var updates: [String: MLXArray] = [:]
        var restored: [String: (first: MLXArray, second: MLXArray)] = [:]
        var expectedKeys = Set<String>()
        func read(_ key: String, like factor: MLXArray) throws -> MLXArray {
            expectedKeys.insert(key)
            return try Self.validated(tensors[key], key: key, shape: factor.shape)
        }
        for (key, factor) in factorArrays {
            updates[key] = try read("decoder." + key, like: factor)
            if checkpoint && steps > 0 {
                let first = try read("adam.first." + key, like: factor)
                let second = try read("adam.second." + key, like: factor)
                guard second.min().item(Float.self) >= 0 else {
                    throw AdapterTrainingError.invalid("Negative optimizer variance in \(key).")
                }
                restored[key] = (first, second)
            }
        }
        guard expectedKeys == Set(tensors.keys) else {
            throw AdapterTrainingError.invalid("Unexpected tensors in the adapter archive.")
        }
        try decoder.update(parameters: .unflattened(updates), verify: [.noUnusedKeys, .shapeMismatch])
        moments = restored
        if checkpoint, let savedSeed = meta["seed"].flatMap(UInt64.init) { seed = savedSeed }
        completedSteps = checkpoint ? steps : 0
    }
}
