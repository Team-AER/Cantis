import Foundation
import Metal
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import Cantis

final class SoundLoRATrainerTests: XCTestCase {
    override func setUpWithError() throws {
        try XCTSkipIf(MTLCreateSystemDefaultDevice() == nil, "The native training test requires Metal.")
    }

    private let config = AceStepConfig(hiddenSize: 32, numHeads: 4, numKVHeads: 2, headDim: 8,
                                       intermediateSize: 64, numDiTLayers: 1, audioAcousticHiddenDim: 4,
                                       inChannels: 12, textHiddenDim: 8, freqDim: 16)

    func testFlowStepFreezesBaseAndRoundTripsAdapterAndOptimizer() throws {
        let baseline = AceStepDiTModel(config: config)
        let base = try MLX.saveToData(arrays: Dictionary(uniqueKeysWithValues: baseline.parameters().flattened()))
        let referenceBase = Dictionary(uniqueKeysWithValues: baseline.parameters().flattened().map {
            ($0.0, $0.1.asArray(Float.self))
        })
        let target = MLXRandom.normal([1, 8, 4])
        let context = MLXRandom.normal([1, 8, 8])
        let conditioning = MLXRandom.normal([1, 3, 32])
        let noise = MLXRandom.normal([1, 8, 4])
        let time = MLXArray([0.75 as Float])
        let prediction = baseline(hiddenStates: target * 0.25 + noise * 0.75, contextLatents: context,
                                  timestep: time, timestepR: time, encoderHiddenStates: conditioning)
        let expected = (prediction - (noise - target)).square().mean().item(Float.self)
        let trainer = try SoundLoRATrainer(decoder: baseline, baseIdentity: "synthetic-turbo",
                                          rank: 2, dropout: 0, learningRate: 0.002)
        let fit: (SoundLoRATrainer) throws -> Float = { trainer in
            try trainer.step(target: target, context: context, conditioning: conditioning, noise: noise, timestep: 0.75)
        }
        XCTAssertEqual(try fit(trainer), expected, accuracy: 1e-5)
        XCTAssertEqual(trainer.completedSteps, 1)
        let baseParams = Dictionary(uniqueKeysWithValues: baseline.parameters().flattened())
        for (key, snapshot) in referenceBase {
            XCTAssertEqual(try XCTUnwrap(baseParams[key]).asArray(Float.self), snapshot, key)
        }
        let factors = Dictionary(uniqueKeysWithValues: baseline.trainableParameters().flattened())
        XCTAssertEqual(factors.count, 16)
        XCTAssertEqual(factors["layers.0.selfAttn.kProj.loraB"]?.shape, [16, 2])
        XCTAssertTrue(try XCTUnwrap(factors["layers.0.selfAttn.vProj.loraB"]).abs().max().item(Float.self) > 0)

        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let adapter = folder.appendingPathComponent("adapter.safetensors")
        let checkpoint = folder.appendingPathComponent("checkpoint.safetensors")
        try trainer.saveAdapter(to: adapter)
        try trainer.saveCheckpoint(to: checkpoint)

        let inference = AceStepDiTModel(config: config)
        try inference.update(parameters: .unflattened(MLX.loadArrays(data: base)), verify: .all)
        XCTAssertThrowsError(try SoundLoRATrainer.applyAdapter(from: adapter, baseIdentity: "different", to: inference))
        XCTAssertFalse(inference.layers[0].selfAttn.qProj is TrainingLoRALinear)
        try SoundLoRATrainer.applyAdapter(from: adapter, baseIdentity: "synthetic-turbo", to: inference)
        XCTAssertFalse(inference.training)
        XCTAssertThrowsError(try SoundLoRATrainer.applyAdapter(from: adapter, baseIdentity: "synthetic-turbo", to: inference))
        let actual = inference(hiddenStates: noise, contextLatents: context, timestep: time, timestepR: time,
                               encoderHiddenStates: conditioning)
        let adapted = baseline(hiddenStates: noise, contextLatents: context, timestep: time, timestepR: time,
                               encoderHiddenStates: conditioning)
        XCTAssertLessThan((actual - adapted).abs().max().item(Float.self), 1e-6)

        let resumedDecoder = AceStepDiTModel(config: config)
        try resumedDecoder.update(parameters: .unflattened(MLX.loadArrays(data: base)), verify: .all)
        let resumed = try SoundLoRATrainer(decoder: resumedDecoder, baseIdentity: "synthetic-turbo",
                                         rank: 2, dropout: 0, learningRate: 0.002)
        try resumed.restoreAdapter(from: adapter)
        XCTAssertEqual(resumed.completedSteps, 0)
        let q = try XCTUnwrap(resumedDecoder.layers[0].crossAttn.qProj as? TrainingLoRALinear)
        let x = MLXRandom.normal([1, 3, 32])
        let merged = q.weight + (q.loraB.matmul(q.loraA) * q.gain)
        XCTAssertLessThan((q(x) - matmul(x, merged.T)).abs().max().item(Float.self), 1e-4)
        try resumed.restoreCheckpoint(from: checkpoint)
        XCTAssertEqual(resumed.completedSteps, 1)
        XCTAssertEqual(try fit(trainer), try fit(resumed), accuracy: 1e-5)
        let trained = Dictionary(uniqueKeysWithValues: baseline.trainableParameters().flattened())
        for (key, value) in resumedDecoder.trainableParameters().flattened() {
            XCTAssertLessThan((try XCTUnwrap(trained[key]) - value).abs().max().item(Float.self), 1e-6, key)
        }

        let before = q.loraB.asArray(Float.self)
        let (saved, metadata) = try MLX.loadArraysAndMetadata(url: adapter)
        var malformed = saved
        malformed["decoder.layers.0.crossAttn.qProj.loraA"] = MLXArray.zeros([1, 1])
        try MLX.saveToData(arrays: malformed, metadata: metadata).write(to: adapter)
        XCTAssertThrowsError(try resumed.restoreAdapter(from: adapter))
        XCTAssertEqual(q.loraB.asArray(Float.self), before)
        XCTAssertEqual(resumed.completedSteps, 2)
    }

    func testCheckpointRestoresRandomTimestepNoiseAndDropout() throws {
        let decoder = AceStepDiTModel(config: config)
        let fresh = AceStepDiTModel(config: config)
        let base = try MLX.saveToData(arrays: Dictionary(uniqueKeysWithValues: decoder.parameters().flattened()))
        try fresh.update(parameters: .unflattened(MLX.loadArrays(data: base)), verify: .all)
        let original = try SoundLoRATrainer(decoder: decoder, baseIdentity: "test-base", rank: 2, dropout: 0.2, seed: 123)
        let resumed = try SoundLoRATrainer(decoder: fresh, baseIdentity: "test-base", rank: 2, dropout: 0.2, seed: 456)
        let target = MLXRandom.normal([1, 7, 4])
        let context = MLXRandom.normal([1, 7, 8])
        let conditioning = MLXRandom.normal([1, 3, 32])
        let update: (SoundLoRATrainer) throws -> Float = { trainer in
            try trainer.step(target: target, context: context, conditioning: conditioning)
        }
        let checkpoint = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".safetensors")
        defer { try? FileManager.default.removeItem(at: checkpoint) }
        _ = try update(original)
        try original.saveCheckpoint(to: checkpoint)
        try resumed.restoreCheckpoint(from: checkpoint)
        XCTAssertEqual(try update(original), try update(resumed), accuracy: 1e-6)
        let expected = Dictionary(uniqueKeysWithValues: decoder.trainableParameters().flattened())
        for (key, factor) in fresh.trainableParameters().flattened() {
            XCTAssertLessThan((try XCTUnwrap(expected[key]) - factor).abs().max().item(Float.self), 1e-7, key)
        }
    }

    #if canImport(CoreAI)
    func testCoreAIVelocityMatchesIndependentMLXDecoderWithExternalAdapter() async throws {
        guard #available(macOS 27, *) else { throw XCTSkip("Core AI requires macOS 27.") }
        let env = ProcessInfo.processInfo.environment
        guard let pack = env["CANTIS_TEST_TINY_DECODER_PACKAGE"], let data = env["CANTIS_TEST_TINY_DECODER_FIXTURE"] else {
            throw XCTSkip("Set the tiny decoder package and fixture paths from tools/coreai/dit.")
        }
        struct Fixture: Decodable {
            let latent, context, conditioning: [Float]
            let frames, conditionTokens: Int
            let timestep: Float
        }
        let folder = URL(fileURLWithPath: data)
        let weights = folder.appendingPathComponent("tiny.safetensors")
        let adapter = folder.appendingPathComponent("adapter.safetensors")
        let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: folder.appendingPathComponent("fixture.json")))
        let config = AceStepConfig(hiddenSize: 32, numHeads: 4, numKVHeads: 2, headDim: 8, intermediateSize: 64,
                                   numDiTLayers: 2, audioAcousticHiddenDim: 4, inChannels: 12, freqDim: 16, slidingWindow: 2)
        let reference = AceStepDiTModel(config: config)
        let params = try MLX.loadArrays(url: weights).map { (String($0.key.dropFirst("decoder.".count)), $0.value.asType(.float32)) }
        try reference.update(parameters: .unflattened(params), verify: .all)
        try SoundLoRATrainer.applyAdapter(from: adapter, baseIdentity: "verification-fixture", to: reference)
        let time = MLXArray([fixture.timestep])
        let expected = reference(hiddenStates: MLXArray(fixture.latent, [1, fixture.frames, 4]),
                                 contextLatents: MLXArray(fixture.context, [1, fixture.frames, 8]),
                                 timestep: time, timestepR: time,
                                 encoderHiddenStates: MLXArray(fixture.conditioning, [1, fixture.conditionTokens, 32]))
        let core = try await CoreAIDecoder(packageURL: URL(fileURLWithPath: pack), weightsURL: weights,
                                          adapterURL: adapter, baseIdentity: "verification-fixture")
        let velocity = try await core.predict(latent: fixture.latent, context: fixture.context,
                                              conditioning: fixture.conditioning, timestep: fixture.timestep,
                                              frames: fixture.frames, conditionTokens: fixture.conditionTokens)
        XCTAssertLessThan((MLXArray(velocity, expected.shape) - expected).abs().max().item(Float.self), 2e-5)
    }
    #endif

    private var guidedConfig: AceStepConfig {
        AceStepConfig(usesCFGDistillation: false, hiddenSize: 32, numHeads: 4, numKVHeads: 2, headDim: 8, intermediateSize: 64,
                      numDiTLayers: 1, audioAcousticHiddenDim: 4, inChannels: 12, textHiddenDim: 8, freqDim: 16)
    }

    /// Detailed and Exploratory train on any timestep in (0, 1) and, when guidance dropout fires, on the learned null
    /// embedding in place of the whole conditioning, exactly as upstream `forward` builds the loss.
    func testFlowMatchingObjectiveMatchesUpstreamLossWithAndWithoutConditionDropout() throws {
        for model in [DiTVariant.sft, .base] {
            let baseline = AceStepDiTModel(config: guidedConfig)
            let null = MLXRandom.normal([1, 1, 32])
            let target = MLXRandom.normal([1, 6, 4])
            let context = MLXRandom.normal([1, 6, 8])
            let conditioning = MLXRandom.normal([1, 3, 32])
            let noise = MLXRandom.normal([1, 6, 4])
            let t: Float = 0.37
            let time = MLXArray([t])
            func expected(_ condition: MLXArray) -> Float {
                let prediction = baseline(hiddenStates: t * noise + (1 - t) * target, contextLatents: context,
                                          timestep: time, timestepR: time, encoderHiddenStates: condition)
                return (prediction - (noise - target)).square().mean().item(Float.self)
            }
            let dropped = expected(broadcast(null, to: conditioning.shape))
            let kept = expected(conditioning)
            XCTAssertNotEqual(dropped, kept, accuracy: 1e-6)
            let trainer = try SoundLoRATrainer(decoder: baseline, model: model, nullCondition: null,
                                               baseIdentity: "synthetic-\(model.rawValue)", rank: 2, dropout: 0)
            // The factors start with B = 0, so the first update's loss is the frozen model's.
            XCTAssertEqual(try trainer.step(target: target, context: context, conditioning: conditioning, noise: noise,
                                            timestep: t, dropsCondition: true), dropped, accuracy: 1e-5)
            XCTAssertEqual(trainer.objective, .flowMatching)
            XCTAssertEqual(trainer.completedSteps, 1)
        }
    }

    /// The drawn timesteps follow sigmoid(N(-0.4, 1)) and about 15% of updates drop the conditioning.
    func testFlowMatchingDrawsLogitNormalTimestepsAndDropsConditionAtUpstreamRate() throws {
        let null = MLXArray.zeros([1, 1, 32])
        let trainer = try SoundLoRATrainer(decoder: AceStepDiTModel(config: guidedConfig), model: .sft, nullCondition: null,
                                           baseIdentity: "synthetic-sft", rank: 2)
        let conditioning = MLXArray.ones([1, 2, 32])
        var times: [Float] = []
        var drops = 0
        try withRandomState(.init(seed: 7)) {
            for _ in 0..<4000 {
                let draw = try trainer.sample(clean: MLXArray.zeros([1, 1, 4]), conditioning: conditioning, noise: nil,
                                              timestep: nil, dropsCondition: nil)
                times.append(draw.time)
                if draw.conditioning.max().item(Float.self) == 0 { drops += 1 }
            }
        }
        XCTAssertTrue(times.allSatisfy { $0 > 0 && $0 < 1 })
        let mean = times.reduce(0, +) / Float(times.count)
        let median = times.sorted()[times.count / 2]
        // E[sigmoid(N(-0.4, 1))] ≈ 0.414 and its median is sigmoid(-0.4) ≈ 0.401.
        XCTAssertEqual(mean, 0.414, accuracy: 0.015)
        XCTAssertEqual(median, 0.401, accuracy: 0.02)
        XCTAssertEqual(Double(drops) / Double(times.count), 0.15, accuracy: 0.02)
        XCTAssertFalse(times.contains { t in [1, 0.955, 0.9, 0.833, 0.75, 0.643, 0.5, 0.3].contains(t) })
    }

    func testEachModelsVersionAndCheckpointNameTheirModelAndOnlyLoadForIt() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let null = MLXRandom.normal([1, 1, 32])
        let sftDecoder = AceStepDiTModel(config: guidedConfig)
        let base = try MLX.saveToData(arrays: Dictionary(uniqueKeysWithValues: sftDecoder.parameters().flattened()))
        let sft = try SoundLoRATrainer(decoder: sftDecoder, model: .sft, nullCondition: null, baseIdentity: "sft-base",
                                       rank: 2, dropout: 0, learningRate: 0.002, seed: 9)
        _ = try sft.step(target: MLXRandom.normal([1, 5, 4]), context: MLXRandom.normal([1, 5, 8]),
                         conditioning: MLXRandom.normal([1, 3, 32]))
        let adapter = folder.appendingPathComponent("sft.safetensors")
        let checkpoint = folder.appendingPathComponent("sft-checkpoint.safetensors")
        try sft.saveAdapter(to: adapter)
        try sft.saveCheckpoint(to: checkpoint)
        let header = try SafetensorsReader(url: adapter).metadata
        XCTAssertEqual(header["format"], SoundAdapter.format)
        XCTAssertEqual(header["model"], "sft")
        XCTAssertEqual(SoundAdapter.model(in: header), .sft)
        XCTAssertEqual(SoundAdapter.checkpointModel(in: try SafetensorsReader(url: checkpoint).metadata), .sft)

        // A Detailed version loads into the Detailed decoder, and never as Exploratory or Fast.
        let fresh = AceStepDiTModel(config: guidedConfig)
        try fresh.update(parameters: .unflattened(MLX.loadArrays(data: base)), verify: .all)
        XCTAssertThrowsError(try SoundLoRATrainer.applyAdapter(from: adapter, model: .base, baseIdentity: "sft-base", to: fresh))
        try SoundLoRATrainer.applyAdapter(from: adapter, model: .sft, baseIdentity: "sft-base", to: fresh)
        let turbo = AceStepDiTModel(config: config)
        XCTAssertThrowsError(try SoundLoRATrainer.applyAdapter(from: adapter, model: .turbo, baseIdentity: "sft-base", to: turbo))

        // A paused Detailed run resumes only as Detailed.
        let resumedDecoder = AceStepDiTModel(config: guidedConfig)
        try resumedDecoder.update(parameters: .unflattened(MLX.loadArrays(data: base)), verify: .all)
        let resumed = try SoundLoRATrainer(decoder: resumedDecoder, model: .sft, nullCondition: null, baseIdentity: "sft-base",
                                           rank: 2, dropout: 0, learningRate: 0.002)
        try resumed.restoreCheckpoint(from: checkpoint)
        XCTAssertEqual(resumed.completedSteps, 1)
        let otherDecoder = AceStepDiTModel(config: guidedConfig)
        let exploratory = try SoundLoRATrainer(decoder: otherDecoder, model: .base, nullCondition: null, baseIdentity: "sft-base",
                                               rank: 2, dropout: 0, learningRate: 0.002)
        XCTAssertThrowsError(try exploratory.restoreCheckpoint(from: checkpoint))

        // The guided models need their null embedding, and each model's decoder kind must match.
        XCTAssertThrowsError(try SoundLoRATrainer(decoder: AceStepDiTModel(config: guidedConfig), model: .sft, baseIdentity: "x"))
        XCTAssertThrowsError(try SoundLoRATrainer(decoder: AceStepDiTModel(config: config), model: .sft, nullCondition: null, baseIdentity: "x"))
        XCTAssertThrowsError(try SoundLoRATrainer(decoder: AceStepDiTModel(config: guidedConfig), model: .turbo, baseIdentity: "x"))
        XCTAssertThrowsError(try SoundLoRATrainer(decoder: AceStepDiTModel(config: guidedConfig), model: .xlSft,
                                                  nullCondition: null, baseIdentity: "x"))
    }

    /// Fast versions and checkpoints written before other models could be tuned keep loading as Fast.
    func testLegacyFastVersionAndCheckpointStillLoad() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let decoder = AceStepDiTModel(config: config)
        let base = try MLX.saveToData(arrays: Dictionary(uniqueKeysWithValues: decoder.parameters().flattened()))
        let trainer = try SoundLoRATrainer(decoder: decoder, baseIdentity: "fast", rank: 2, dropout: 0)
        _ = try trainer.step(target: MLXRandom.normal([1, 4, 4]), context: MLXRandom.normal([1, 4, 8]),
                             conditioning: MLXRandom.normal([1, 2, 32]))
        func legacy(_ url: URL, checkpoint: Bool) throws {
            if checkpoint { try trainer.saveCheckpoint(to: url) } else { try trainer.saveAdapter(to: url) }
            var (arrays, metadata) = try MLX.loadArraysAndMetadata(url: url)
            metadata["format"] = checkpoint ? SoundAdapter.legacyCheckpointFormat : SoundAdapter.legacyFormat
            metadata["model"] = nil
            try MLX.saveToData(arrays: arrays, metadata: metadata).write(to: url)
            arrays.removeAll()
        }
        let adapter = folder.appendingPathComponent("v1.safetensors")
        let checkpoint = folder.appendingPathComponent("v1-checkpoint.safetensors")
        try legacy(adapter, checkpoint: false)
        try legacy(checkpoint, checkpoint: true)
        XCTAssertEqual(SoundAdapter.model(in: try SafetensorsReader(url: adapter).metadata), .turbo)
        let fresh = AceStepDiTModel(config: config)
        try fresh.update(parameters: .unflattened(MLX.loadArrays(data: base)), verify: .all)
        try SoundLoRATrainer.applyAdapter(from: adapter, baseIdentity: "fast", to: fresh)
        let resumedDecoder = AceStepDiTModel(config: config)
        try resumedDecoder.update(parameters: .unflattened(MLX.loadArrays(data: base)), verify: .all)
        let resumed = try SoundLoRATrainer(decoder: resumedDecoder, baseIdentity: "fast", rank: 2, dropout: 0)
        try resumed.restoreCheckpoint(from: checkpoint)
        XCTAssertEqual(resumed.completedSteps, 1)
    }

    func testRejectsIncorrectTimestepsAndTensorDimensionsBeforeUpdate() throws {
        let trainer = try SoundLoRATrainer(decoder: AceStepDiTModel(config: config),
                                           baseIdentity: "synthetic-turbo", rank: 2)
        let z = MLXArray.zeros([1, 3, 4])
        let c = MLXArray.zeros([1, 3, 8])
        let e = MLXArray.zeros([1, 3, 32])
        XCTAssertThrowsError(try trainer.step(target: z, context: c, conditioning: e, timestep: 0.01))
        XCTAssertThrowsError(try trainer.step(target: z, context: z, conditioning: e))
        XCTAssertEqual(trainer.completedSteps, 0)
    }
}
