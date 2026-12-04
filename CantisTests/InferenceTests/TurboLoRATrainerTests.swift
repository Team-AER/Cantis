import Foundation
import Metal
import MLX
import MLXNN
import MLXRandom
import XCTest
@testable import Cantis

final class TurboLoRATrainerTests: XCTestCase {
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
        let trainer = try TurboLoRATrainer(decoder: baseline, baseIdentity: "synthetic-turbo",
                                          rank: 2, dropout: 0, learningRate: 0.002)
        let fit: (TurboLoRATrainer) throws -> Float = { trainer in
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
        XCTAssertThrowsError(try TurboLoRATrainer.applyAdapter(from: adapter, baseIdentity: "different", to: inference))
        XCTAssertFalse(inference.layers[0].selfAttn.qProj is TrainingLoRALinear)
        try TurboLoRATrainer.applyAdapter(from: adapter, baseIdentity: "synthetic-turbo", to: inference)
        XCTAssertFalse(inference.training)
        XCTAssertThrowsError(try TurboLoRATrainer.applyAdapter(from: adapter, baseIdentity: "synthetic-turbo", to: inference))
        let actual = inference(hiddenStates: noise, contextLatents: context, timestep: time, timestepR: time,
                               encoderHiddenStates: conditioning)
        let adapted = baseline(hiddenStates: noise, contextLatents: context, timestep: time, timestepR: time,
                               encoderHiddenStates: conditioning)
        XCTAssertLessThan((actual - adapted).abs().max().item(Float.self), 1e-6)

        let resumedDecoder = AceStepDiTModel(config: config)
        try resumedDecoder.update(parameters: .unflattened(MLX.loadArrays(data: base)), verify: .all)
        let resumed = try TurboLoRATrainer(decoder: resumedDecoder, baseIdentity: "synthetic-turbo",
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
        let original = try TurboLoRATrainer(decoder: decoder, baseIdentity: "test-base", rank: 2, dropout: 0.2, seed: 123)
        let resumed = try TurboLoRATrainer(decoder: fresh, baseIdentity: "test-base", rank: 2, dropout: 0.2, seed: 456)
        let target = MLXRandom.normal([1, 7, 4])
        let context = MLXRandom.normal([1, 7, 8])
        let conditioning = MLXRandom.normal([1, 3, 32])
        let update: (TurboLoRATrainer) throws -> Float = { trainer in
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
        try TurboLoRATrainer.applyAdapter(from: adapter, baseIdentity: "verification-fixture", to: reference)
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

    func testRejectsIncorrectTimestepsAndTensorDimensionsBeforeUpdate() throws {
        let trainer = try TurboLoRATrainer(decoder: AceStepDiTModel(config: config),
                                           baseIdentity: "synthetic-turbo", rank: 2)
        let z = MLXArray.zeros([1, 3, 4])
        let c = MLXArray.zeros([1, 3, 8])
        let e = MLXArray.zeros([1, 3, 32])
        XCTAssertThrowsError(try trainer.step(target: z, context: c, conditioning: e, timestep: 0.01))
        XCTAssertThrowsError(try trainer.step(target: z, context: z, conditioning: e))
        XCTAssertEqual(trainer.completedSteps, 0)
    }
}
