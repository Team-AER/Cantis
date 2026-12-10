#if canImport(CoreAI)
import Foundation
import MLX
import XCTest
@testable import Cantis

/// The Core AI decoder applies a version on every path a render can take: resident blocks, blocks mapped from the
/// checkpoint ("Use less memory" on Mac, and iPhone and iPad), and unpaired guidance. Uses the tiny exported decoder
/// and its PyTorch reference from `tools/coreai/dit` (see its README).
@available(macOS 27, *)
final class CoreAIDecoderAdapterTests: XCTestCase {
    private struct Fixture: Decodable {
        let latent, context, conditioning, expected: [Float]
        let frames, conditionTokens: Int
        let timestep: Float
    }

    private var package: URL!
    private var weights: URL!
    private var legacyAdapter: URL!
    private var fixture: Fixture!
    private var scratch: URL!

    override func setUpWithError() throws {
        let env = ProcessInfo.processInfo.environment
        guard let pack = env["CANTIS_TEST_TINY_DECODER_PACKAGE"], let data = env["CANTIS_TEST_TINY_DECODER_FIXTURE"] else {
            throw XCTSkip("Set the tiny decoder package and fixture paths from tools/coreai/dit.")
        }
        package = URL(fileURLWithPath: pack)
        let folder = URL(fileURLWithPath: data)
        weights = folder.appendingPathComponent("tiny.safetensors")
        legacyAdapter = folder.appendingPathComponent("adapter.safetensors")
        fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: folder.appendingPathComponent("fixture.json")))
        scratch = FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-decoder-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let scratch { try? FileManager.default.removeItem(at: scratch) }
    }

    private func predict(_ decoder: CoreAIDecoder, conditioning: [Float]? = nil) async throws -> [Float] {
        try await decoder.predict(latent: fixture.latent, context: fixture.context, conditioning: conditioning ?? fixture.conditioning,
                                  timestep: fixture.timestep, frames: fixture.frames, conditionTokens: fixture.conditionTokens)
    }

    private func maxDifference(_ a: [Float], _ b: [Float]) -> Float {
        zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
    }

    /// The same factors relabelled as a version of `model` in the current format.
    private func version(for model: DiTVariant) throws -> URL {
        let url = scratch.appendingPathComponent("\(model.rawValue).safetensors")
        try SoundVersionArchive.copy(legacyAdapter, to: url, adding: SoundAdapter.header(for: model, checkpoint: false))
        return url
    }

    func testMappedBlocksApplyTheVersionExactlyAsResidentBlocks() async throws {
        let resident = try await CoreAIDecoder(packageURL: package, weightsURL: weights, adapterURL: legacyAdapter,
                                               baseIdentity: "verification-fixture")
        let mapped = try await CoreAIDecoder(packageURL: package, weightsURL: weights, adapterURL: legacyAdapter,
                                             baseIdentity: "verification-fixture", blockExecution: .mappedCPU)
        let plain = try await CoreAIDecoder(packageURL: package, weightsURL: weights, baseIdentity: "", blockExecution: .mappedCPU)
        let a = try await predict(resident)
        let b = try await predict(mapped)
        let without = try await predict(plain)
        XCTAssertLessThan(maxDifference(a, fixture.expected), 2e-4, "Resident blocks match the PyTorch reference.")
        XCTAssertLessThan(maxDifference(b, fixture.expected), 2e-4, "Mapped blocks match the PyTorch reference.")
        XCTAssertLessThan(maxDifference(a, b), 1e-5)
        XCTAssertGreaterThan(maxDifference(b, without), 1e-3, "The version changes the prediction.")
    }

    func testEachModelsVersionLoadsOnlyForItsModel() async throws {
        for model in SoundAdapter.tunableModels {
            let url = try version(for: model)
            let decoder = try await CoreAIDecoder(packageURL: package, weightsURL: weights, adapterURL: url, adapterModel: model,
                                                  baseIdentity: "verification-fixture", blockExecution: .mappedCPU)
            let velocity = try await predict(decoder)
            XCTAssertLessThan(maxDifference(velocity, fixture.expected), 2e-4, model.rawValue)
            for other in SoundAdapter.tunableModels where other != model {
                do {
                    _ = try await CoreAIDecoder(packageURL: package, weightsURL: weights, adapterURL: url, adapterModel: other,
                                                baseIdentity: "verification-fixture")
                    XCTFail("A \(model.rawValue) version loaded for \(other.rawValue).")
                } catch {}
            }
        }
        do {
            _ = try await CoreAIDecoder(packageURL: package, weightsURL: weights, adapterURL: try version(for: .sft), adapterModel: .sft,
                                        baseIdentity: "another-checkpoint")
            XCTFail("A version loaded on another checkpoint.")
        } catch {}
    }

    /// Detailed and Exploratory guide each step with a second, unconditional pass through the same adapted blocks.
    /// The paired block has no adapter inputs, so a decoder can't combine it with a version.
    func testGuidanceWithAVersionTakesASecondAdaptedPass() async throws {
        let url = try version(for: .sft)
        let mapped = try await CoreAIDecoder(packageURL: package, weightsURL: weights, adapterURL: url, adapterModel: .sft,
                                             baseIdentity: "verification-fixture", blockExecution: .mappedCPU)
        XCTAssertFalse(mapped.usesPairedGuidance)
        let width = fixture.conditioning.count / fixture.conditionTokens
        let null = Array(repeating: Array(fixture.conditioning.prefix(width)), count: fixture.conditionTokens).flatMap { $0 }
        let both = try await mapped.predictions(latent: fixture.latent, context: fixture.context, conditioning: fixture.conditioning,
                                                nullToken: nil, timestep: fixture.timestep, frames: fixture.frames,
                                                conditionTokens: fixture.conditionTokens)
        XCTAssertNil(both.unconditional, "Without paired guidance the sampler asks for the unconditional pass itself.")
        let unconditional = try await predict(mapped, conditioning: null)
        let resident = try await CoreAIDecoder(packageURL: package, weightsURL: weights, adapterURL: url, adapterModel: .sft,
                                               baseIdentity: "verification-fixture")
        let residentUnconditional = try await predict(resident, conditioning: null)
        XCTAssertLessThan(maxDifference(unconditional, residentUnconditional), 1e-5)
        XCTAssertTrue(unconditional.allSatisfy(\.isFinite))
        XCTAssertGreaterThan(maxDifference(unconditional, both.conditional), 1e-4)
        do {
            _ = try await CoreAIDecoder(packageURL: package, weightsURL: weights, adapterURL: url, adapterModel: .sft,
                                        baseIdentity: "verification-fixture", blockExecution: .mappedCPU, pairedGuidance: true)
            XCTFail("Paired guidance accepted a version.")
        } catch {}
    }

    /// A version with a valid header but unusable tensors, or an alpha beyond the recipe's, fails as a damaged
    /// version (`SoundAdapterTensorError`), never as a broken decoder pack, on resident and mapped blocks alike.
    func testUnusableVersionTensorsReadAsADamagedVersion() async throws {
        let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: legacyAdapter)
        let key = try XCTUnwrap(arrays.keys.sorted().first)
        var cases: [(String, [String: MLXArray], [String: String])] = []
        var nan = arrays
        nan[key] = MLXArray(Array(repeating: Float.nan, count: arrays[key]!.size), arrays[key]!.shape)
        cases.append(("NaN factor", nan, metadata))
        var half = arrays
        half[key] = arrays[key]!.asType(.float16)
        cases.append(("FP16 factor", half, metadata))
        var misshapen = arrays
        misshapen[key] = MLXArray.zeros([1, 1])
        cases.append(("misshapen factor", misshapen, metadata))
        var renamed = arrays
        renamed["decoder.layers.0.unknown"] = renamed.removeValue(forKey: key)
        cases.append(("missing factor", renamed, metadata))
        cases.append(("alpha beyond the recipe", arrays, metadata.merging(["alpha": "64"]) { _, new in new }))
        for (label, tensors, header) in cases {
            let url = scratch.appendingPathComponent(UUID().uuidString + ".safetensors")
            try MLX.saveToData(arrays: tensors, metadata: header).write(to: url)
            for execution in [CoreAIDecoder.BlockExecution.resident, .mappedCPU] {
                do {
                    _ = try await CoreAIDecoder(packageURL: package, weightsURL: weights, adapterURL: url,
                                                baseIdentity: "verification-fixture", blockExecution: execution)
                    XCTFail("\(label) loaded.")
                } catch is SoundAdapterTensorError {
                } catch {
                    XCTFail("\(label) failed as \(error), not as a damaged version.")
                }
            }
        }
    }
}
#endif
