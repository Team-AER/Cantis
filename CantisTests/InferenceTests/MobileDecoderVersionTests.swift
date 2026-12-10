#if canImport(CoreAI)
import Foundation
import XCTest
@testable import Cantis

/// Opt-in, with real weights: the fixed iPhone and iPad decoder graph applies a version made on the Mac exactly as the
/// Mac's own graph does, binding the memory-mapped checkpoint and resident factors through its `adapted` entry point.
///
/// Set `CANTIS_TEST_MODEL_DIRECTORY` to a Detailed or Fast weights folder with its `coreai` pack, `CANTIS_TEST_MODEL`
/// to `sft` or `turbo`, and `CANTIS_TEST_VERSION` to a version file made on it.
@available(macOS 27, *)
final class MobileDecoderVersionTests: XCTestCase {
    func testMobileGraphAppliesAMacVersionLikeTheMacGraph() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let folder = env["CANTIS_TEST_MODEL_DIRECTORY"], let version = env["CANTIS_TEST_VERSION"],
              let model = env["CANTIS_TEST_MODEL"].flatMap(DiTVariant.init(rawValue:)) else {
            throw XCTSkip("Set CANTIS_TEST_MODEL_DIRECTORY, CANTIS_TEST_MODEL and CANTIS_TEST_VERSION to compare the decoders.")
        }
        let weights = URL(fileURLWithPath: folder)
        let checkpoint = weights.appending(path: "dit/dit_weights.safetensors")
        let versionURL = URL(fileURLWithPath: version)
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let mobilePackage = repository.appending(path: "CantisMobile/Decoders/15s")
        let macPackage = weights.appending(path: "coreai/dit/CoreAIDecoder")

        // The version's base identity is the installed checkpoint's SHA-256, the check iPhone and iPad make too.
        let identity = try ModelIdentity.digest(of: checkpoint)
        let choice = SoundAdapterChoice(soundName: "Sound check", versionName: "Version 1", url: versionURL, model: model)
        try choice.check(baseIdentity: identity)

        let frames = 375, tokens = 48
        var generator = SeededGenerator(seed: 11)
        func noise(_ count: Int, _ scale: Float) -> [Float] {
            (0..<count).map { _ in scale * Float.random(in: -1...1, using: &generator) }
        }
        let latent = noise(frames * 64, 1), context = noise(frames * 128, 0.5), conditioning = noise(tokens * 2048, 0.4)
        func velocity(_ decoder: CoreAIDecoder) async throws -> [Float] {
            try await decoder.predict(latent: latent, context: context, conditioning: conditioning, timestep: 0.6,
                                      frames: frames, conditionTokens: tokens)
        }
        let mac = try await CoreAIDecoder(packageURL: macPackage, weightsURL: checkpoint, adapterURL: versionURL,
                                          adapterModel: model, baseIdentity: identity)
        let macVelocity = try await velocity(mac)
        let mobile = try await CoreAIDecoder(packageURL: mobilePackage, weightsURL: checkpoint, adapterURL: versionURL,
                                             adapterModel: model, baseIdentity: identity, blockExecution: .mappedCPU)
        let mobileVelocity = try await velocity(mobile)
        let plain = try await CoreAIDecoder(packageURL: mobilePackage, weightsURL: checkpoint, baseIdentity: "",
                                            blockExecution: .mappedCPU)
        let plainVelocity = try await velocity(plain)

        func rms(_ a: [Float], _ b: [Float]) -> Float {
            sqrt(zip(a, b).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) } / Float(a.count))
        }
        let scale = sqrt(macVelocity.reduce(0) { $0 + $1 * $1 } / Float(macVelocity.count))
        let graphs = rms(macVelocity, mobileVelocity), effect = rms(mobileVelocity, plainVelocity)
        print("MOBILE DECODER \(model.rawValue): velocity RMS \(scale), Mac vs mobile graph RMS difference \(graphs), version effect RMS \(effect)")
        XCTAssertTrue(mobileVelocity.allSatisfy(\.isFinite))
        XCTAssertLessThan(graphs / scale, 0.02, "The mobile graph applies the version as the Mac graph does.")
        XCTAssertGreaterThan(effect, 5 * graphs, "The version's effect is far larger than the graphs' rounding difference.")

        do {
            _ = try await CoreAIDecoder(packageURL: mobilePackage, weightsURL: checkpoint, adapterURL: versionURL, adapterModel: model,
                                        baseIdentity: identity, blockExecution: .mappedCPU, pairedGuidance: true)
            XCTFail("Paired guidance accepted a version.")
        } catch {}
    }
}

private struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
#endif
