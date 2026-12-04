import Foundation

@main
struct VerifyDecoder {
    struct Fixture: Decodable {
        var latent, context, conditioning, expected: [Float]
        var timestep: Float
        var frames, conditionTokens: Int
    }

    @available(macOS 27.0, *)
    static func main() async throws {
        let args = CommandLine.arguments
        let paired = args.count == 7 && args[4] == "--paired" && ["cpu", "gpu"].contains(args[6])
        guard args.count == 4 || args.count == 5 || paired else {
            throw SafetensorsReader.InvalidTensor("Usage: VerifyDecoder <package> <weights> <fixture.json> [adapter.safetensors | --paired <null-fixture.json> cpu|gpu]")
        }
        let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        let decoder = try await CoreAIDecoder(packageURL: URL(fileURLWithPath: args[1]), weightsURL: URL(fileURLWithPath: args[2]),
                                              adapterURL: args.count == 5 ? URL(fileURLWithPath: args[4]) : nil,
                                              baseIdentity: "verification-fixture",
                                              blockExecution: paired ? (args[6] == "gpu" ? .mappedGPU : .mappedCPU) : .resident,
                                              pairedGuidance: paired)
        if paired {
            let null = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: URL(fileURLWithPath: args[5])))
            guard null.latent == fixture.latent, null.context == fixture.context, null.timestep == fixture.timestep,
                  null.frames == fixture.frames, null.conditionTokens == fixture.conditionTokens,
                  null.conditioning.count == 2048 * null.conditionTokens, null.conditionTokens > 0 else {
                throw SafetensorsReader.InvalidTensor("Unconditional and conditional fixtures must use the same inputs.")
            }
            let token = Array(null.conditioning.prefix(2048))
            guard null.conditioning.indices.allSatisfy({ null.conditioning[$0] == token[$0 % 2048] }) else {
                throw SafetensorsReader.InvalidTensor("Expected repeated unconditional tokens.")
            }
            let result = try await decoder.predictions(latent: fixture.latent, context: fixture.context, conditioning: fixture.conditioning,
                nullToken: token, timestep: fixture.timestep, frames: fixture.frames, conditionTokens: fixture.conditionTokens)
            try check(result.conditional, expected: fixture.expected)
            try check(result.unconditional ?? [], expected: null.expected)
            return
        }
        let actual = try await decoder.predict(latent: fixture.latent, context: fixture.context, conditioning: fixture.conditioning,
                                               timestep: fixture.timestep, frames: fixture.frames, conditionTokens: fixture.conditionTokens)
        try check(actual, expected: fixture.expected)
    }

    static func check(_ actual: [Float], expected reference: [Float]) throws {
        guard !actual.isEmpty, actual.count == reference.count else { throw SafetensorsReader.InvalidTensor("Unexpected output size.") }
        var error: Float = 0
        var sum: Double = 0
        for (value, expected) in zip(actual, reference) {
            let distance = abs(value - expected)
            guard distance.isFinite else { throw SafetensorsReader.InvalidTensor("Nonfinite velocity.") }
            error = max(error, distance)
            sum += Double(distance * distance)
        }
        let rmse = sqrt(sum / Double(actual.count))
        print("Complete velocity prediction (\(actual.count) values). Max error \(error), RMSE \(rmse)")
        guard error < 0.003 && rmse < 0.0005 else { throw SafetensorsReader.InvalidTensor("Velocity parity failed.") }
    }
}
