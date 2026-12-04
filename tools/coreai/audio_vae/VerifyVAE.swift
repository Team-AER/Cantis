import Foundation

private struct VerificationError: Error, CustomStringConvertible {
    var description: String
    init(_ description: String) { self.description = description }
}

@main
struct VerifyVAE {
    static func main() async {
        do { try await check() }
        catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8))
            exit(1)
        }
    }

    private static func floats(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        guard data.count.isMultiple(of: 4) else { throw VerificationError("Invalid float32 fixture.") }
        return data.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
    }

    private static func check() async throws {
        guard CommandLine.arguments.count >= 4 else { throw VerificationError("Pass VAE directory, fixtures, and frame counts.") }
        let base = URL(filePath: CommandLine.arguments[1])
        let fixture = URL(filePath: CommandLine.arguments[2])
        let codec = try await CoreAIAudioVAE(packageURL: base.appending(path: "CoreAIAudioVAE"),
                                             weightsURL: base.appending(path: "vae_weights.safetensors"))
        for count in CommandLine.arguments.dropFirst(3) {
            for name in ["decode", "encode"] {
                let input = try floats(fixture.appending(path: "\(name)-\(count)-input.f32"))
                let expected = try floats(fixture.appending(path: "\(name)-\(count)-reference.f32"))
                let output = try await name == "decode" ? codec.decode(input) : codec.encode(input)
                guard output.count == expected.count, !output.isEmpty else { throw VerificationError("Output length differs.") }
                var squaredError = 0.0, squaredSignal = 0.0, peak: Float = 0
                for (actual, reference) in zip(output, expected) {
                    let delta = actual - reference
                    guard delta.isFinite else { throw VerificationError("Nonfinite output.") }
                    squaredError += Double(delta) * Double(delta)
                    squaredSignal += Double(reference) * Double(reference)
                    peak = max(peak, abs(delta))
                }
                let relativeRMS = sqrt(squaredError / max(squaredSignal, 1e-16))
                print("\(name), \(count) frames: max absolute \(peak), relative RMS \(relativeRMS)")
                guard relativeRMS < 0.0001, peak < 0.001 else { throw VerificationError("Parity tolerance exceeded.") }
            }
        }
    }
}
