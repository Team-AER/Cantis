import CoreAI
import Foundation

private struct Fixture: Decodable {
    let shape: [Int]
    let input: [Float]
    let expected: [Float]
}

private struct VerificationError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

@main
struct VerifyRMSNorm {
    static func main() async {
        do {
            try await verify()
        } catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8))
            exit(1)
        }
    }

    private static func verify() async throws {
        guard CommandLine.arguments.count == 2 else {
            throw VerificationError("Usage: VerifyRMSNorm <export directory>")
        }
        let folder = URL(filePath: CommandLine.arguments[1], directoryHint: .isDirectory)
        let fixture = try JSONDecoder().decode(Fixture.self, from: Data(contentsOf: folder.appending(path: "fixture.json")))
        guard fixture.shape == [1, 4, 1024],
              fixture.input.count == 4096, fixture.expected.count == 4096 else {
            throw VerificationError("Invalid input or reference shape.")
        }

        let model = try await AIModel(contentsOf: folder.appending(path: "InputNorm.aimodel"))
        guard let function = try model.loadFunction(named: "main") else {
            throw VerificationError("Missing normalization function.")
        }
        let hidden = NDArray(scalars: fixture.input.map { Float16($0) }, shape: fixture.shape)
        var outputs = try await function.run(inputs: ["hidden": hidden])
        guard let result = outputs.remove("normalized")?.ndArray,
              result.shape == fixture.shape, result.scalarType == .float16 else {
            throw VerificationError("Unexpected inference output.")
        }

        let view = result.view(as: Float16.self)
        var maxAbsoluteError: Float = 0
        for token in 0..<fixture.shape[1] {
            for channel in 0..<fixture.shape[2] {
                let expected = fixture.expected[token * fixture.shape[2] + channel]
                let predicted = Float(view[scalarAt: [0, token, channel]])
                let error = abs(predicted - expected)
                guard error.isFinite, error <= 0.0001 + 0.002 * abs(expected) else {
                    throw VerificationError("Mismatch at token \(token), channel \(channel): \(predicted), expected \(expected).")
                }
                maxAbsoluteError = max(maxAbsoluteError, error)
            }
        }
        print("Qwen3 input RMSNorm passed for \(fixture.expected.count) FP16 elements. Maximum absolute error: \(maxAbsoluteError)")
    }
}
