import Foundation

private struct TestCase: Decodable { let tokens: [Int]; let encoded, embedded: [Float] }
private struct Mismatch: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

@main
struct VerifyTextEncoder {
    static func main() async {
        do { try await verify() }
        catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8))
            exit(1)
        }
    }

    private static func verify() async throws {
        guard (2...3).contains(CommandLine.arguments.count) else {
            throw Mismatch("Pass the fixture directory, optionally followed by the production text directory.")
        }
        let folder = URL(filePath: CommandLine.arguments[1])
        let production = CommandLine.arguments.count == 3
        let base = production ? URL(filePath: CommandLine.arguments[2]) : folder
        let width = production ? 1024 : 32
        let package = base.appending(path: "CoreAITextEncoder")
        let fixtureURL = folder.appending(path: "cases.json")
        let weights = base.appending(path: "text_weights.safetensors")
        let encoder = try await CoreAITextEncoder(packageURL: package, weightsURL: weights, expectedWidth: width)
        let cases = try JSONDecoder().decode([TestCase].self, from: Data(contentsOf: fixtureURL))
        var maxTextError: Float = 0
        for sample in cases {
            let lyric = try await encoder.embed(sample.tokens)
            guard lyric.map(Float.init) == sample.embedded else { throw Mismatch("Lyric embedding mismatch.") }
            guard !sample.encoded.isEmpty else { continue }
            let text = try await encoder.encode(sample.tokens)
            guard text.count == sample.encoded.count else { throw Mismatch("Text output length differs.") }
            for (value, expected) in zip(text, sample.encoded) {
                let difference = abs(value - expected)
                guard difference.isFinite, difference <= 0.001 + 0.001 * abs(expected) else {
                    throw Mismatch("Text mismatch for \(sample.tokens.count) tokens: \(value), expected \(expected).")
                }
                maxTextError = max(maxTextError, difference)
            }
        }
        let lyricLimit = production ? 2048 : 16
        let token = try await encoder.embed([7])
        let longestLyric = try await encoder.embed(Array(repeating: 7, count: lyricLimit))
        guard longestLyric.count == lyricLimit * width,
              longestLyric.enumerated().allSatisfy({ $0.element == token[$0.offset % width] }) else {
            throw Mismatch("Maximum-length lyric lookup differs from its token embedding.")
        }
        do {
            _ = try await encoder.embed(Array(repeating: 7, count: lyricLimit + 1))
            throw Mismatch("Oversized lyrics unexpectedly succeeded.")
        } catch CoreAITextEncoder.EncoderError.invalidTokens {}
        let prefix = try await encoder.encode([7, 15, 9])
        let extended = try await encoder.encode([7, 15, 9, 27, 34])
        guard zip(prefix, extended).allSatisfy({ abs($0 - $1) < 0.00001 }) else {
            throw Mismatch("Future tokens changed the encoded prefix.")
        }
        for invalid in [[], [-1], [production ? 151669 : 128], Array(repeating: 1, count: production ? 257 : 9)] {
            do {
                _ = try await encoder.encode(invalid)
                throw Mismatch("Invalid input unexpectedly succeeded.")
            } catch CoreAITextEncoder.EncoderError.invalidTokens {}
        }
        do {
            _ = try await CoreAITextEncoder(packageURL: package, weightsURL: fixtureURL, expectedWidth: width)
            throw Mismatch("Different source weights unexpectedly succeeded.")
        } catch CoreAITextEncoder.EncoderError.weightsMismatch {}
        print("Swift Core AI and MLX agree for text and lyrics. Max text error \(maxTextError). Causality, padding, ranges and weight identity passed.")
    }
}
