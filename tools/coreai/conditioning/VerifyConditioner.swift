import Foundation

private struct TestFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

@main
struct VerifyConditioner {
    static func main() async {
        do { try await verify() }
        catch {
            FileHandle.standardError.write(Data("\(error)\n".utf8))
            exit(1)
        }
    }

    static func verify() async throws {
        guard CommandLine.arguments.count == 3 else { throw TestFailure("Pass the DiT directory and fixture directory.") }
        let model = URL(filePath: CommandLine.arguments[1])
        let fixtures = URL(filePath: CommandLine.arguments[2])
        let encoder = try await CoreAIConditioner(packageURL: model.appending(path: "CoreAIConditioner"),
                                                  weightsURL: model.appending(path: "dit_weights.safetensors"))
        func read<T: BitwiseCopyable>(_ name: String, as: T.Type) throws -> [T] {
            let d = try Data(contentsOf: fixtures.appending(path: name), options: .mappedIfSafe)
            guard d.count.isMultiple(of: MemoryLayout<T>.stride) else { throw TestFailure("Invalid fixture.") }
            return d.withUnsafeBytes { Array($0.bindMemory(to: T.self)) }
        }
        func check(_ name: String, _ actual: [Float], _ expected: [Float], tolerance: Double) throws {
            guard expected.count == actual.count, !actual.isEmpty else { throw TestFailure("\(name) size mismatch") }
            var error = 0.0, energy = 0.0, peak: Float = 0
            for (a, e) in zip(actual, expected) {
                let d = a - e
                guard d.isFinite else { throw TestFailure("Nonfinite output.") }
                peak = max(peak, abs(d))
                error += Double(d) * Double(d)
                energy += Double(e) * Double(e)
            }
            let relativeRMS = sqrt(error / max(energy, 1e-16))
            print("\(name): \(actual.count) elements, peak absolute error \(peak), relative RMS \(relativeRMS)")
            guard relativeRMS <= tolerance else { throw TestFailure("\(name) exceeded tolerance.") }
        }
        let text = try read("text.f32", as: Float.self)
        let lyrics = try read("lyric.f16", as: Float16.self)
        let timbre = try read("timbre.f32", as: Float.self)
        let packed = try await encoder.condition(text: text, lyricEmbeddings: lyrics, timbre: timbre)
        let reference = try read("packed.f32", as: Float.self)
        let boundary = (lyrics.count / 1024) * 2048
        guard packed.count == reference.count, reference.count == boundary + 2048 + text.count * 2 else {
            throw TestFailure("Packed length differs.")
        }
        try check("lyrics", Array(packed.prefix(boundary)), Array(reference.prefix(boundary)), tolerance: 0.002)
        try check("timbre", Array(packed[boundary..<(boundary + 2048)]), Array(reference[boundary..<(boundary + 2048)]), tolerance: 0.001)
        try check("text", Array(packed.suffix(text.count * 2)), Array(reference.suffix(text.count * 2)), tolerance: 0.001)
        let none = try await encoder.condition(text: [], lyricEmbeddings: [], timbre: [])
        try check("null", none, try read("null.f32", as: Float.self), tolerance: 0)
        // The reference covers the first nine whole groups, so no silence padding is read.
        let source = Array(try read("source.f32", as: Float.self).prefix(45 * 64))
        let hints = try await encoder.coverHints(source: source, silence: [Float](repeating: 0, count: 64))
        try check("cover", hints, try read("cover.f32", as: Float.self), tolerance: 0.001)
    }
}
