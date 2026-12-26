#if os(macOS)
import Foundation
import MLX

/// A render snapshots the preference before leaving the main actor. Direct
/// renderer users (training, reference runs) keep the unprocessed PCM.
enum TrebleRestoration {
    @TaskLocal static var enabled = false
    static let filename = "CantisTreble.safetensors"
    static var checkpoint: URL? {
        #if SWIFT_PACKAGE
        let cache = FileManager.default.homeDirectoryForCurrentUser.appending(path: "Library/Caches/CantisBuild")
        let path = ProcessInfo.processInfo.environment["CANTIS_TREBLE_FILE"].map { URL(filePath: $0) }
            ?? cache.appending(path: filename)
        return Bundle.main.url(forResource: filename, withExtension: nil) ?? (FileManager.default.fileExists(atPath: path.path) ? path : nil)
        #else
        return Bundle.main.url(forResource: filename, withExtension: nil)
        #endif
    }

    static func finish(_ input: [Float], progress: @Sendable (GenerationProgress) -> Void) throws -> [Float] {
        guard enabled else { return input }
        try Task.checkCancellation()
        return try Device.withDefaultDevice(.cpu) {
            guard let hz = try cutoff(input) else { return input }
            guard let url = checkpoint else {
                throw NativeEngineError.generationFailed("Treble model missing. Turn off Restore treble in Settings or reinstall Cantis.")
            }
            progress(.restoringTreble)
            return try process(input, cutoff: hz, url: url)
        }
    }

    /// Average both channels over windows spread across the take. A 100 Hz
    /// profile keeps detection bounded even for a ten-minute render.
    static func cutoff(_ input: [Float]) throws -> Int? {
        let count = input.count / 2
        guard count >= 1024, input.count.isMultiple(of: 2) else { return nil }
        let size = 24000
        let windows = min(32, max(1, count / size))
        var samples = [Float]()
        samples.reserveCapacity(windows * size * 2)
        for i in 0..<windows {
            try Task.checkCancellation()
            let start = max(0, count - size) * i / max(1, windows - 1)
            samples.append(contentsOf: input[2 * start..<2 * min(start + size, count)])
        }
        let length = min(size, count)
        let window = MLXArray((0..<length).map { Float(0.5) - 0.5 * cos(2 * Float.pi * Float($0) / Float(length)) })
        let pcm = MLXArray(samples).reshaped(windows, length, 2).transposed(0, 2, 1)
        let spectrum = abs(MLXFFT.rfft(pcm * window, n: size))
        let bands = spectrum[0..., 0..., 0..<(size / 2)].reshaped(-1, 240, 50)
            .mean(axes: [0, 2]).asArray(Float.self)
        guard let peak = bands.max(), peak.isFinite, peak > 1e-7 else { return nil }
        let db = bands.map { 20 * log10(max($0 / peak, 1e-10)) }
        func median(_ range: Range<Int>) -> Float {
            let a = db[range].sorted()
            return (a[2] + a[3]) / 2
        }
        let drops = (80...210).map { median(($0 - 7)..<($0 - 1)) - median(($0 + 1)..<($0 + 7)) }
        for i in 80...210 where db[i + 3] < -40 && drops[i - 80] > 13 {
            if drops[i - 80] == drops[max(0, i - 85)...min(130, i - 75)].max() {
                return i >= 200 ? nil : i * 100
            }
        }
        // A gradual roll-off also qualifies if the tail stays quiet and smooth.
        for i in 80..<200 where db[i] < -61 && db[i...].allSatisfy({ $0 < -54 }) {
            let smooth = (i..<(i + 12)).allSatisfy { j in
                let neighbors = 16 * (db[j - 1] + db[j + 1]) - db[j - 2] - db[j + 2]
                return abs(neighbors - 30 * db[j]) < 22.93
            }
            if smooth { return i * 100 }
        }
        return nil
    }

    static func process(_ input: [Float], cutoff: Int, url: URL) throws -> [Float] {
        try Task.checkCancellation()
        guard cutoff >= 8000, cutoff < 20000, input.count.isMultiple(of: 2), input.count >= 2048 else { return input }
        let model = try TrebleNetwork(url: url, cutoff: cutoff)
        let count = input.count / 2
        let hop = 512
        let block = 512 * hop
        let context = 32 * hop
        var output = input
        var peak: Float = 1
        // Keep a full attention window of context either side. Overlap the
        // residual by a hop and crossfade the two independently sampled tails.
        for start in stride(from: 0, to: count, by: block) {
            try Task.checkCancellation()
            let left = max(0, start - context)
            let right = min(count, start + block + context)
            let pcm = MLXArray(Array(input[(2 * left)..<(2 * right)])).reshaped(-1, 2).T
            let delta = try residual(pcm, model: model, cutoff: cutoff, seed: 1729 + UInt64(start))
            let end = min(count, start + block + hop)
            let values = delta[0..., (start - left)..<(end - left)].T.asArray(Float.self)
            for j in values.indices {
                let index = start * 2 + j
                var sample = input[index] + values[j]
                if start > 0 && j < 2 * hop {
                    let blend = Float(j / 2) / Float(hop)
                    sample = output[index] + blend * (sample - output[index])
                }
                guard sample.isFinite else { throw AudioStorageError.invalidAudio }
                output[index] = sample
                peak = max(peak, abs(sample))
            }
        }
        if peak > 1 {
            for i in output.indices { output[i] /= peak }
        }
        return output
    }

    private static func residual(_ pcm: MLXArray, model: TrebleNetwork, cutoff: Int, seed: UInt64) throws -> MLXArray {
        let length = pcm.dim(1)
        let frames = length / 512 + 1
        let reflected = MLXArray((1...512).reversed().map { Int32($0) })
        let tail = MLXArray((2...513).map { Int32(length - $0) })
        let signal = concatenated([take(pcm, reflected, axis: 1), pcm, take(pcm, tail, axis: 1)], axis: 1)
        let window = MLXArray((0..<1024).map { sin(Float.pi * Float($0) / 1024) })
        let segments = asStrided(signal, [2, frames, 1024], strides: [length + 1024, 512, 1])
        let spec = MLXFFT.rfft(segments * window)[0..., 0..., 0..<512]
        let amp = sqrt(square(abs(spec)).reshaped(2, frames, 128, 4).mean(axes: [0, 3]))
        let predicted = try model.predict(amp, seed: seed)
        let step = Int(Float(cutoff - 500) / 187.5) * 4
        let width = step / 8 * 4
        func carrier(_ shift: Int) -> MLXArray {
            let indices = MLXArray((0..<512).map { Int32(($0 - step + 1024 * width + shift) % width + step - width) })
            let strip = take(spec, indices, axis: 2).reshaped(2, frames, 128, 4)
            return normalized(strip)
        }
        func normalized(_ strip: MLXArray) -> MLXArray {
            let rms = sqrt(square(abs(strip)).mean(axes: [0, 3], keepDims: true))
            return strip / maximum(rms, 1e-7)
        }
        let texture = normalized(carrier(0) + 0.55 * carrier(width / 8 * 4))
        let high = (texture * predicted.reshaped(1, frames, 128, 1)).reshaped(2, frames, 512)
        func taper(_ x: Float) -> Float {
            let a = sin(min(max(x, 0), 1) * Float.pi / 2)
            return a * a
        }
        let weight = MLXArray((0..<512).map { i -> Float in
            let hz = Float(i) * 46.875
            return taper((hz - Float(cutoff)) / 180) * taper((20000 - hz) / 300)
        })
        let change = (high - spec) * weight
        let full = concatenated([change, MLXArray.zeros([2, frames, 1], dtype: .complex64)], axis: 2)
        let wave = MLXFFT.irfft(full) * window
        let a = wave[0..., 0..<(frames - 1), 512...]
        let b = wave[0..., 1..., 0..<512]
        let summed = concatenated([(a + b).reshaped(2, -1), wave[0..., frames - 1, 512...]], axis: 1)
        // Project only the residual, leaving the recorded low frequencies alone.
        let n = 1 << (Int.bitWidth - (length - 1).leadingZeroBitCount)
        let bins = MLXArray(0...(n / 2)).asType(.float32) * (48000 / Float(n))
        let pass = (bins .> Float(cutoff)) .&& (bins .< 20000)
        let delta = MLXFFT.rfft(summed[0..., 0..<length], n: n) * pass
        return MLXFFT.irfft(delta, n: n)[0..., 0..<length]
    }
}
#endif
