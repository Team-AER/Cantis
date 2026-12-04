import Accelerate
import AVFAudio
import Foundation

/// Fixed-memory resampling and overlap-add. Only one 7.8-second inference
/// segment and its quarter-segment overlap are live, even on a long recording.
@available(macOS 27.0, *)
enum DemucsFileSeparator {
    #if canImport(CoreAI)
    static func run(_ source: AVAudioFile, model: URL, in directory: URL,
                    progress: @escaping @Sendable (Double) -> Void) async throws -> [URL] {
        let work = directory.appending(path: "Processing", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: work, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: work) }
        let inputURL = work.appending(path: "Input.caf")
        try StemPCM.resample(source.url, channels: source.processingFormat.channelCount, rate: DemucsNetwork.rate, to: inputURL)
        let input = try AVAudioFile(forReading: inputURL)
        let normalization = try statistics(input)
        let components = ["Vocals", "Drums", "Bass"]
        let intermediates = components.map { work.appending(path: $0 + ".caf") }
        let network = try await DemucsNetwork(modelURL: model)
        try await infer(input: input, network: network, mean: normalization.mean, deviation: normalization.deviation,
                        into: intermediates) { progress(0.04 + 0.9 * $0) }
        let urls = components.map { directory.appending(path: $0 + ".caf") } + [directory.appending(path: "Other instruments.caf")]
        var candidates: [AVAudioFile] = []
        for (i, part) in intermediates.enumerated() {
            let converted = work.appending(path: "Converted-" + String(i) + ".caf")
            try StemPCM.resample(part, channels: source.processingFormat.channelCount, rate: source.processingFormat.sampleRate, to: converted)
            candidates.append(try AVAudioFile(forReading: converted))
        }

        // Correct sample-rate rounding at the last frame and allocate any
        // unexplained energy to Other. All four tracks sum to the exact source.
        let outputs = try urls.map { try StemPCM.writer($0, format: source.processingFormat) }
        let length = Int(source.length)
        for offset in stride(from: 0, to: length, by: StemPCM.blockSize) {
            try Task.checkCancellation()
            let count = min(StemPCM.blockSize, length - offset)
            var remaining = try StemPCM.read(source, from: offset, count: count)
            for (i, file) in candidates.enumerated() {
                let data = try StemPCM.read(file, from: offset, count: count)
                for ch in remaining.indices { remaining[ch] = vDSP.subtract(remaining[ch], data[ch]) }
                try StemPCM.write(data, to: outputs[i])
            }
            try StemPCM.write(remaining, to: outputs[3])
            progress(0.94 + 0.06 * Double(offset + count) / Double(length))
        }
        return urls
    }

    private static func statistics(_ input: AVAudioFile) throws -> (mean: Float, deviation: Float) {
        let length = Int(input.length)
        var sum = 0.0, squares = 0.0
        for offset in stride(from: 0, to: length, by: StemPCM.blockSize) {
            try Task.checkCancellation()
            let input = try StemPCM.read(input, from: offset, count: min(StemPCM.blockSize, length - offset))
            let mono = input.count == 1 ? input[0] : vDSP.multiply(0.5, vDSP.add(input[0], input[1]))
            let samples = vDSP.floatToDouble(mono)
            sum += vDSP.sum(samples)
            squares += vDSP.sumOfSquares(samples)
        }
        let mean = sum / Double(max(length, 1))
        let variance = max(0, (squares - mean * sum) / Double(max(1, length - 1)))
        return (Float(mean), Float(sqrt(variance)) + 1e-8)
    }

    private static func infer(input: AVAudioFile, network: DemucsNetwork, mean: Float, deviation: Float,
                              into urls: [URL], progress: (Double) -> Void) async throws {
        let length = Int(input.length), channels = Int(input.processingFormat.channelCount)
        let segment = DemucsNetwork.segment, hop = DemucsNetwork.hop
        let weights: [Float] = (0..<segment).map { Float(min($0 + 1, segment - $0)) * (2 / Float(segment)) }
        let outputs = try urls.map { try StemPCM.writer($0, format: input.processingFormat) }
        var lastWeights: [Float] = []
        var overlap = Array(repeating: Array(repeating: [Float](), count: channels), count: urls.count)
        for offset in stride(from: 0, to: length, by: hop) {
            try Task.checkCancellation()
            let count = min(length - offset, segment), trim = (segment - count) / 2
            // Centre the short final segment on the available surrounding audio.
            // Out-of-file padding is zero in the normalized domain.
            let start = offset - trim
            var block = try StemPCM.read(input, from: start, count: segment)
            let firstReal = max(0, -start), endReal = min(segment, length - start)
            for ch in block.indices {
                block[ch].withUnsafeMutableBufferPointer { p in
                    let base = p.baseAddress! + firstReal
                    var add = -mean, scale = 1 / deviation
                    vDSP_vsadd(base, 1, &add, base, 1, vDSP_Length(endReal - firstReal))
                    vDSP_vsmul(base, 1, &scale, base, 1, vDSP_Length(endReal - firstReal))
                }
            }
            if block.count == 1 { block.append(block[0]) }
            let prediction = try await network.predict(block)
            let advance = min(hop, count)
            var sums = Array(weights.prefix(count))
            for i in lastWeights.indices { sums[i] += lastWeights[i] }
            for s in outputs.indices {
                var ready: [[Float]] = []
                for ch in 0..<channels {
                    let slice = trim..<(trim + count)
                    let predicted = channels == 1
                        ? vDSP.multiply(0.5, vDSP.add(prediction[s][0][slice], prediction[s][1][slice]))
                        : Array(prediction[s][ch][slice])
                    var weighted = vDSP.multiply(predicted, weights.prefix(count))
                    let previous = overlap[s][ch]
                    for i in previous.indices { weighted[i] += previous[i] }
                    overlap[s][ch] = Array(weighted.dropFirst(advance))
                    let combined = vDSP.divide(weighted.prefix(advance), sums.prefix(advance))
                    ready.append(vDSP.add(mean, vDSP.multiply(deviation, combined)))
                }
                try StemPCM.write(ready, to: outputs[s])
            }
            lastWeights = Array(sums.dropFirst(advance))
            progress(Double(offset + advance) / Double(length))
        }
    }
    #endif
}
