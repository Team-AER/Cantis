import Foundation

/// A shared, row-major starting latent for renders and listening comparisons.
/// Keep this sequence stable when moving between inference backends.
enum DiffusionNoise {
    static func samples(count: Int, seed: Int?) -> [Float] {
        var state = seed.map { UInt64(bitPattern: Int64($0)) } ?? UInt64.random(in: .min ... .max)

        // SplitMix64. Midpoints of the 52-bit bins keep both endpoints out
        // of Box–Muller's uniform inputs, including zero before the logarithm.
        func nextUniform() -> Double {
            state &+= 0x9e3779b97f4a7c15
            var value = state
            value = (value ^ (value >> 30)) &* 0xbf58476d1ce4e5b9
            value = (value ^ (value >> 27)) &* 0x94d049bb133111eb
            value ^= value >> 31
            return (Double(value >> 12) + 0.5) * 0x1p-52
        }

        var samples = [Float]()
        samples.reserveCapacity(count)
        while samples.count < count {
            let radius = sqrt(-2 * log(nextUniform()))
            let angle = 2 * Double.pi * nextUniform()
            samples.append(Float(radius * cos(angle)))
            if samples.count < count {
                samples.append(Float(radius * sin(angle)))
            }
        }
        return samples
    }
}
