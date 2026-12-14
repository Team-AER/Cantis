import Foundation

/// Counter-based Threefry2x32. Index the original full sequence so that a
/// single-token decode uses exactly the same noise as a prefill at that offset.
enum FlashNoise {
    static func uniform(seed: UInt64, count: Int, index: Int) -> Float {
        let k = UInt32(seed >> 32), l = UInt32(truncatingIfNeeded: seed)
        let keys = [k, l, k ^ l ^ 0x1bd11bda]
        let half = (count + 1) / 2
        let position = index % half
        var a = UInt32(position) &+ k
        var b = UInt32((position + half) % count) &+ l
        for round in 0..<5 {
            for r in round.isMultiple(of: 2) ? [13, 15, 26, 6] : [17, 29, 16, 24] {
                a &+= b
                b = ((b << r) | (b >> (32 - r))) ^ a
            }
            a &+= keys[(round + 1) % 3]
            b &+= keys[(round + 2) % 3] &+ UInt32(round + 1)
        }
        return min(Float(index < half ? a : b) / Float(UInt32.max), Float(1).nextDown)
    }

    static func normal(_ count: Int, seed: UInt64, range: Range<Int>? = nil) -> [Float] {
        (range ?? 0..<count).map { i in
            let u = uniform(seed: seed, count: count, index: i)
            let x = Double(2 * u - Float(1).nextDown)
            // Winitzki approximation followed by Newton refinement of erf.
            let t = log1p(-x * x)
            let p = 2 / (.pi * 0.147) + 0.5 * t
            var y = copysign(sqrt(sqrt(p * p - t / 0.147) - p), x)
            for _ in 0..<3 {
                y -= (erf(y) - x) * sqrt(.pi) * 0.5 * exp(y * y)
            }
            return Float(y * sqrt(2.0))
        }
    }
}
