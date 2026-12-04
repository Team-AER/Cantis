import Foundation

/// Frame selection and linear outside-edge fades used by the Turbo repaint sampler.
struct RepaintEnvelope {
    let hard: [Bool]
    let soft: [Float]

    init(ranges: [RepaintRange], frames: Int, fade: Int) {
        var bits = [Bool](repeating: false, count: frames)
        for range in ranges where range.start.isFinite && range.end.isFinite {
            let start = Int(min(Double(frames), max(0, floor(range.start * 25))))
            let end = Int(min(Double(frames), max(0, ceil(range.end * 25))))
            if end > start { for i in start..<end { bits[i] = true } }
        }
        var mask = bits.map { $0 ? Float(1) : 0 }
        var i = 0
        while i < frames, fade > 0 {
            guard bits[i] else { i += 1; continue }
            let left = i
            while i < frames && bits[i] { i += 1 }
            let right = i
            let leading = min(left, fade), trailing = min(frames - right, fade)
            for offset in 0..<leading {
                let index = left - leading + offset
                mask[index] = max(mask[index], Float(offset + 1) / Float(leading + 1))
            }
            for offset in 0..<trailing {
                mask[right + offset] = max(mask[right + offset], Float(trailing - offset) / Float(trailing + 1))
            }
        }
        hard = bits
        soft = mask
    }
}
