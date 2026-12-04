import Foundation

/// ACE-Step SFT/Base APG, reducing over time independently for each acoustic channel.
struct AdaptivePromptGuidance {
    private var previous: [Float] = []

    mutating func apply(conditional: [Float], unconditional: [Float], scale: Float) -> [Float] {
        let channels = 64
        if previous.isEmpty { previous = [Float](repeating: 0, count: conditional.count) }
        var norm = [Float](repeating: 0, count: channels)
        var dot = norm
        var sourceNorm = norm
        for i in conditional.indices {
            let channel = i % channels
            let difference = conditional[i] - unconditional[i] - 0.75 * previous[i]
            previous[i] = difference
            norm[channel] += difference * difference
            dot[channel] += difference * conditional[i]
            sourceNorm[channel] += conditional[i] * conditional[i]
        }
        let clip = norm.map { 2.5 / max(2.5, sqrt($0)) }
        var result = conditional
        for i in conditional.indices {
            let channel = i % channels
            let parallel = (dot[channel] / (sourceNorm[channel] + 1e-8)) * conditional[i]
            result[i] += (scale - 1) * clip[channel] * (previous[i] - parallel)
        }
        return result
    }
}
