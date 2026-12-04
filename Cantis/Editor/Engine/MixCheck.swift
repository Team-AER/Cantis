import Accelerate
import AVFAudio
import Foundation

enum MixCheck {
    struct Report: Sendable {
        let hasAudibleSignal: Bool
        let headroom: Headroom?
        let monoLoss: Range<Double>?
        let monoFix: Fix?
        let tones: ToneComparison?
    }

    struct Headroom: Sendable {
        let position: Double
        let attenuationDB: Double
        var fix: Fix { .lowerMix((attenuationDB + 1).rounded(.up)) }
    }

    struct ToneComparison: Sendable {
        let track: String
        let trackID: UUID
        let accompaniment: String?
        let checked: Range<Double>
        let friction: Range<Double>?

        var fix: Fix { .lowerTrack(trackID, by: 3) }
    }

    enum Fix: Sendable, Equatable {
        case lowerMix(Double)
        case lowerTrack(UUID, by: Double)
        case reversePolarity(UUID)

        var trackID: UUID? {
            switch self {
            case .lowerMix: nil
            case .lowerTrack(let id, _), .reversePolarity(let id): id
            }
        }

        func preview(of original: MixSession) -> MixSession? {
            var mix = original
            switch self {
            case .lowerMix(let decibels):
                for index in mix.tracks.indices { mix.tracks[index].gainDB -= decibels }
            case .lowerTrack(let id, let decibels):
                guard let index = mix.tracks.firstIndex(where: { $0.id == id }) else { return nil }
                mix.tracks[index].gainDB -= decibels
            case .reversePolarity(let id):
                guard let index = mix.tracks.firstIndex(where: { $0.id == id }) else { return nil }
                mix.tracks[index].isPolarityInverted = mix.tracks[index].isPolarityInverted == true ? nil : true
            }
            return mix == original ? nil : mix
        }
    }

    private static let rate = MixSessionStore.sampleRate
    // 200 ms windows allow a brief stereo flourish or isolated transient to pass.
    private static let monoWindow = Int64(rate / 5)
    private static let monoLossLimit = pow(10.0, -6.0 / 10)
    private static let quietPower = pow(10.0, -42.0 / 10)

    static func analyze(_ session: MixSession, selectedID: UUID?, near position: Double,
                        store: MixSessionStore) throws -> Report {
        let reader = try MixTimelineReader(session: session, store: store)
        let tracks = session.audibleTracks
        let spans = merged(tracks.map(\.timelineFrames))
        guard let block = AVAudioPCMBuffer(pcmFormat: reader.format, frameCapacity: AVAudioFrameCount(monoWindow)),
              let channels = block.floatChannelData else { throw MixAudioError.bufferAllocation }

        var highestPeak: Float = 1
        var peakFrame: Int64 = 0
        var hasAudibleSignal = false
        var mono = SustainedPassage(minimumFrames: 3 * monoWindow)
        for span in spans {
            mono.endPassage()
            for frame in stride(from: span.lowerBound, to: span.upperBound, by: Int(monoWindow)) {
                try Task.checkCancellation()
                let end = min(frame + monoWindow, span.upperBound)
                let count = vDSP_Length(end - frame)
                let peak = try reader.read(into: block, at: frame, count: end - frame)
                if peak > highestPeak {
                    highestPeak = peak
                    var index: vDSP_Length = 0
                    var magnitude: Float = 0
                    let side = reader.leftPeak >= reader.rightPeak ? 0 : 1
                    vDSP_maxmgvi(channels[side], 1, &magnitude, &index, count)
                    peakFrame = frame + Int64(index)
                }

                var left: Float = 0
                var right: Float = 0
                var cross: Float = 0
                vDSP_dotpr(channels[0], 1, channels[0], 1, &left, count)
                vDSP_dotpr(channels[1], 1, channels[1], 1, &right, count)
                vDSP_dotpr(channels[0], 1, channels[1], 1, &cross, count)
                let stereoEnergy = Double(left) + Double(right)
                let audible = stereoEnergy / (2 * Double(count)) >= quietPower
                hasAudibleSignal = hasAudibleSignal || peak >= 0.001
                let ratio = audible ? max(0, 0.5 + Double(cross) / stereoEnergy) : 1
                mono.add(frame..<end, qualifies: ratio <= monoLossLimit)
            }
        }

        let headroom = highestPeak > 1
            ? Headroom(position: Double(peakFrame) / rate, attenuationDB: 20 * log10(Double(highestPeak))) : nil
        let monoFix = try mono.best.flatMap { try monoSuggestion(in: session, tracks: tracks, passage: $0, reader: reader, store: store) }
        let tones = try toneComparison(session, tracks: tracks, selectedID: selectedID, near: position, store: store)
        return Report(hasAudibleSignal: hasAudibleSignal, headroom: headroom,
                      monoLoss: mono.best.map(seconds), monoFix: monoFix, tones: tones)
    }

    private static func monoSuggestion(in session: MixSession, tracks: [MixTrack], passage: Range<Int64>,
                                       reader: MixTimelineReader, store: MixSessionStore) throws -> Fix? {
        // Evaluate the beginning of the same passage that the listener will hear first.
        let excerpt = passage.lowerBound..<min(passage.upperBound, passage.lowerBound + 6 * monoWindow)
        let candidates = tracks.filter { $0.timelineFrames.overlaps(excerpt) }
        let isolatedReaders = try candidates.map { track in
            try Task.checkCancellation()
            var isolated = session
            isolated.tracks = [track]
            return try MixTimelineReader(session: isolated, store: store)
        }
        guard let original = AVAudioPCMBuffer(pcmFormat: reader.format, frameCapacity: AVAudioFrameCount(monoWindow)),
              let comparison = AVAudioPCMBuffer(pcmFormat: reader.format, frameCapacity: AVAudioFrameCount(monoWindow)),
              let base = original.floatChannelData, let modified = comparison.floatChannelData else {
            throw MixAudioError.bufferAllocation
        }
        var before = ChannelEnergy()
        var after = Array(repeating: ChannelEnergy(), count: candidates.count)
        for frame in stride(from: excerpt.lowerBound, to: excerpt.upperBound, by: Int(monoWindow)) {
            try Task.checkCancellation()
            let count = min(excerpt.upperBound - frame, monoWindow)
            let length = vDSP_Length(count)
            let peak = try reader.read(into: original, at: frame, count: count)
            before.add(base, count: length, peak: peak)
            for (index, isolated) in isolatedReaders.enumerated() {
                try Task.checkCancellation()
                _ = try isolated.read(into: comparison, at: frame, count: count)
                // Subtract twice the track's affected samples to flip their contribution to the full mix.
                var reversal: Float = -2
                vDSP_vsma(modified[1], 1, &reversal, base[1], 1, modified[1], 1, length)
                if candidates[index].channelCount == 1 {
                    vDSP_vsma(modified[0], 1, &reversal, base[0], 1, modified[0], 1, length)
                } else {
                    modified[0].update(from: base[0], count: Int(count))
                }
                after[index].add(modified, count: length)
            }
        }
        // Require improvement in both absolute mono level and stereo-to-mono loss. Reject
        // a weaker stereo mix or a new overload in the excerpt.
        let factor = pow(10.0, 3.0 / 10)
        let minimumMono = Double(excerpt.count) * quietPower
        let winner = after.indices.filter { index in
            let result = after[index]
            return result.folded >= max(minimumMono, before.folded * factor)
                && result.stereo >= before.stereo / factor
                && result.folded / result.stereo >= factor * before.folded / before.stereo
                && result.peak <= max(1, before.peak) + 0.000_001
        }.max { after[$0].folded / after[$0].stereo < after[$1].folded / after[$1].stereo }
        return winner.map { .reversePolarity(candidates[$0].id) }
    }

    private struct ChannelEnergy {
        var stereo = 0.0
        var folded = 0.0
        var peak: Float = 0

        mutating func add(_ channels: UnsafePointer<UnsafeMutablePointer<Float>>, count: vDSP_Length, peak: Float? = nil) {
            var left: Float = 0, right: Float = 0, cross: Float = 0
            vDSP_dotpr(channels[0], 1, channels[0], 1, &left, count)
            vDSP_dotpr(channels[1], 1, channels[1], 1, &right, count)
            vDSP_dotpr(channels[0], 1, channels[1], 1, &cross, count)
            let sum = Double(left) + Double(right)
            stereo += sum / 2
            folded += max(0, (sum + 2 * Double(cross)) / 4)
            if let peak {
                self.peak = max(self.peak, peak)
            } else {
                vDSP_maxmgv(channels[0], 1, &left, count)
                vDSP_maxmgv(channels[1], 1, &right, count)
                self.peak = max(self.peak, left, right)
            }
        }
    }

    private static func toneComparison(_ session: MixSession, tracks: [MixTrack], selectedID: UUID?,
                                       near position: Double, store: MixSessionStore) throws -> ToneComparison? {
        let focus = selectedID == nil ? tracks.first : tracks.first(where: { $0.id == selectedID })
        guard let focus else { return nil }
        let rest = tracks.filter { $0.id != focus.id && $0.timelineFrames.overlaps(focus.timelineFrames) }
        let overlaps = merged(rest.map(\.timelineFrames)).map { $0.clamped(to: focus.timelineFrames) }
            .filter { $0.count >= MixTonalFriction.minimumFrames }
        let playhead = MixSessionStore.frame(min(max(0, position), session.duration))
        guard let nearest = overlaps.min(by: { distance($0, to: playhead) < distance($1, to: playhead) }) else { return nil }

        // Keep the tonal audition local to the playhead, or to the nearest passage with an overlap.
        let limit = MixSessionStore.frame(30)
        let start = max(nearest.lowerBound, min(playhead - limit / 3, nearest.upperBound - limit))
        let checked = start..<min(nearest.upperBound, start + limit)
        var isolated = session
        isolated.tracks = [focus]
        var accompaniment = session
        accompaniment.tracks = rest
        let friction = try MixTonalFriction.strongest(in: checked,
                                                     focus: MixTimelineReader(session: isolated, store: store),
                                                     accompaniment: MixTimelineReader(session: accompaniment, store: store))
        return ToneComparison(track: focus.name, trackID: focus.id, accompaniment: rest.count == 1 ? rest[0].name : nil,
                              checked: seconds(checked), friction: friction.map(seconds))
    }

    private static func distance(_ range: Range<Int64>, to frame: Int64) -> Int64 {
        max(range.lowerBound - frame, frame - range.upperBound, 0)
    }

    private static func merged(_ ranges: [Range<Int64>]) -> [Range<Int64>] {
        var result: [Range<Int64>] = []
        for range in ranges.filter({ !$0.isEmpty }).sorted(by: { $0.lowerBound < $1.lowerBound }) {
            if let previous = result.last, previous.upperBound >= range.lowerBound {
                result[result.count - 1] = previous.lowerBound..<max(previous.upperBound, range.upperBound)
            } else {
                result.append(range)
            }
        }
        return result
    }

    private static func seconds(_ frames: Range<Int64>) -> Range<Double> {
        (Double(frames.lowerBound) / rate)..<(Double(frames.upperBound) / rate)
    }
}

/// Keep the longest sustained finding without retaining a list of audio windows.
struct SustainedPassage {
    let minimumFrames: Int64
    private(set) var best: Range<Int64>?
    private var start: Int64?

    init(minimumFrames: Int64) {
        self.minimumFrames = minimumFrames
    }

    mutating func endPassage() { start = nil }

    mutating func add(_ range: Range<Int64>, qualifies: Bool) {
        guard qualifies else { endPassage(); return }
        let first = start ?? range.lowerBound
        start = first
        let length = range.upperBound - first
        if length >= minimumFrames, length > (best.map { $0.upperBound - $0.lowerBound } ?? 0) {
            best = first..<range.upperBound
        }
    }
}
