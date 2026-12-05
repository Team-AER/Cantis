import Foundation

struct MixSession: Codable, Equatable, Identifiable, Sendable {
    var id = UUID()
    var title: String
    var tracks: [MixTrack] = []

    init(title: String = "Untitled mix") {
        self.title = title
    }

    var duration: Double {
        tracks.map { $0.offset + $0.duration }.max() ?? 0
    }

    var audibleTracks: [MixTrack] {
        let hasSolo = tracks.contains(where: \.isSolo)
        return tracks.filter { !$0.isMuted && (!hasSolo || $0.isSolo) }
    }
}

/// Positions and trim boundaries are seconds on the timeline and source respectively.
struct MixTrack: Codable, Equatable, Identifiable, Sendable {
    var id = UUID()
    var name: String
    let assetID: UUID
    let sourceDuration: Double
    // A linked stereo track shares the source and its channel waveforms with its split lanes.
    var channels: [Int]
    var channelPeaks: [[Float]]
    var trimStart = 0.0
    var trimEnd: Double
    var offset = 0.0
    var gainDB = 0.0
    var pan = 0.0
    var isMuted = false
    var isSolo = false
    // A mono clip inverts its single channel. A stereo clip inverts its right channel.
    var isPolarityInverted: Bool? = nil
    /// True for a lane separation made from another, so Storage can show stems on their own.
    var isStem: Bool? = nil

    var channelCount: Int { channels.count }
    var duration: Double { max(0, trimEnd - trimStart) }

    var timelineFrames: Range<Int64> {
        let first = MixSessionStore.frame(offset)
        let length = max(0, MixSessionStore.frame(trimEnd) - MixSessionStore.frame(trimStart))
        return first..<(first + length)
    }

    var peaks: [Float] {
        guard let first = channelPeaks.first else { return [] }
        guard channelPeaks.count == 2 else { return first }
        return zip(first, channelPeaks[1]).map(max)
    }

    /// Start the new part below the reference's active peaks while leaving both recordings untouched.
    func initialLayerGain(against reference: Self) -> Double {
        let margin = 8.0
        guard let original = reference.activePeak, let layer = activePeak else { return -margin }
        let relative = 20 * log10(Double(original) / Double(layer))
        return min(0, max(-60, reference.gainDB + relative - margin))
    }

    private var activePeak: Float? {
        let envelope = peaks
        guard !envelope.isEmpty, sourceDuration > 0 else { return nil }
        let count = Double(envelope.count)
        let first = max(0, min(envelope.count, Int(trimStart / sourceDuration * count)))
        let end = max(first, min(envelope.count, Int(ceil(trimEnd / sourceDuration * count))))
        let active = envelope[first..<end].filter { $0 > 0.001 }.sorted()
        guard !active.isEmpty else { return nil }
        return active[(active.count - 1) * 3 / 4]
    }
}

enum MixAudioError: LocalizedError {
    case emptySource, emptyMix, invalidTrack, missingAudio, unsupportedAudio, bufferAllocation
    case audioOperation(String, Int32)

    var errorDescription: String? {
        switch self {
        case .emptySource: "The file contains no readable audio."
        case .emptyMix: "Add a track to the mix first."
        case .invalidTrack: "A track has an invalid edit range or channel selection."
        case .missingAudio: "The audio for this track is missing from the mix."
        case .unsupportedAudio: "Cantis couldn’t read this audio format. Try a WAV, AIFF, CAF, or M4A file."
        case .bufferAllocation: "There isn’t enough memory to process this audio."
        case let .audioOperation(operation, status): "\(operation) failed (audio error \(status))."
        }
    }
}
