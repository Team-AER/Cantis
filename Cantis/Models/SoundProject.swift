import Foundation

struct SoundProject: Codable, Identifiable, Sendable {
    let id: UUID
    var name: String
    var clips: [SoundSourceClip] = []
    var updatedAt: Date = .now

    var trainingClips: [SoundSourceClip] { clips.filter { $0.role == .training } }
}

struct SoundSourceClip: Codable, Identifiable, Sendable {
    static let maximumExcerptDuration: TimeInterval = 12

    enum Role: String, Codable, CaseIterable {
        case training = "Training"
        case holdout = "Holdout"
        case excluded = "Excluded"

        var easyName: String {
            switch self {
            case .training: "Train"
            case .holdout: "Compare"
            case .excluded: "Skip"
            }
        }
    }

    let id: UUID
    let originalName: String
    let fileExtension: String
    let duration: TimeInterval
    let checksum: String
    var caption: String
    var role: Role

    // A missing value is the original first-excerpt recipe used by existing sounds.
    var excerptStart: TimeInterval?
    var trainingStart: TimeInterval { excerptStart ?? 0 }
    var latestExcerptStart: TimeInterval { max(0, duration - Self.maximumExcerptDuration) }
    var excerptDuration: TimeInterval { min(duration, Self.maximumExcerptDuration) }

    func passageLabel(start: TimeInterval) -> String {
        let format = Duration.TimeFormatStyle(pattern: excerptDuration < 1 ? .minuteSecond(padMinuteToLength: 1, fractionalSecondsLength: 2) : .minuteSecond)
        return "\(Duration.seconds(start).formatted(format))–\(Duration.seconds(start + excerptDuration).formatted(format))"
    }

    var usageSummary: String {
        let format = Duration.TimeFormatStyle(pattern: duration < 1 ? .minuteSecond(padMinuteToLength: 1, fractionalSecondsLength: 2) : .minuteSecond)
        let length = Duration.seconds(duration).formatted(format)
        switch role {
        case .training where latestExcerptStart > 0: return "Training · \(passageLabel(start: trainingStart)) of \(length)"
        case .training: return "Training · \(length)"
        case .holdout: return "For comparison · \(length)"
        case .excluded: return "Skipped · \(length)"
        }
    }

    var filename: String { fileExtension.isEmpty ? id.uuidString : "\(id.uuidString).\(fileExtension)" }
}
