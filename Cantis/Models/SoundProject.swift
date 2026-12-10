import Foundation

struct SoundProject: Codable, Identifiable, Sendable {
    let id: UUID
    var name: String
    var clips: [SoundSourceClip] = []
    var updatedAt: Date = .now
    /// Every pressing of this sound, newest first.
    var versions: [SoundVersion] = []
    /// The version Cantis offers first: the one made active most recently, whatever its model. Setting it also makes
    /// it the active version for its own model, so callers that know one active version keep working.
    var activeVersionID: UUID? {
        didSet {
            if let version = version(activeVersionID), let model = version.knownModel { activeVersionIDs[model.rawValue] = version.id }
        }
    }
    /// The active version for each model a sound is tuned for, by model raw value. A model with no entry, or whose
    /// entry names a version that has gone, uses its newest version.
    var activeVersionIDs: [String: UUID] = [:]
    /// How many versions this sound has ever pressed, so a deleted "Version 3" is never reissued.
    var pressings = 0

    var trainingClips: [SoundSourceClip] { clips.filter { $0.role == .training } }
    var activeVersion: SoundVersion? { versions.first { $0.id == activeVersionID } ?? versions.first }
    var nextVersionNumber: Int { max(pressings, versions.map(\.number).max() ?? 0) + 1 }
    var nextVersionName: String { SoundVersion.defaultName(nextVersionNumber) }

    func version(_ id: UUID?) -> SoundVersion? { id.flatMap { id in versions.first { $0.id == id } } }

    /// This sound's versions for one model, newest first. Versions made for a model this build doesn't know never match.
    func versions(for model: DiTVariant) -> [SoundVersion] { versions.filter { $0.knownModel == model } }

    /// The models this sound has at least one usable version for.
    var tunedModels: Set<DiTVariant> { Set(versions.compactMap(\.knownModel)) }

    /// The version a render on `model` uses unless the musician picks another: the model's chosen active version,
    /// else the overall active version when it was made for `model`, else the newest version made for `model`.
    func activeVersion(for model: DiTVariant) -> SoundVersion? {
        if let id = activeVersionIDs[model.rawValue], let chosen = version(id), chosen.knownModel == model { return chosen }
        if let active = version(activeVersionID), active.knownModel == model { return active }
        return versions.first { $0.knownModel == model }
    }

    /// Make `id` the active version for its model and the one Cantis offers first.
    mutating func activate(_ id: UUID) {
        guard version(id) != nil else { return }
        activeVersionID = id
    }
}

extension SoundSelection {
    /// The sound with all its versions' files. `chosen` is the version the musician picked, if any.
    init(project: SoundProject, chosen: UUID? = nil, url: (UUID) -> URL) {
        var active: [String: UUID] = [:]
        for model in SoundAdapter.tunableModels {
            if let version = project.activeVersion(for: model) { active[model.rawValue] = version.id }
        }
        self.init(id: project.id, name: project.name,
                  versions: project.versions.compactMap { version in
                      version.knownModel.map { .init(id: version.id, name: version.name, model: $0, url: url(version.id)) }
                  },
                  chosenVersionID: chosen.flatMap { project.version($0)?.id }, activeVersionIDs: active)
    }
}

extension SoundProject {
    private enum CodingKeys: String, CodingKey {
        case id, name, clips, updatedAt, versions, activeVersionID, activeVersionIDs = "activeVersions", pressings
    }

    /// Sounds saved before versions existed have no version keys. Their adapter is
    /// migrated by the library store the next time it lists the sound.
    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(UUID.self, forKey: .id)
        name = try values.decode(String.self, forKey: .name)
        clips = try values.decodeIfPresent([SoundSourceClip].self, forKey: .clips) ?? []
        updatedAt = try values.decodeIfPresent(Date.self, forKey: .updatedAt) ?? .now
        versions = try values.decodeIfPresent([SoundVersion].self, forKey: .versions) ?? []
        activeVersionID = try values.decodeIfPresent(UUID.self, forKey: .activeVersionID)
        activeVersionIDs = (try? values.decodeIfPresent([String: UUID].self, forKey: .activeVersionIDs)) ?? [:]
        // A sound saved before per-model choices had one active version: it stays active for its model.
        if let version = version(activeVersionID), let model = version.knownModel, activeVersionIDs[model.rawValue] == nil {
            activeVersionIDs[model.rawValue] = version.id
        }
        pressings = try values.decodeIfPresent(Int.self, forKey: .pressings) ?? versions.count
    }
}

/// One trained adapter of a sound, kept at `Adapter/Versions/<id>.safetensors`.
/// Training facts are fixed when the version is pressed. The musician can rename it and keep a note.
struct SoundVersion: Codable, Identifiable, Sendable, Hashable {
    enum Origin: String, Codable, Sendable {
        case trained, imported, migrated
    }

    struct TrainingClip: Codable, Sendable, Hashable {
        let id: UUID
        let name: String
        let caption: String
    }

    let id: UUID
    var name: String
    var note = ""
    /// The press number. It picks the label colour and the default name, and never repeats within a sound.
    var number = 0
    let createdAt: Date
    var steps: Int
    var learningRate: Double
    var rank: Int
    var alpha: Double
    var clips: [TrainingClip] = []
    var finalLoss: Double?
    /// The training loss, averaged into at most `lossCurvePoints` samples.
    var lossCurve: [Double] = []
    /// The version this one continued training from.
    var parentID: UUID?
    var origin: Origin = .trained
    /// The built-in model this version tunes. Versions saved before a sound could tune more than one model were all
    /// made on Fast. For a version made for a model this build doesn't know (`isForUnknownModel`), this is only a
    /// placeholder: use `knownModel`, which is nil for it.
    var model: DiTVariant = .turbo
    /// The model name as saved, when this build doesn't know it (a newer model, or one it can't tune). It is written
    /// back unchanged, so the version round-trips through sync and the library intact.
    var unknownModelName: String? = nil

    /// The model this version can be used with, or nil when it was made for a model this build doesn't know.
    var knownModel: DiTVariant? { unknownModelName == nil ? model : nil }
    /// True when the version was made for a model this build doesn't know. Show it as "made for a model this version
    /// of Cantis doesn't know" and never offer it for a render.
    var isForUnknownModel: Bool { unknownModelName != nil }
    /// The model name exactly as saved and written: the known model's raw value, or the unknown name.
    var modelName: String { unknownModelName ?? model.rawValue }

    static let lossCurvePoints = 48
    static let maximumNameLength = 120
    static let maximumNoteLength = 2_000
    static let maximumClips = 64
    static let maximumLoss = 1e6

    /// A record from a file is someone else's data. Keep it within the sizes and ranges this app
    /// writes, take the adapter's shape from its validated header, and drop values that can't be drawn.
    func bounded(rank: Int, alpha: Double) -> SoundVersion {
        var value = self
        value.name = String(name.trimmingCharacters(in: .whitespacesAndNewlines).prefix(Self.maximumNameLength))
        value.note = String(note.trimmingCharacters(in: .whitespacesAndNewlines).prefix(Self.maximumNoteLength))
        value.steps = SoundTrainingRecipe.stepRange.contains(steps) ? steps : 0
        value.learningRate = learningRate.isFinite && (1e-6...1e-2).contains(learningRate) ? learningRate : SoundTrainingRecipe.defaultLearningRate
        value.rank = rank
        value.alpha = alpha
        value.clips = clips.prefix(Self.maximumClips).map {
            TrainingClip(id: $0.id, name: String($0.name.prefix(255)), caption: String($0.caption.prefix(1_000)))
        }
        value.finalLoss = finalLoss.flatMap { $0.isFinite && (0...Self.maximumLoss).contains($0) ? $0 : nil }
        value.lossCurve = Self.resample(lossCurve.filter { $0.isFinite && (0...Self.maximumLoss).contains($0) })
        return value
    }

    /// Average a curve into at most `lossCurvePoints` samples.
    static func resample(_ values: [Double]) -> [Double] {
        guard values.count > lossCurvePoints else { return values }
        return (0..<lossCurvePoints).map { bucket in
            let lower = bucket * values.count / lossCurvePoints
            let upper = max(lower + 1, (bucket + 1) * values.count / lossCurvePoints)
            let slice = values[lower..<upper]
            return slice.reduce(0, +) / Double(slice.count)
        }
    }

    static func defaultName(_ number: Int) -> String { "Version \(number)" }

    /// Losses from a run, bucketed into an even curve. A single step's loss depends on its random
    /// timestep, so the final loss is the mean of the last tenth of the run.
    static func summarize(_ losses: [Float]) -> (final: Double?, curve: [Double]) {
        let values = losses.map(Double.init).filter(\.isFinite)
        guard !values.isEmpty else { return (nil, []) }
        let tail = values.suffix(max(1, values.count / 10))
        let final = tail.reduce(0, +) / Double(tail.count)
        return (final, resample(values))
    }
}

extension SoundVersion {
    private enum CodingKeys: String, CodingKey {
        case id, name, note, number, createdAt, steps, learningRate, rank, alpha, clips, finalLoss, lossCurve, parentID, origin, model
    }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        id = try values.decode(UUID.self, forKey: .id)
        name = try values.decode(String.self, forKey: .name)
        note = try values.decodeIfPresent(String.self, forKey: .note) ?? ""
        number = try values.decodeIfPresent(Int.self, forKey: .number) ?? 0
        createdAt = try values.decodeIfPresent(Date.self, forKey: .createdAt) ?? .now
        steps = try values.decodeIfPresent(Int.self, forKey: .steps) ?? 0
        learningRate = try values.decodeIfPresent(Double.self, forKey: .learningRate) ?? SoundTrainingRecipe.defaultLearningRate
        rank = try values.decodeIfPresent(Int.self, forKey: .rank) ?? SoundTrainingRecipe.rank
        alpha = try values.decodeIfPresent(Double.self, forKey: .alpha) ?? Double(SoundTrainingRecipe.alpha)
        clips = try values.decodeIfPresent([TrainingClip].self, forKey: .clips) ?? []
        finalLoss = try values.decodeIfPresent(Double.self, forKey: .finalLoss)
        lossCurve = try values.decodeIfPresent([Double].self, forKey: .lossCurve) ?? []
        parentID = try values.decodeIfPresent(UUID.self, forKey: .parentID)
        // A newer build may know origins this one doesn't. That must not hide the sound.
        origin = (try? values.decodeIfPresent(Origin.self, forKey: .origin)) ?? .trained
        // An unknown model from a newer build must not hide the sound, nor pass for Fast: keep its name, so it is
        // written back unchanged and never chosen for a render.
        let name = (try? values.decodeIfPresent(String.self, forKey: .model)) ?? DiTVariant.turbo.rawValue
        if let known = DiTVariant(rawValue: name), SoundAdapter.canTune(known) {
            model = known
        } else {
            model = .turbo
            unknownModelName = name
        }
    }

    func encode(to encoder: Encoder) throws {
        var values = encoder.container(keyedBy: CodingKeys.self)
        try values.encode(id, forKey: .id)
        try values.encode(name, forKey: .name)
        try values.encode(note, forKey: .note)
        try values.encode(number, forKey: .number)
        try values.encode(createdAt, forKey: .createdAt)
        try values.encode(steps, forKey: .steps)
        try values.encode(learningRate, forKey: .learningRate)
        try values.encode(rank, forKey: .rank)
        try values.encode(alpha, forKey: .alpha)
        try values.encode(clips, forKey: .clips)
        try values.encodeIfPresent(finalLoss, forKey: .finalLoss)
        try values.encode(lossCurve, forKey: .lossCurve)
        try values.encodeIfPresent(parentID, forKey: .parentID)
        try values.encode(origin, forKey: .origin)
        try values.encode(modelName, forKey: .model)
    }
}

/// The fixed parts of the personal sound recipe and the bounded choices the Advanced studio offers.
enum SoundTrainingRecipe {
    static let rank = SoundAdapter.rank
    static let alpha: Float = SoundAdapter.maximumAlpha
    static let dropout: Float = 0.1
    static let defaultLearningRate = 1e-4
    static let defaultSteps = 40
    static let stepRange = 1...1000

    struct Rate: Identifiable, Hashable {
        let value: Double
        let name: String
        var id: Double { value }
    }

    static let learningRates: [Rate] = [
        Rate(value: 5e-5, name: "Gentle"),
        Rate(value: 1e-4, name: "Balanced"),
        Rate(value: 2e-4, name: "Quick"),
        Rate(value: 4e-4, name: "Bold"),
    ]

    static func rateName(_ value: Double) -> String {
        learningRates.first { abs($0.value - value) < value * 1e-3 }?.name ?? "Custom"
    }

    /// Lower-case scientific notation, as "1e-4", for Advanced details.
    static func rateText(_ value: Double) -> String {
        guard value.isFinite, value > 0 else { return "0" }
        let exponent = Int(floor(log10(value)))
        let mantissa = (value / pow(10, Double(exponent)) * 10).rounded() / 10
        let digits = mantissa == mantissa.rounded() ? String(Int(mantissa)) : String(mantissa)
        return "\(digits)e\(exponent)"
    }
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
