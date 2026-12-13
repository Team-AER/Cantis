import Foundation

struct MobileComposition: Codable, Sendable {
    /// The brief for the current mode family. The other family's brief waits in `inactiveBrief`.
    var prompt = ""
    var tagsText = ""
    var lyrics = ""
    var duration: MobilePreset = .short
    var mode: GenerationMode = .text2music {
        didSet {
            // A music brief does not describe an edit to a clip, so each family keeps its own text.
            if oldValue.usesAudio != mode.usesAudio {
                swap(&prompt, &inactiveBrief)
                if mode.usesAudio && profile == .flash {
                    restoreFlash = true
                    profile = .sft
                } else if !mode.usesAudio && restoreFlash == true {
                    profile = .preferred
                    restoreFlash = nil
                }
            }
        }
    }
    /// The brief of the mode family that is not selected: the audio brief while writing from words, and the reverse.
    var inactiveBrief = ""
    var source: MobileAudioInput?
    var reference: MobileAudioInput?
    var coverReference: MobileAudioInput?
    var repaintStart = "0"
    var repaintEnd = "5"
    var seedText = ""
    private var restoreFlash: Bool?
    var profile: MobileRenderProfile = .preferred
    var compute: MobileDecoderCompute = .gpu
    var scheduleShift = 1
    var guidance = DiTVariant.sft.defaultCfgScale
    var repaintFadeFrames = 10
    var repaintInjectionRatio = 0.5
    /// How closely a reimagined take follows its source clip. Read only in cover mode.
    var coverFollow = CoverFollow.standard

    var tags: [String] {
        // Repeats are dropped, ignoring case, so every tag is unique.
        get { Self.tagEntries(in: tagsText) }
        // Written in the same comma-separated form the starter presets use.
        set { tagsText = newValue.joined(separator: ", ") }
    }

    /// Unique tags in comma- or line-separated text, in order of first appearance.
    static func tagEntries(in text: String) -> [String] {
        var seen = Set<String>()
        return text.split(whereSeparator: { $0 == "," || $0.isNewline })
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty && seen.insert($0.lowercased()).inserted }
    }

    mutating func addTags(from text: String) {
        let added = Self.tagEntries(in: text)
        guard !added.isEmpty else { return }
        tags = Self.tagEntries(in: (tags + added).joined(separator: ","))
    }

    var wordsBrief: String { mode.usesAudio ? inactiveBrief : prompt }
    var audioBrief: String { mode.usesAudio ? prompt : inactiveBrief }

    var selectedAudio: MobileAudioInput? {
        if mode.requiresReferAudio { return reference }
        if mode.requiresSourceAudio { return source }
        return nil
    }

    /// Whether the take follows its source clip's length instead of the chosen length.
    var followsSource: Bool { mode == .cover || mode == .repaint }

    /// The decoder slot for this take. A take from a clip uses the smallest slot that holds it.
    var renderPreset: MobilePreset {
        guard followsSource else { return duration }
        let short = Double(MobilePreset.short.rawValue) + 1 / Double(MobileAudioGeometry.sampleRate)
        return (source?.duration ?? 0) <= short ? .short : .long
    }

    var usableSourceDuration: Double { min(source?.duration ?? 0, Double(renderPreset.rawValue)) }

    /// How long the take will be: the clip's usable length for cover and repaint, otherwise the chosen length.
    var takeSeconds: Double { followsSource ? usableSourceDuration : Double(duration.rawValue) }

    var repaintRange: RepaintRange? {
        guard let start = Self.seconds(repaintStart), let end = Self.seconds(repaintEnd),
              start >= 0, end - start + 1e-8 >= MobileAudioGeometry.latentSeconds,
              end <= usableSourceDuration + 1e-8 else { return nil }
        return RepaintRange(start: start, end: end)
    }

    var editableRepaintRange: RepaintRange? {
        let minimum = MobileAudioGeometry.latentSeconds
        guard usableSourceDuration >= minimum else { return nil }
        let start = min(max(0, Self.seconds(repaintStart) ?? 0), usableSourceDuration - minimum)
        let end = min(max(start + minimum, Self.seconds(repaintEnd) ?? min(5, usableSourceDuration)), usableSourceDuration)
        return RepaintRange(start: start, end: end)
    }

    mutating func setRepaintRange(_ range: RepaintRange) {
        let format = FloatingPointFormatStyle<Double>.number.grouping(.never).precision(.fractionLength(0...9))
        repaintStart = range.start.formatted(format)
        repaintEnd = range.end.formatted(format)
    }

    var seed: Int? { Int(seedText.trimmingCharacters(in: .whitespacesAndNewlines)) }

    var validationIssue: String? {
        guard GenerationMode.studioModes.contains(mode) else { return "Choose a supported music task." }
        guard MobileRenderProfile.selectable.contains(profile) else { return "Choose a supported model." }
        if profile == .flash && mode != .text2music { return "Choose Detailed or Fast for a recording." }
        if mode.requiresSourceAudio || mode.requiresReferAudio {
            let label = mode.requiresReferAudio ? "a reference recording" : "a source recording"
            guard let audio = selectedAudio else { return "Choose \(label) to continue." }
            guard audio.isAvailable else { return "The \(mode.requiresReferAudio ? "reference" : "source") recording is unavailable. Choose it again." }
            if mode == .cover, usableSourceDuration < MobileAudioGeometry.coverMinimumSeconds {
                return "Choose a source with at least 0.2 seconds of audio."
            }
            if mode == .repaint {
                guard usableSourceDuration >= MobileAudioGeometry.latentSeconds else {
                    return "Choose a source with at least 0.04 seconds of audio."
                }
                guard repaintRange != nil else {
                    return "Enter a repaint range of at least 0.04 seconds within the first \(Self.display(usableSourceDuration)) seconds."
                }
            }
        }
        if mode == .cover, let coverReference, !coverReference.isAvailable {
            return "The cover’s reference recording is unavailable. Replace it or remove it."
        }
        guard !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !tags.isEmpty else {
            return "Describe your music or add a style tag."
        }
        guard seedText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || seed != nil else {
            return "Enter a whole-number seed or leave it blank for a random seed."
        }
        return nil
    }

    func request(seed: Int) -> GenerationParameters {
        GenerationParameters(prompt: prompt, lyrics: lyrics, tags: tags, duration: takeSeconds,
                             variance: 0.5, seed: seed, mode: mode, variant: profile.variant, numSteps: profile.steps,
                             scheduleShift: Double(scheduleShift),
                             cfgScale: profile.variant.respectsCFG ? guidance : profile.variant.defaultCfgScale,
                             referAudioURL: mode == .cover ? coverReference?.url : (mode.requiresReferAudio ? reference?.url : nil),
                             sourceAudioURL: mode.requiresSourceAudio ? source?.url : nil,
                             repaintMaskRanges: mode.requiresRepaintMask ? repaintRange.map { [$0] } ?? [] : [],
                             repaintCrossfadeFrames: repaintFadeFrames, repaintInjectionRatio: repaintInjectionRatio,
                             coverStrength: mode == .cover ? coverFollow.strength : 1)
    }

    func inputPolicy(for audio: MobileAudioInput, isReference: Bool) -> String {
        let length = renderPreset.rawValue
        if isReference {
            return "Use up to the first \(length) seconds as a reference. The excerpt repeats as needed for sound matching."
        }
        if audio.duration > Double(MobilePreset.long.rawValue) {
            return "The take uses the first \(MobilePreset.long.rawValue) seconds of this recording. The rest isn’t included."
        }
        return "The take matches this recording’s length."
    }

    static func display(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(0...2)))
    }

    private static func seconds(_ text: String) -> Double? {
        let separator = Locale.current.decimalSeparator ?? "."
        let normalized = text.trimmingCharacters(in: .whitespacesAndNewlines)
            .replacingOccurrences(of: separator, with: ".")
        guard let value = Double(normalized), value.isFinite else { return nil }
        return value
    }
}

extension MobileComposition {
    /// Drafts, saved presets and take reports written by earlier builds lack newer keys.
    /// Every key falls back to the value a new draft starts with.
    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        let defaults = MobileComposition()
        prompt = try values.decodeIfPresent(String.self, forKey: .prompt) ?? defaults.prompt
        tagsText = try values.decodeIfPresent(String.self, forKey: .tagsText) ?? defaults.tagsText
        lyrics = try values.decodeIfPresent(String.self, forKey: .lyrics) ?? defaults.lyrics
        duration = try values.decodeIfPresent(MobilePreset.self, forKey: .duration) ?? defaults.duration
        // Assigned in an initializer, so the brief swap in `mode`'s observer does not run.
        mode = try values.decodeIfPresent(GenerationMode.self, forKey: .mode) ?? defaults.mode
        inactiveBrief = try values.decodeIfPresent(String.self, forKey: .inactiveBrief) ?? defaults.inactiveBrief
        source = try values.decodeIfPresent(MobileAudioInput.self, forKey: .source)
        reference = try values.decodeIfPresent(MobileAudioInput.self, forKey: .reference)
        coverReference = try values.decodeIfPresent(MobileAudioInput.self, forKey: .coverReference)
        repaintStart = try values.decodeIfPresent(String.self, forKey: .repaintStart) ?? defaults.repaintStart
        repaintEnd = try values.decodeIfPresent(String.self, forKey: .repaintEnd) ?? defaults.repaintEnd
        seedText = try values.decodeIfPresent(String.self, forKey: .seedText) ?? defaults.seedText
        restoreFlash = try values.decodeIfPresent(Bool.self, forKey: .restoreFlash)
        profile = try values.decodeIfPresent(MobileRenderProfile.self, forKey: .profile) ?? .sft
        if mode.usesAudio { profile = profile.clipProfile }
        compute = try values.decodeIfPresent(MobileDecoderCompute.self, forKey: .compute) ?? defaults.compute
        scheduleShift = try values.decodeIfPresent(Int.self, forKey: .scheduleShift) ?? defaults.scheduleShift
        guidance = try values.decodeIfPresent(Double.self, forKey: .guidance) ?? defaults.guidance
        repaintFadeFrames = try values.decodeIfPresent(Int.self, forKey: .repaintFadeFrames) ?? defaults.repaintFadeFrames
        repaintInjectionRatio = try values.decodeIfPresent(Double.self, forKey: .repaintInjectionRatio)
            ?? defaults.repaintInjectionRatio
        coverFollow = try values.decodeIfPresent(CoverFollow.self, forKey: .coverFollow) ?? defaults.coverFollow
    }
}

extension GenerationMode {
    /// Modes that start from a recording rather than from words alone.
    var usesAudio: Bool { requiresSourceAudio || requiresReferAudio }
}

enum MobileRepaintEndpoint {
    case start, end

    func move(to seconds: Double, in range: RepaintRange, limit: Double) -> RepaintRange {
        let minimum = MobileAudioGeometry.latentSeconds
        let time = (seconds / minimum).rounded() * minimum
        switch self {
        case .start:
            return RepaintRange(start: max(0, min(time, range.end - minimum)), end: range.end)
        case .end:
            return RepaintRange(start: range.start, end: min(limit, max(time, range.start + minimum)))
        }
    }
}

struct MobileNamedPreset: Codable, Identifiable {
    let id: UUID
    let name: String
    let composition: MobileComposition

    init(name: String, composition: MobileComposition) {
        id = UUID()
        self.name = name
        self.composition = composition
    }

    static func starters(in bundle: Bundle = .main) -> [Self] {
        struct Starter: Decodable {
            let name, prompt, lyricTemplate: String
            let tags: [String]
            let duration: Double
        }
        guard let url = bundle.url(forResource: "starter_presets", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let presets = try? JSONDecoder().decode([Starter].self, from: data) else { return [] }
        return presets.map { preset in
            var composition = MobileComposition()
            composition.prompt = preset.prompt
            composition.lyrics = preset.lyricTemplate
            composition.tagsText = preset.tags.joined(separator: ", ")
            composition.duration = preset.duration <= 15 ? .short : .long
            return Self(name: preset.name, composition: composition)
        }
    }
}
