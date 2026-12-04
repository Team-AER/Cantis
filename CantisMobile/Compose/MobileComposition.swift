import Foundation

struct MobileComposition: Codable, Sendable {
    var prompt = ""
    var tagsText = ""
    var lyrics = ""
    var duration: MobilePreset = .short
    var mode: GenerationMode = .text2music
    var source: MobileAudioInput?
    var reference: MobileAudioInput?
    var coverReference: MobileAudioInput?
    var repaintStart = "0"
    var repaintEnd = "5"
    var seedText = ""
    var profile: MobileRenderProfile = .sft
    var compute: MobileDecoderCompute = .gpu
    var scheduleShift = 1
    var guidance = DiTVariant.sft.defaultCfgScale
    var repaintFadeFrames = 10
    var repaintInjectionRatio = 0.5

    var tags: [String] {
        tagsText.split(whereSeparator: { $0 == "," || $0.isNewline })
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    var selectedAudio: MobileAudioInput? {
        if mode.requiresReferAudio { return reference }
        if mode.requiresSourceAudio { return source }
        return nil
    }

    var usableSourceDuration: Double { min(source?.duration ?? 0, Double(duration.rawValue)) }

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
        GenerationParameters(prompt: prompt, lyrics: lyrics, tags: tags, duration: Double(duration.rawValue),
                             variance: 0.5, seed: seed, mode: mode, variant: profile.variant, numSteps: profile.steps,
                             scheduleShift: Double(scheduleShift),
                             cfgScale: profile.variant.respectsCFG ? guidance : profile.variant.defaultCfgScale,
                             referAudioURL: mode == .cover ? coverReference?.url : (mode.requiresReferAudio ? reference?.url : nil),
                             sourceAudioURL: mode.requiresSourceAudio ? source?.url : nil,
                             repaintMaskRanges: mode.requiresRepaintMask ? repaintRange.map { [$0] } ?? [] : [],
                             repaintCrossfadeFrames: repaintFadeFrames, repaintInjectionRatio: repaintInjectionRatio)
    }

    func inputPolicy(for audio: MobileAudioInput, isReference: Bool) -> String {
        let length = Double(duration.rawValue)
        if isReference {
            return "Use up to the first \(duration.rawValue) seconds as a reference. The excerpt repeats as needed for sound matching."
        }
        if audio.duration > length {
            return "Use the first \(duration.rawValue) seconds of this recording."
        }
        if audio.duration < length {
            return "Extend the recording with silence to \(duration.rawValue) seconds."
        }
        return "Use the full \(duration.rawValue)-second recording."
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
