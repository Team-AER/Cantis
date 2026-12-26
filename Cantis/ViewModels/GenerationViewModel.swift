import AVFoundation
import Foundation
import Observation
import SwiftData

enum GenerationState: Equatable {
    case idle
    case preparing
    case generating
    case completed
    case failed(String)

    var isBusy: Bool {
        switch self {
        case .preparing, .generating:
            return true
        case .idle, .completed, .failed:
            return false
        }
    }
}

@MainActor
@Observable
final class GenerationViewModel {
    /// Why the draft's personal sound left it, when that happened without the musician (deleted on another device,
    /// say). Shown where the sound's card was until dismissed or another sound joins.
    var soundNotice: String?
    var prompt = "" {
        didSet {
            // Any edit other than the typing itself stops it where it stands.
            if typingBrief != nil, prompt != typedPrompt { stopTypingBrief() }
        }
    }
    /// The brief a preset is typing into `prompt`, while it types.
    private(set) var typingBrief: String?
    @ObservationIgnored private var typedPrompt: String?
    @ObservationIgnored private var briefTyping: Task<Void, Never>?
    var lyrics = ""
    var tags: [String] = []
    var duration: Double = GenerationParameters.default.duration
    var variance: Double = GenerationParameters.default.variance
    var seedText = ""

    // ── DiT knobs (mirror GenerationParameters) ─────────────────────────────
    var mode: GenerationMode = .text2music
    var instrumentLayer: InstrumentLayer?
    var numSteps: Int
    var scheduleShift: Double = 1.0
    var cfgScale: Double
    var referAudioURL: URL?
    var sourceAudioURL: URL? {
        didSet {
            sourceDuration = sourceAudioURL.flatMap(Self.audioDuration)
            // Any other clip is not that recording any more; `useRecording` sets the link after the clip.
            if sourceAudioURL != oldValue { sourceRecordingID = nil }
        }
    }
    private(set) var sourceDuration: TimeInterval?
    /// The library recording the source clip is, or was cut from. Saved on the take as `sourceRecordingID`.
    private(set) var sourceRecordingID: UUID?
    /// How closely a reimagined take follows its clip. Read only in cover mode.
    var coverFollow = CoverFollow.standard

    /// Makes `clip` the source, remembering it as library recording `id`: the recording's own file, or the part of
    /// it the musician kept (see `ClipTrim`).
    func useRecording(_ id: UUID, clip: URL) {
        sourceAudioURL = clip
        sourceRecordingID = id
    }

    var trackLength: TimeInterval? {
        mode.requiresSourceAudio ? sourceDuration : duration
    }

    func useSoundDescription(_ description: String) {
        guard prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
        if sourceAudioURL == nil, referAudioURL == nil, tags.isEmpty,
           lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, repaintRanges.isEmpty {
            mode = .text2music
        }
        prompt = description
    }

    private static func audioDuration(_ url: URL) -> TimeInterval? {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        guard let file = try? AVAudioFile(forReading: url), file.fileFormat.sampleRate > 0 else { return nil }
        return Double(file.length) / file.fileFormat.sampleRate
    }

    var missingInput: String? {
        if let hint = engine.busyHint { return hint }
        if (typingBrief ?? prompt).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty { return "Describe your music to get started." }
        // A draft's sound that can't take part stops the render rather than leaving the sound out.
        if mode != .instrumentLayer, let issue = engine.draftSoundBlocker { return issue.localizedDescription }
        if mode.requiresSourceAudio && sourceAudioURL == nil { return "Choose a source clip." }
        if mode.requiresReferAudio && referAudioURL == nil { return "Choose a reference clip." }
        if mode.requiresSourceAudio && sourceDuration == nil { return "Choose a readable audio file." }
        if mode.requiresSourceAudio, let sourceDuration, sourceDuration > 600 { return "Choose a source clip of up to ten minutes." }
        if mode == .instrumentLayer, instrumentLayer == nil { return "Choose an instrument." }
        if mode.requiresRepaintMask {
            guard !repaintRanges.isEmpty else { return "Add a time range to change." }
            if repaintRanges.contains(where: { $0.start < 0 || $0.end <= $0.start || $0.end > (sourceDuration ?? 0) }) {
                return "Keep each time range within the source clip."
            }
        }
        return nil
    }

    /// Types `text` into the brief over `duration`. Editing the brief stops the
    /// typing where it stands, and generating finishes it first.
    func typeBrief(_ text: String, over duration: Duration = .milliseconds(400)) {
        stopTypingBrief()
        let characters = Array(text)
        guard !characters.isEmpty, duration > .zero else {
            prompt = text
            return
        }
        typingBrief = text
        writeTypedPrompt(String(characters[0]))
        briefTyping = Task { [weak self] in
            let clock = ContinuousClock()
            let start = clock.now
            var fraction = 0.0
            while fraction < 1 {
                try? await Task.sleep(for: .milliseconds(16))
                guard let self, !Task.isCancelled else { return }
                fraction = min(1, start.duration(to: clock.now) / duration)
                let count = Int((Double(characters.count) * fraction).rounded(.up))
                self.writeTypedPrompt(String(characters.prefix(count)))
            }
            self?.stopTypingBrief()
        }
    }

    /// Writes the rest of a brief that is still typing.
    func finishTypingBrief() {
        guard let typingBrief else { return }
        stopTypingBrief()
        prompt = typingBrief
    }

    private func stopTypingBrief() {
        briefTyping?.cancel()
        briefTyping = nil
        typingBrief = nil
        typedPrompt = nil
    }

    private func writeTypedPrompt(_ text: String) {
        typedPrompt = text
        prompt = text
    }

    /// Time-ranges (seconds) to repaint. Frames inside any range are
    /// regenerated; everything else is kept from the source audio.
    var repaintRanges: [RepaintRange] = []

    var state: GenerationState = .idle
    /// Progress through the whole render, from Generate to the saved take, so one bar, one percentage and one
    /// pressing follow the render without starting over at each phase: composing fills the first 85 %, finishing
    /// the audio the next 12 %, saving holds at 97 % and only a saved take reaches 100 %. Mirrors the iPhone and
    /// iPad render page.
    var progress: Double = 0
    /// What the render is doing, in a word or two. Compose's status row and the toolbar's Activity pill both show it.
    var progressMessage: String = ""
    /// True until the first composing step: loading the model has no measurable progress, so the bar sweeps
    /// instead of sitting at 0 %.
    var progressIsIndeterminate: Bool { state == .preparing && progress == 0 }
    /// The share of `progress` that composing fills.
    static let composingShare = 0.85
    /// The share that finishing the audio fills. Saving holds at the end of it.
    static let finishingShare = 0.12
    var currentJobID: String? = nil
    var lastTrack: GeneratedTrack?
    /// The title and tags of the take the latest render presses, which its sleeve prints from. The brief can change
    /// while a render runs, so the sleeve keeps to what was sent.
    private(set) var renderSleeve: RenderSleeve?

    struct RenderSleeve: Equatable {
        let title: String
        let tags: [String]
    }

    /// The clips the running render reads, so Library keeps them until it finishes.
    private(set) var renderingInputs: Set<URL> = []

    private let engine: NativeInferenceEngine
    private let log = AppLogger.shared
    private var generationTask: Task<Void, Never>?
    /// Identifies the latest render, so a cancelled one that is still winding down leaves its successor alone.
    @ObservationIgnored private var generationJob: UUID?
    /// Where progress comes from: the engine, or a stand-in in tests and the debug demo.
    @ObservationIgnored var render: @MainActor (GenerationParameters) -> AsyncThrowingStream<GenerationProgress, Error>

    init(engine: NativeInferenceEngine) {
        self.engine = engine
        render = { engine.generate(request: $0) }
        #if DEBUG
        if DemoRender.isEnabled { render = { DemoRender.stream(for: $0) } }
        #endif
        let settings = engine.settings
        numSteps = settings.defaultNumSteps
        cfgScale = settings.ditVariant.respectsCFG ? settings.defaultCfgScale : 1.0
        scheduleShift = settings.defaultScheduleShift
        mode = GenerationMode.studioModes.contains(settings.defaultMode) ? settings.defaultMode : .text2music
    }

    func applySamplingDefaults(from settings: SettingsViewModel) {
        if mode == .instrumentLayer {
            numSteps = DiTVariant.base.defaultNumSteps
            scheduleShift = 1
            cfgScale = DiTVariant.base.defaultCfgScale
            return
        }
        numSteps = settings.defaultNumSteps
        scheduleShift = settings.defaultScheduleShift
        cfgScale = settings.ditVariant.respectsCFG ? settings.defaultCfgScale : 1.0
    }

    /// Restore the per-request sliders to defaults derived from the active
    /// DiT variant and the currently-selected mode. Keeps the user's
    /// mode/prompt/lyrics — only the numeric knobs reset.
    func resetParameters(using settings: SettingsViewModel) {
        duration = GenerationParameters.default.duration
        variance = GenerationParameters.default.variance
        applySamplingDefaults(from: settings)
        seedText = ""
    }

    func applyPreset(_ preset: Preset) {
        prompt = preset.prompt
        lyrics = preset.lyricTemplate
        tags = preset.tags
        duration = preset.duration
        variance = preset.variance
    }

    func addTag(_ tag: String) {
        let normalized = tag.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return }
        guard !tags.contains(normalized) else { return }
        tags.append(normalized)
    }

    func removeTag(_ tag: String) {
        tags.removeAll { $0 == tag }
    }

    func generate(in context: ModelContext) {
        guard !state.isBusy else { return }
        finishTypingBrief()
        if let missingInput {
            state = .failed(missingInput)
            return
        }

        generationTask?.cancel()
        state = .preparing
        progress = 0
        progressMessage = "Preparing"
        currentJobID = nil

        // Resolve the seed up front so the user can see the actual value that
        // was used (the "Random" placeholder is replaced by a concrete number).
        if Int(seedText) == nil {
            seedText = String(Self.randomSeedValue())
        }

        let request = GenerationParameters(
            prompt: prompt,
            lyrics: lyrics,
            tags: tags,
            duration: trackLength ?? duration,
            variance: variance,
            seed: Int(seedText),
            mode: mode,
            numSteps: numSteps,
            scheduleShift: scheduleShift,
            cfgScale: cfgScale,
            referAudioURL: referAudioURL,
            sourceAudioURL: sourceAudioURL,
            instrumentLayer: mode == .instrumentLayer ? instrumentLayer : nil,
            repaintMaskRanges: mode == .repaint ? repaintRanges : [],
            coverStrength: mode == .cover ? coverFollow.strength : 1
        )
        let recordingID = mode.requiresSourceAudio ? sourceRecordingID : nil

        log.info("Starting \(mode.rawValue) generation for \(duration) seconds", category: .generation)
        renderSleeve = RenderSleeve(title: request.prompt, tags: request.tags)

        let stream = render(request)
        let job = UUID()
        generationJob = job
        renderingInputs = Set([request.sourceAudioURL, request.referAudioURL].compactMap(\.self))

        let sound = request.mode == .instrumentLayer ? nil : engine.draftSound
        generationTask = Task {
            var didSave = false
            defer {
                if generationJob == job {
                    generationTask = nil
                    renderingInputs = []
                }
            }
            do {
                let historyService = HistoryService(context: context)
                for try await event in stream {
                    guard generationJob == job else { return }
                    switch event {
                    case .preparing(let message):
                        if state != .generating { state = .preparing }
                        // Loading the model can take half a minute on a cold start, so say what is happening.
                        if progress == 0 { progressMessage = message.hasPrefix("Loading") ? "Loading model" : "Preparing" }
                    case .step(let current, let total):
                        state = .generating
                        progressMessage = "Composing"
                        advance(to: Self.share(current, of: total) * Self.composingShare)
                    case .renderingAudio(let frames, let totalFrames):
                        state = .generating
                        progressMessage = "Finishing audio"
                        advance(to: Self.composingShare + Self.share(frames, of: totalFrames) * Self.finishingShare)
                    case .restoringTreble:
                        state = .generating
                        progressMessage = "Restoring treble"
                    case .saving:
                        state = .generating
                        progressMessage = "Saving take"
                        advance(to: Self.composingShare + Self.finishingShare)
                    case .completed(let audioURL):
                        let track = GeneratedTrack(
                            title: request.prompt,
                            prompt: request.prompt,
                            lyrics: request.lyrics,
                            tags: request.tags,
                            duration: Self.audioDuration(audioURL) ?? request.duration,
                            variance: request.variance,
                            seed: request.seed,
                            generationID: UUID().uuidString,
                            audioFilePath: Self.storedPath(for: audioURL),
                            format: audioURL.pathExtension.lowercased()
                        )
                        track.sourceRecordingID = recordingID
                        track.soundID = sound?.id
                        track.soundName = sound?.name
                        track.soundVersionID = sound?.versionID
                        track.soundVersionName = sound?.versionName
                        try historyService.insert(track)
                        didSave = true
                        progress = 1
                        progressMessage = "Take ready"
                        await Task.yield()
                        lastTrack = track
                    }
                }
                guard generationJob == job else { return }
                // Cancelling ends the progress stream without an error. A take saved before the
                // cancel landed is still reported as saved.
                if Task.isCancelled && !didSave {
                    state = .idle
                    log.info("Generation cancelled", category: .generation)
                } else {
                    state = .completed
                    log.info("Generation completed successfully", category: .generation)
                }
            } catch is CancellationError {
                guard generationJob == job else { return }
                state = didSave ? .completed : .idle
                log.info("Generation cancelled", category: .generation)
            } catch {
                guard generationJob == job else { return }
                state = .failed(error.localizedDescription)
                log.error("Generation failed: \(error.localizedDescription)", category: .generation)
            }
        }
    }

    /// Progress only moves forward, so the bar and the print never fall back between phases.
    private func advance(to fraction: Double) {
        progress = max(progress, min(fraction, 1))
    }

    private static func share(_ count: Int, of total: Int) -> Double {
        total > 0 ? Double(min(max(0, count), total)) / Double(total) : 0
    }

    /// Takes in the generated folder store their name there. Renders written elsewhere, such as a
    /// layout audit's demo takes, keep their full path.
    private static func storedPath(for audio: URL) -> String {
        let folder = audio.deletingLastPathComponent().standardizedFileURL
        return folder == FileUtilities.generatedAudioDirectory.standardizedFileURL
            ? FileUtilities.relativeAudioPath(from: audio.path) : audio.standardizedFileURL.path
    }

    /// Replace the seed with a freshly-randomized value so the user can keep
    /// rolling without having to clear the field manually.
    func randomizeSeed() {
        seedText = String(Self.randomSeedValue())
    }

    private static func randomSeedValue() -> UInt32 {
        UInt32.random(in: 0...UInt32.max)
    }

    func cancel() {
        generationTask?.cancel()
        engine.cancelGeneration()
        log.info("Generation cancelled by user", category: .generation)
        state = .idle
        progress = 0
        progressMessage = ""
        currentJobID = nil
    }
}
