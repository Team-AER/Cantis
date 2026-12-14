import Foundation
import Observation
import UIKit

enum MobileComposeAudioSlot {
    case source, reference, coverReference
}

/// The page that started a render. Its progress shows there; other pages show the render strip, which leads back.
enum MobileRenderOrigin: Sendable {
    case compose, record
}

@MainActor @Observable
final class MobileStudio {
    private static let footprintLimit: UInt64 = 2_500_000_000
    private static let footprintError = "The render reached the 2.5 GB memory limit."
    private static let draftKey = "studio.compose.draft"
    private static let presetsKey = "studio.compose.presets"

    private enum AudioSelectionError: LocalizedError {
        case rendering, importing, missing

        var errorDescription: String? {
            switch self {
            case .rendering: "Finish or cancel the render before choosing a recording."
            case .importing: "Wait for the current recording to finish importing."
            case .missing: "This recording is unavailable."
            }
        }
    }

    var draft: MobileComposition {
        didSet {
            persist(draft, key: Self.draftKey)
            if draft.profile != oldValue.profile { refreshModel() }
        }
    }
    var profile: MobileRenderProfile {
        get { draft.profile }
        set { draft.profile = newValue }
    }
    let starterPresets: [MobileNamedPreset]
    let libraryStore: MobileLibraryStore
    private(set) var presets: [MobileNamedPreset]
    private(set) var installed = false
    private(set) var turboInstalled = false
    private(set) var active: RenderMeasurement?
    /// The page that started `active`.
    private(set) var activeOrigin: MobileRenderOrigin = .compose
    private(set) var renderProgress: GenerationProgress?
    private(set) var latestResultID: UUID?
    private(set) var history: [RenderMeasurement] = []
    private(set) var recordingsRevision = 0
    private(set) var importingAudio = false
    private(set) var cancelling = false
    var message: String?
    /// What stopped a render the Record room asked for, kept apart from Compose's `message`.
    var recordMessage: String?
    /// The personal sound Compose renders with. Each render uses its version for the render's model.
    private(set) var sound: SoundSelection?
    /// Text typed in the style tag field that has not become a chip yet. It counts toward
    /// validation and joins the draft's tags before a render starts.
    var pendingTag = ""

    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private var task: Task<Void, Never>?
    @ObservationIgnored private var timer: Task<Void, Never>?
    @ObservationIgnored private var cancellationStatus: RenderMeasurement.Status?
    @ObservationIgnored private var started = 0.0
    @ObservationIgnored private var initialized = false
    @ObservationIgnored private var memoryLimitReached = false

    init(defaults: UserDefaults = .standard, libraryStore: MobileLibraryStore = MobileLibraryStore()) {
        self.defaults = defaults
        self.libraryStore = libraryStore
        draft = defaults.data(forKey: Self.draftKey)
            .flatMap { try? JSONDecoder().decode(MobileComposition.self, from: $0) } ?? MobileComposition()
        presets = defaults.data(forKey: Self.presetsKey)
            .flatMap { try? JSONDecoder().decode([MobileNamedPreset].self, from: $0) } ?? []
        starterPresets = MobileNamedPreset.starters()
    }

    static var supportsInference: Bool {
        #if canImport(CoreAI) && !targetEnvironment(simulator)
        true
        #elseif DEBUG
        MobileDemoRenderer.isEnabled
        #else
        false
        #endif
    }

    /// Choose the personal sound Compose renders with, or none. Its versions' files are checked when a render starts,
    /// since a version made on the Mac may still be on its way to this device.
    func useSound(_ sound: SoundSelection?) {
        guard active == nil else { return }
        self.sound = sound
    }

    /// Why Compose's sound can't be used with the draft's model ("Tape keys isn’t tuned for Detailed yet."), or nil.
    var soundIssue: SoundAdapterError? { Self.soundIssue(sound, profile: draft.profile) }

    /// Why `sound` can't render on `profile`: it has no version for the model, or that version's file isn't on this
    /// device yet (a version made on the Mac may still be on its way). The file's own header is checked when the
    /// render loads it.
    static func soundIssue(_ sound: SoundSelection?, profile: MobileRenderProfile,
                           fileExists: (URL) -> Bool = { FileManager.default.fileExists(atPath: $0.path) }) -> SoundAdapterError? {
        guard let sound else { return nil }
        guard let version = sound.version(for: profile.variant) else { return .notTuned(sound: sound.name, model: profile.variant) }
        guard fileExists(version.url) else { return .unavailable(sound: sound.name, version: version.name) }
        return nil
    }

    /// The render Compose started, which Compose's own page shows.
    var composeActive: RenderMeasurement? { activeOrigin == .compose ? active : nil }

    var canGenerate: Bool {
        Self.supportsInference && installed && active == nil && !importingAudio && validationIssue == nil && soundIssue == nil
    }

    var validationIssue: String? {
        // A recording might be removed in Library while this draft still references it.
        _ = recordingsRevision
        guard !pendingTag.isEmpty else { return draft.validationIssue }
        var composition = draft
        composition.addTags(from: pendingTag)
        return composition.validationIssue
    }

    func commitPendingTag() {
        guard !pendingTag.isEmpty else { return }
        let text = pendingTag
        pendingTag = ""
        var composition = draft
        composition.addTags(from: text)
        if composition.tagsText != draft.tagsText { draft = composition }
    }

    func open() {
        guard !initialized else { refreshModel(); return }
        initialized = true
        refreshModel()
        refreshHistory()
        startFromLaunchArguments()
    }

    func refreshHistory() {
        history = RenderMeasurement.loadHistory(in: RenderMeasurement.renders, keeping: history, excluding: active?.id)
    }

    private func startFromLaunchArguments() {
        let arguments = ProcessInfo.processInfo.arguments
        func option(_ flag: String) -> String? {
            guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1) else { return nil }
            return arguments[index + 1]
        }
        let requestedProfile = option("--render-profile").flatMap(MobileRenderProfile.init(rawValue:))
            .flatMap { MobileRenderProfile.selectable.contains($0) ? $0 : nil }
        let requestedCompute = option("--decoder-compute").flatMap(MobileDecoderCompute.init(rawValue:))
        if let duration = option("--render-preset").flatMap(Int.init).flatMap(MobilePreset.init(rawValue:)) {
            // Benchmarks use a fixed prompt and seed with the device default unless explicitly overridden.
            var benchmark = MobileComposition()
            benchmark.prompt = "A warm plucked bass"
            benchmark.seedText = "44"
            #if DEBUG || CANTIS_BENCHMARK
            if let prompt = option("--render-prompt") { benchmark.prompt = prompt }
            if let lyrics = option("--render-lyrics") { benchmark.lyrics = lyrics }
            if let seed = option("--render-seed") { benchmark.seedText = seed }
            #endif
            benchmark.duration = duration
            benchmark.profile = requestedProfile ?? .preferred
            benchmark.compute = requestedCompute ?? .gpu
            start(benchmark, from: .compose)
        } else {
            if let requestedProfile { profile = requestedProfile }
            if let requestedCompute { draft.compute = requestedCompute }
        }
        #if DEBUG
        if let brief = option(Self.autoGenerateFlag) {
            // Fills the brief and presses Generate once the studio is on screen: the same action as the button, so
            // a real render (or the demo renderer, when that is on) runs exactly as a tap would start it.
            draft.mode = .text2music
            draft.prompt = brief
            if let tags = option("--ui-auto-tags") { draft.tagsText = tags }
            if let length = option(Self.autoLengthFlag).flatMap(Int.init).flatMap(MobilePreset.init(rawValue:)) {
                draft.duration = length
            }
            Task {
                try? await Task.sleep(for: .seconds(2))
                let action = MobileComposeAction(studio: self)
                NSLog("Cantis auto-generate: %@", action.needsSetup ? "the model is not installed"
                      : action.isEnabled ? "starting" : "Generate is unavailable")
                action.perform(openModels: {})
            }
        }
        #endif
    }

    #if DEBUG
    /// Debug launch argument: `--ui-auto-generate "<brief>"` writes the brief and presses Generate shortly after
    /// launch. `--ui-auto-length 15` or `30` sets the take's length.
    static let autoGenerateFlag = "--ui-auto-generate"
    static let autoLengthFlag = "--ui-auto-length"
    #endif

    func refreshModel() {
        #if DEBUG
        if MobileDemoRenderer.isEnabled {
            // The demo renderer stands in for every model.
            turboInstalled = true
            installed = true
            return
        }
        #endif
        turboInstalled = MobileModelFiles(profile: .turbo).isInstalled
        let files = MobileModelFiles(profile: profile)
        installed = profile == .turbo ? turboInstalled : files.isInstalled
        if installed {
            var values = URLResourceValues()
            values.isExcludedFromBackup = true
            for var root in Set([files.shared, files.model]) { try? root.setResourceValues(values) }
        }
    }

    /// Whether `profile`'s model can render here, whichever the draft uses.
    func isInstalled(_ profile: MobileRenderProfile) -> Bool {
        #if DEBUG
        if MobileDemoRenderer.isEnabled { return true }
        #endif
        return profile.variant == .turbo ? turboInstalled : MobileModelFiles(profile: profile).isInstalled
    }

    func savePreset(named name: String) {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return }
        presets.append(MobileNamedPreset(name: name, composition: draft))
        persist(presets, key: Self.presetsKey)
    }

    func removePresets(at offsets: IndexSet) {
        for index in offsets.reversed() { presets.remove(at: index) }
        persist(presets, key: Self.presetsKey)
    }

    func loadPreset(_ preset: MobileNamedPreset) {
        adopt(preset.composition)
        message = nil
    }

    /// Replace the draft, keeping the brief of the mode family the new composition does not use.
    private func adopt(_ composition: MobileComposition) {
        draftWillBeReplaced?()
        var next = composition
        next.inactiveBrief = next.mode.usesAudio ? draft.wordsBrief : draft.audioBrief
        pendingTag = ""
        draft = next
    }

    func reuse(_ run: RenderMeasurement) {
        var brief: MobileComposition
        if let saved = run.composition {
            brief = saved
        } else {
            brief = MobileComposition()
            brief.prompt = run.prompt
            brief.lyrics = run.lyrics
            brief.duration = run.preset
            brief.profile = run.renderProfile
            brief.compute = run.decoderCompute ?? .gpu
            brief.guidance = run.guidanceScale ?? DiTVariant.sft.defaultCfgScale
        }
        brief.seedText = String(run.seed)
        if !MobileRenderProfile.selectable.contains(brief.profile) { brief.profile = .sft }
        // A take reimagined in Record followed a part cut into a temporary file. The brief follows the Library
        // recording it was cut from instead, the whole of it, so it outlives the cut.
        if let source = brief.source, let recording = relinkedRecording(for: source) {
            brief.source = MobileAudioInput(recording: recording, url: libraryStore.recordingURL(recording))
        }
        adopt(brief)
        message = nil
    }

    /// The Library recording an input was cut from, when the input is a temporary cut or has gone.
    func relinkedRecording(for input: MobileAudioInput) -> MobilePersonalRecording? {
        guard let id = input.recordingID else { return nil }
        let temporary = input.url.deletingLastPathComponent().lastPathComponent.hasPrefix(TemporaryWork.prefix)
        guard temporary || !input.isAvailable, let recording = libraryStore.recording(id),
              MobileLibraryStore.hasFile(at: libraryStore.recordingURL(recording)) else { return nil }
        return recording
    }

    func useReference(_ recording: MobilePersonalRecording) throws {
        try checkAudioSelection()
        let reference = MobileAudioInput(recording: recording, url: libraryStore.recordingURL(recording))
        guard reference.isAvailable else { throw AudioSelectionError.missing }
        draft.reference = reference
        draft.mode = .extract
        message = nil
    }

    /// Match the sound of a recording from a personal sound: it joins Library's recordings, as any reference does, and
    /// becomes the draft's reference.
    func useReference(fileAt url: URL, named name: String? = nil) async throws {
        let reference = try await importRecording(from: url, named: name)
        draft.reference = reference
        draft.mode = .extract
        message = nil
    }

    /// Put a recording that is already in Library into one of the draft's audio slots without copying it again.
    func useRecording(_ recording: MobilePersonalRecording, in slot: MobileComposeAudioSlot) throws {
        try checkAudioSelection()
        let input = MobileAudioInput(recording: recording, url: libraryStore.recordingURL(recording))
        guard input.isAvailable else { throw AudioSelectionError.missing }
        switch slot {
        case .source: setSource(input)
        case .reference: draft.reference = input
        case .coverReference: draft.coverReference = input
        }
        message = nil
    }

    func useSource(_ url: URL) async throws {
        let source = try await importRecording(from: url)
        setSource(source)
        draft.mode = .cover
        message = nil
    }

    func importAudio(_ url: URL, into slot: MobileComposeAudioSlot) async {
        message = nil
        do {
            let input = try await importRecording(from: url)
            switch slot {
            case .source: setSource(input)
            case .reference: draft.reference = input
            case .coverReference: draft.coverReference = input
            }
        } catch is CancellationError {
        } catch let error as CocoaError where error.code == .userCancelled {
        } catch {
            message = "Couldn’t import the recording. \(error.localizedDescription)"
        }
    }

    private func checkAudioSelection() throws {
        guard active == nil else { throw AudioSelectionError.rendering }
        guard !importingAudio else { throw AudioSelectionError.importing }
    }

    func recordingsDidChange() { recordingsRevision &+= 1 }

    /// Saves an encoded cover (HEIC or JPEG bytes, see `TakeCoverFile`) as the take's cover, in its folder,
    /// replacing any earlier cover. A take whose folder has gone (deleted meanwhile) is never recreated.
    func setCover(data: Data, forTake id: UUID) throws {
        guard let index = history.firstIndex(where: { $0.id == id }) else { throw CocoaError(.fileNoSuchFile) }
        var take = history[index]
        var isFolder: ObjCBool = false
        guard FileManager.default.fileExists(atPath: take.folder.path, isDirectory: &isFolder), isFolder.boolValue else {
            throw CocoaError(.fileNoSuchFile)
        }
        let previous = take.coverURL
        let cover = try TakeCoverFile.write(data, in: take.folder)
        take.coverFileName = cover.lastPathComponent
        do {
            try take.saveCoverFileName()
        } catch {
            TakeCoverFile.remove(cover)
            throw error
        }
        TakeCoverFile.remove(previous)
        history[index] = take
    }

    /// Returns the take to its procedural print.
    func removeCover(fromTake id: UUID) throws {
        guard let index = history.firstIndex(where: { $0.id == id }) else { return }
        var take = history[index]
        let previous = take.coverURL
        take.coverFileName = nil
        try take.saveCoverFileName()
        TakeCoverFile.remove(previous)
        history[index] = take
    }

    func acknowledgeResult(_ id: UUID) {
        if latestResultID == id { latestResultID = nil }
    }

    private func importRecording(from url: URL, named name: String? = nil) async throws -> MobileAudioInput {
        try checkAudioSelection()
        try Task.checkCancellation()
        importingAudio = true
        defer { importingAudio = false }
        // A take's audio is a file named `track`; as a recording it keeps the take's title.
        let title = name ?? history.first { $0.audio == url }?.libraryTitle
        let recording = try await libraryStore.importRecording(from: url, named: title)
        recordingsDidChange()
        try Task.checkCancellation()
        return MobileAudioInput(recording: recording, url: libraryStore.recordingURL(recording))
    }

    private func setSource(_ source: MobileAudioInput) {
        draft.source = source
        if draft.repaintRange == nil {
            draft.repaintStart = "0"
            let end = min(5, floor(draft.usableSourceDuration * 100) / 100)
            draft.repaintEnd = end.formatted(.number.grouping(.never).precision(.fractionLength(0...2)))
        }
    }

    private func persist<T: Encodable>(_ value: T, key: String) {
        do { defaults.set(try JSONEncoder().encode(value), forKey: key) }
        catch { message = "Couldn’t save the composition. \(error.localizedDescription)" }
    }

    func start() {
        prepareToGenerate?()
        start(draft, from: .compose, sound: sound)
    }

    /// Renders `composition`, which is not Compose's draft, for the page `origin`, and returns the take's identifier.
    /// A take the memory check stops before it starts is filed in history at once with its reason. Nil when nothing
    /// started; the reason is in `recordMessage` (or `message` for Compose).
    /// With `sound`, the render uses its version for the composition's model, and refuses with the typed reason when the
    /// sound isn't tuned for that model rather than rendering without it.
    @discardableResult
    func start(_ composition: MobileComposition, from origin: MobileRenderOrigin, sound: SoundSelection? = nil) -> UUID? {
        guard task == nil, !importingAudio else { return nil }
        let adapter: SoundAdapterChoice?
        do {
            if let issue = Self.soundIssue(sound, profile: composition.profile) { throw issue }
            adapter = try sound?.adapter(for: composition.profile.variant)
        } catch { report(error.localizedDescription, origin); return nil }
        #if DEBUG
        if let demo = MobileDemoRenderer.fromLaunchArguments() {
            if let issue = composition.validationIssue { report(issue, origin); return nil }
            return launch(composition, origin: origin, sound: sound) { request, destination, format, studio in
                try await demo.render(request, preset: composition.renderPreset, to: destination, format: format) {
                    await studio.record($0)
                }
            }
        }
        #endif
        #if canImport(CoreAI) && !targetEnvironment(simulator)
        let files = MobileModelFiles(profile: composition.profile)
        guard files.isInstalled else {
            report("Install the required model in Models before generating.", origin)
            return nil
        }
        if let issue = composition.validationIssue { report(issue, origin); return nil }
        if composition.profile == .flash {
            return launch(composition, origin: origin) { request, destination, format, studio in
                await studio.record(.preparing(message: "Checking Flash"))
                let renderer = try await FlashRenderer.load(files.model, lowMemory: true)
                try Task.checkCancellation()
                let (events, sink) = AsyncStream<GenerationProgress>.makeStream()
                let monitor = Task { @MainActor in
                    for await event in events { studio.record(event) }
                }
                do {
                    try await renderer.render(request, to: destination, format: format) { sink.yield($0) }
                } catch {
                    sink.finish()
                    await monitor.value
                    throw error
                }
                sink.finish()
                await monitor.value
            }
        }
        guard let decoders = Bundle.main.url(forResource: "Decoders", withExtension: nil) else {
            report("The app is missing its fixed-duration decoder graphs.", origin)
            return nil
        }
        let renderer = MobileSFTRenderer(files: files, profile: composition.profile, compute: composition.compute,
                                         decoders: decoders, adapter: adapter)
        return launch(composition, origin: origin, adapter: adapter, sound: sound) { request, destination, format, studio in
            try await renderer.render(request, preset: composition.renderPreset, to: destination, format: format,
                                      onSpecialization: { sample in await studio.recordSpecialization(sample) }) { event in
                await studio.record(event)
            }
        }
        #else
        _ = adapter
        report("Generate on a physical iPhone or iPad.", origin)
        return nil
        #endif
    }

    private func report(_ text: String?, _ origin: MobileRenderOrigin) {
        switch origin {
        case .compose: message = text
        case .record: recordMessage = text
        }
    }

    /// Called as Generate starts, before the draft is read: Apple Intelligence hands a finished lyric sheet to the
    /// draft so the take renders what the musician sees.
    @ObservationIgnored var prepareToGenerate: (() -> Void)?
    /// Whether lyrics are being written into the draft. Generate waits for them.
    @ObservationIgnored var lyricsAreWriting: (() -> Bool)?
    /// Called before a preset or a reused brief replaces the draft.
    @ObservationIgnored var draftWillBeReplaced: (() -> Void)?

    private typealias Render = @Sendable (GenerationParameters, URL, TakeAudioFormat, MobileStudio) async throws -> Void

    /// Records the take, tracks it while `render` writes its audio, and files the outcome in history.
    private func launch(_ composition: MobileComposition, origin: MobileRenderOrigin, adapter: SoundAdapterChoice? = nil,
                        sound: SoundSelection? = nil, render: @escaping Render) -> UUID? {
        report(nil, origin)
        let seed = composition.seed ?? Int.random(in: .min ... .max)
        let request = composition.request(seed: seed)
        let profile = composition.profile
        let compute: MobileDecoderCompute = profile == .flash ? .gpu : composition.compute
        var run = RenderMeasurement(id: UUID(), started: Date(), preset: composition.renderPreset,
                                    prompt: request.prompt, lyrics: request.lyrics, seed: seed,
                                    profile: profile, steps: request.numSteps, guidanceScale: request.cfgScale,
                                    decoderCompute: compute, pairedGuidance: profile.variant.respectsCFG && adapter == nil,
                                    composition: composition)
        run.seconds = request.duration
        // The take remembers the sound and version it was rendered in, as takes on the Mac do.
        if let sound, let version = sound.version(for: profile.variant) {
            run.soundID = sound.id
            run.soundName = sound.name
            run.soundVersionID = version.id
            run.soundVersionName = version.name
        }
        let format = StoragePreferences.current.takes
        run.audioFileName = "track." + format.fileExtension
        let startTime = ProcessInfo.processInfo.systemUptime
        do {
            try FileManager.default.createDirectory(at: run.folder, withIntermediateDirectories: true)
            run.sample(elapsed: 0, checkpoint: true)
            if run.peakBytes >= Self.footprintLimit {
                run.status = .failed
                run.error = Self.footprintError
                try run.save()
                history.insert(run, at: 0)
                latestResultID = run.id
                report(run.preset == .short ? "Your brief is saved. Reopen Cantis to try this take again."
                       : composition.followsSource ? "Try a clip of 15 seconds or less." : "Try a 15-second take.", origin)
                return run.id
            }
            try run.save()
        } catch { report(error.localizedDescription, origin); return nil }

        activeOrigin = origin
        beginTracking(run, at: startTime)
        UIApplication.shared.isIdleTimerDisabled = true
        timer = Task {
            while !Task.isCancelled {
                do { try await Task.sleep(for: .milliseconds(300)) } catch { return }
                self.sampleActive(checkpoint: false)
            }
        }
        let destination = run.audio
        task = Task.detached(priority: .userInitiated) {
            do {
                try await render(request, destination, format, self)
                try Task.checkCancellation()
                await self.finish(.complete)
            } catch is CancellationError {
                await self.finish(.cancelled)
            } catch {
                let failure = error as NSError
                let errors = [failure] + failure.underlyingErrors.map { $0 as NSError }
                let codes = errors.map { "\($0.domain) \($0.code)" }
                await self.finish(.failed, error: error.localizedDescription, codes: codes)
            }
        }
        return run.id
    }

    func beginTracking(_ run: RenderMeasurement, at startTime: TimeInterval) {
        started = startTime
        latestResultID = nil
        renderProgress = .preparing(message: run.phase)
        active = run
        memoryLimitReached = false
        cancellationStatus = nil
        cancelling = false
    }

    var renderActivity: MobileRenderActivity {
        MobileRenderActivity(renderProgress, cancelling: cancelling,
                             flashSteps: active?.renderProfile == .flash ? active?.steps : nil)
    }

    func record(_ progress: GenerationProgress) {
        guard active != nil, !cancelling else { return }
        switch progress {
        case .preparing(let message): active?.phase = message
        case let .step(current, total):
            let stage = active?.renderProfile == .flash ? "Composing" : "Denoising"
            active?.phase = "\(stage) \(current)/\(total)"
        case let .renderingAudio(frames, total): active?.phase = "Decoding \(frames)/\(total)"
        case .saving: active?.phase = "Saving audio"
        case .completed: return
        }
        renderProgress = progress
        sampleActive(checkpoint: true)
    }

    private func sampleActive(checkpoint: Bool) {
        active?.sample(elapsed: ProcessInfo.processInfo.systemUptime - started, checkpoint: checkpoint)
        if let run = active, run.peakBytes >= Self.footprintLimit {
            memoryLimitReached = true
            cancelling = true
            task?.cancel()
            timer?.cancel()
            active?.status = .failed
            active?.error = Self.footprintError
        }
        if checkpoint || memoryLimitReached {
            do { try active?.save() } catch { report(error.localizedDescription, activeOrigin) }
        }
    }

    private func recordSpecialization(_ sample: DecoderSpecialization) {
        if active?.specializations == nil { active?.specializations = [] }
        active?.specializations?.append(sample)
    }

    func finish(_ status: RenderMeasurement.Status, error: String? = nil, codes: [String]? = nil) {
        timer?.cancel()
        timer = nil
        UIApplication.shared.isIdleTimerDisabled = false
        guard var run = active else { return }
        run.sample(elapsed: ProcessInfo.processInfo.systemUptime - started, checkpoint: true)
        let exceededLimit = memoryLimitReached || run.peakBytes >= Self.footprintLimit
        run.status = exceededLimit ? .failed : cancellationStatus ?? status
        run.error = exceededLimit ? Self.footprintError : error
        run.errorCodes = codes
        do { try run.save() } catch { report(error.localizedDescription, activeOrigin) }
        history.insert(run, at: 0)
        active = nil
        activeOrigin = .compose
        renderProgress = nil
        latestResultID = run.id
        task = nil
        cancelling = false
        cancellationStatus = nil
    }

    func cancel() {
        guard task != nil else { return }
        cancelling = true
        cancellationStatus = .cancelled
        task?.cancel()
    }

    func cancelForBackground() {
        guard task != nil else { return }
        cancelling = true
        cancellationStatus = .interrupted
        task?.cancel()
        // Persist immediately in case the OS suspends the process during cooperative cancellation.
        if !memoryLimitReached { active?.status = .interrupted }
        sampleActive(checkpoint: true)
    }
}
