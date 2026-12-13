import Foundation
import Observation
import UIKit

/// The Record room's brief. It is the room's own, so recording an idea never touches Compose's draft.
struct MobileRecordBrief: Codable, Equatable, Sendable {
    var prompt = ""
    var tagsText = ""
    /// Words for the take to sing, usually taken from the recording itself.
    var lyrics = ""
    var follow = CoverFollow.standard

    var tags: [String] {
        get { MobileComposition.tagEntries(in: tagsText) }
        set { tagsText = newValue.joined(separator: ", ") }
    }

    var isEmpty: Bool { prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && tags.isEmpty }
}

/// The Record room on iPhone and iPad: record an idea, keep it in Library, trim it, write a brief and reimagine it
/// as a take, then compare the take with the recording.
///
/// The room has its own brief and builds its own `MobileComposition` for each take, in cover mode with the kept part
/// of the recording as its source, so Compose's draft is never read for the brief nor written. A take starts through
/// `MobileStudio.start(_:from:)` with the `.record` origin, so its progress shows here and other pages offer the
/// render strip back to it.
///
/// The kept part is cut (`ClipTrim`) into a temporary file just before a render. The recording in Library is never
/// changed; Try another cuts again from it whenever the part has changed or its file has been swept.
@MainActor @Observable
final class MobileRecordRoom {
    enum Stage: Equatable {
        /// Ready to record, or recording.
        case capture
        /// A recording is chosen: trim it and write the brief.
        case review
        /// A take from the recording, rendering or rendered.
        case take
    }

    /// What the Recording / Take switch plays.
    enum Side: Hashable { case recording, take }

    enum TrimEdge { case start, end }

    /// The longest recording, and the longest part of one a take on iPhone and iPad can follow.
    nonisolated static let limit = TimeInterval(MobilePreset.long.rawValue)
    /// Parts up to this long render in the short slot, which is quicker and lighter.
    nonisolated static let shortSlot = TimeInterval(MobilePreset.short.rawValue)
    /// The shortest recording kept.
    nonisolated static let minimum: TimeInterval = 5
    /// The shortest part of a recording a trim can keep.
    nonisolated static let shortestPart: TimeInterval = 1
    private static let briefKey = "studio.record.brief"

    let recorder: ClipRecorder
    let studio: MobileStudio
    let player: MobilePlayer

    var brief: MobileRecordBrief {
        didSet { if brief != oldValue { persist() } }
    }
    /// A style tag still being typed. It joins the brief before a take starts.
    var pendingTag = ""
    /// The recording being reviewed or reimagined.
    private(set) var recording: MobilePersonalRecording?
    /// The recording's waveform, 0…1, across its whole length.
    private(set) var peaks: [Float] = []
    /// The part of the recording a take follows, in seconds.
    private(set) var trim: ClosedRange<TimeInterval> = 0...0
    /// The take started here, while it renders and once it has ended.
    private(set) var takeID: UUID?
    /// Which take of the recording it is, counting finished ones: "take 2".
    private(set) var takeNumber = 1
    /// Library's recordings, newest first.
    private(set) var library: [MobilePersonalRecording] = []
    /// Recordings whose audio is missing; they are left out of Earlier recordings.
    private(set) var missing: Set<UUID> = []
    /// A finished recording is being kept in Library.
    private(set) var keeping = false
    /// The kept part is being cut before a take starts.
    private(set) var preparing = false
    /// The musician stopped the take; the room goes back to the brief once the render has stopped.
    private(set) var stopping = false
    /// Keeping a finished recording in Library failed. It waits in the recorder until the musician tries again or
    /// discards it, and nothing new is recorded over it meanwhile.
    private(set) var keepFailed = false
    /// Writes down the words sung in the kept part. The room has its own, so Compose's never shows here.
    let lyricsListener = ClipLyricsListener()
    /// Something the room couldn't do, in words.
    var message: String?
    var side: Side = .take
    /// The personal sound a take from here renders in, chosen with Use in Record. Each take uses its version for the
    /// studio's model.
    var sound: SoundSelection?
    /// Why the room's sound can't render on the studio's model, or nil.
    var soundIssue: SoundAdapterError? { MobileStudio.soundIssue(sound, profile: profile) }

    /// The cut part the last take followed, while its file lasts.
    @ObservationIgnored private var clip: (url: URL, range: ClosedRange<TimeInterval>, recording: UUID)?
    /// A cut in progress. A second cut waits for it, so two never race and neither removes a file the other handed out.
    @ObservationIgnored private var cutting: (token: UUID, task: Task<Void, Never>)?
    /// The cut the lyrics listener is reading, which is never removed under it.
    @ObservationIgnored private var listening: URL?
    /// Stops any audio playing in the app: a take, the mix.
    @ObservationIgnored var silence: @MainActor () -> Void = {}
    /// Whether anything in the app is audible: the microphone stays closed while it is.
    @ObservationIgnored var isAudible: @MainActor () -> Bool = { false }
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let scratch: URL
    /// The windows showing the room, and those of them that are active. One room serves every iPad window.
    @ObservationIgnored private var visibleScenes: Set<UUID> = []
    @ObservationIgnored private var activeScenes: Set<UUID> = []
    @ObservationIgnored private var peaksTask: Task<Void, Never>?
    @ObservationIgnored private var keepTask: Task<Bool, Never>?
    @ObservationIgnored private var starting = false

    init(studio: MobileStudio, player: MobilePlayer, defaults: UserDefaults = .standard,
         scratch: URL = FileManager.default.temporaryDirectory, recorder: ClipRecorder? = nil) {
        self.studio = studio
        self.player = player
        self.defaults = defaults
        self.scratch = scratch
        self.recorder = recorder ?? ClipRecorder(limit: Self.limit, minimum: Self.minimum, scratch: scratch)
        brief = defaults.data(forKey: Self.briefKey)
            .flatMap { try? JSONDecoder().decode(MobileRecordBrief.self, from: $0) } ?? MobileRecordBrief()
        observeRecorder()
    }

    // MARK: - State

    /// A take deleted in Library takes the room back to its recording.
    var stage: Stage {
        if take != nil { return .take }
        return recording == nil ? .capture : .review
    }

    var microphoneDenied: Bool {
        if case .denied = recorder.phase { return true }
        return false
    }

    /// The tab bar stands aside while recording, so nothing but Stop and Discard is in reach.
    var hidesTabBar: Bool { recorder.isRecording }

    /// The take started here, rendering or ended.
    var take: RenderMeasurement? {
        guard let takeID else { return nil }
        if let active = studio.active, active.id == takeID { return active }
        return studio.history.first { $0.id == takeID }
    }

    var isRendering: Bool { takeID != nil && studio.active?.id == takeID }

    /// Library's recordings that still have their audio, for Earlier recordings.
    var earlier: [MobilePersonalRecording] { library.filter { !missing.contains($0.id) } }

    var takeCounts: [UUID: Int] { RenderMeasurement.takeCounts(in: studio.history) }

    /// Seconds of the recording the take follows.
    var kept: TimeInterval { trim.upperBound - trim.lowerBound }

    /// The take as it would start now: the trim decides its length and decoder slot.
    var plan: MobileComposition { composition(source: plannedSource) }
    var takeSeconds: Double { plan.takeSeconds }
    var renderPreset: MobilePreset { plan.renderPreset }

    var profile: MobileRenderProfile { studio.profile.clipProfile }
    var needsSetup: Bool { !studio.isInstalled(profile) }
    var modelName: String { profile.variant.plainName }

    /// Why Reimagine can't start yet, in words, or nil.
    var validationIssue: String? {
        guard recording != nil else { return "Record or choose a recording first." }
        var brief = brief
        if !pendingTag.isEmpty { brief.tagsText += "," + pendingTag }
        if brief.isEmpty { return "Describe what it should become, or add a style." }
        return plan.validationIssue
    }

    var canReimagine: Bool {
        guard recording != nil, !keeping, !preparing, studio.active == nil, !studio.importingAudio,
              !lyricsListener.isWorking else { return false }
        if needsSetup { return true }
        return MobileStudio.supportsInference && validationIssue == nil && soundIssue == nil
    }

    /// The composition a take renders: the room's brief, cover mode, the clip as its source, and the studio's model.
    func composition(source: MobileAudioInput?) -> MobileComposition {
        var composition = MobileComposition()
        composition.mode = .cover
        composition.prompt = brief.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        composition.tagsText = brief.tagsText
        if !pendingTag.isEmpty { composition.addTags(from: pendingTag) }
        composition.lyrics = brief.lyrics
        composition.coverFollow = brief.follow
        composition.profile = profile
        composition.compute = studio.draft.compute
        composition.source = source
        return composition
    }

    private var plannedSource: MobileAudioInput? {
        recording.map { MobileAudioInput(recording: $0, url: studio.libraryStore.recordingURL($0), duration: kept) }
    }

    // MARK: - Presence

    /// A window shows the room. The microphone opens only while a window shows it, that window is active, the room
    /// is ready to record and nothing is playing.
    func arrive(_ scene: UUID, active: Bool) async {
        visibleScenes.insert(scene)
        if active { activeScenes.insert(scene) } else { activeScenes.remove(scene) }
        await syncMonitoring()
    }

    /// A window stops showing the room, at once: a recording stops and keeps what it has once no window shows the
    /// room, and the microphone closes.
    func leave(_ scene: UUID) {
        visibleScenes.remove(scene)
        activeScenes.remove(scene)
        if visibleScenes.isEmpty, recorder.isRecording { recorder.stop() }
        closeMicrophoneIfUnwanted()
        #if DEBUG
        NSLog("Cantis record room: left, microphone %@, recording %@", recorder.isMonitoring ? "open" : "closed",
              recorder.isRecording ? "running" : "stopped")
        #endif
    }

    /// A window showing the room stops being active, as for Control Center or a call: the meter closes, a
    /// recording carries on.
    func deactivate(_ scene: UUID) {
        activeScenes.remove(scene)
        closeMicrophoneIfUnwanted()
    }

    /// The app is going to the background: a recording stops and is kept, with the time iOS gives to finish
    /// keeping it, and the microphone closes.
    func enterBackground() {
        activeScenes.removeAll()
        if recorder.isRecording {
            let application = UIApplication.shared
            var assertion = UIBackgroundTaskIdentifier.invalid
            assertion = application.beginBackgroundTask(withName: "Keep the recording") {
                application.endBackgroundTask(assertion)
                assertion = .invalid
            }
            recorder.stop()
            Task {
                await keepFinished()
                if assertion != .invalid { application.endBackgroundTask(assertion) }
            }
        }
        if recorder.isMonitoring, !recorder.isRecording { recorder.stopMonitoring() }
    }

    /// Something is about to play: the microphone closes first, so playback never changes the audio session under
    /// a running input.
    func yieldMicrophone() {
        if recorder.isMonitoring, !recorder.isRecording { recorder.stopMonitoring() }
    }

    var wantsMonitoring: Bool {
        !visibleScenes.intersection(activeScenes).isEmpty && stage == .capture && !keeping && studio.active == nil
            && !isAudible()
    }

    private func closeMicrophoneIfUnwanted() {
        if !wantsMonitoring, recorder.isMonitoring, !recorder.isRecording { recorder.stopMonitoring() }
    }

    private func syncMonitoring() async {
        if wantsMonitoring {
            // Opening is cheap when the input is already open, and reopens one an interruption closed.
            await recorder.startMonitoring()
            // The permission prompt takes the scene; the room may have gone meanwhile.
            closeMicrophoneIfUnwanted()
        } else {
            closeMicrophoneIfUnwanted()
        }
    }

    func resync() {
        Task { await syncMonitoring() }
    }

    // MARK: - Library

    func refresh() async {
        let contents = await studio.libraryStore.contents()
        library = contents.recordings
        missing = contents.missingAudio
        if let recording, !library.contains(where: { $0.id == recording.id }) {
            // Deleted in Library while it was open here.
            recordAgain()
        }
    }

    // MARK: - Recording

    /// A finished recording waits for Library: recording again would lose it.
    var holdsUnkeptRecording: Bool {
        if case .finished = recorder.phase { return true }
        return false
    }

    var canRecord: Bool { !keeping && !holdsUnkeptRecording && studio.active == nil }

    func startRecording() async {
        // A second tap while the first waits for the permission prompt does nothing.
        guard canRecord, !recorder.isRecording, !starting else { return }
        starting = true
        defer { starting = false }
        silence()
        message = nil
        await recorder.record(named: Self.defaultName(at: .now))
    }

    func stopRecording() {
        recorder.stop()
    }

    /// Throws away the recording in progress, or one Library couldn't keep, at the musician's word.
    func discardRecording() {
        recorder.discard()
        keepFailed = false
        message = nil
        resync()
    }

    /// A name for a new recording until the musician gives it one: the day and the part of it.
    nonisolated static func defaultName(at date: Date, calendar: Calendar = .current) -> String {
        let part = switch calendar.component(.hour, from: date) {
        case 5..<12: "morning"
        case 12..<17: "afternoon"
        case 17..<22: "evening"
        default: "night"
        }
        return date.formatted(Date.FormatStyle(calendar: calendar, timeZone: calendar.timeZone).weekday(.wide)) + " " + part
    }

    private func observeRecorder() {
        withObservationTracking {
            _ = recorder.phase
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if case .finished = recorder.phase { await keepFinished() }
                observeRecorder()
            }
        }
    }

    /// Keeps a finished recording in Library and opens it for review. Callers that arrive while it is being kept
    /// wait for the same keep. If it fails, the recording stays where it is for Try again or Discard.
    func keepFinished() async {
        if let keepTask {
            _ = await keepTask.value
            return
        }
        guard case .finished(let take) = recorder.phase else { return }
        let levels = recorder.levels
        message = nil
        let task = Task { await keep(fileAt: take.url, levels: levels) }
        keepTask = task
        let kept = await task.value
        keepTask = nil
        keepFailed = !kept
        if kept { recorder.clearFinished() }
    }

    /// Keeps the audio at `url` in Library's recordings and opens it for review. `levels` is the live waveform
    /// recorded with it, if any; otherwise the waveform is read from the file. Returns whether it was kept.
    @discardableResult
    func keep(fileAt url: URL, levels: [Float] = []) async -> Bool {
        guard !keeping else { return false }
        keeping = true
        defer { keeping = false }
        do {
            let kept = try await studio.libraryStore.importRecording(from: url)
            studio.recordingsDidChange()
            library.removeAll { $0.id == kept.id }
            library.insert(kept, at: 0)
            missing.remove(kept.id)
            open(kept, peaks: levels.isEmpty ? nil : ClipRecorder.envelope(levels, bins: Self.waveformBins(for: kept.duration)))
            return true
        } catch {
            message = "Couldn’t keep the recording. \(error.localizedDescription)"
            return false
        }
    }

    // MARK: - Review

    /// Opens a recording for review, the whole of it kept up to the limit. Not while a take from this room renders:
    /// its progress and Stop stay on screen.
    func open(_ recording: MobilePersonalRecording, peaks known: [Float]? = nil) {
        guard !isRendering else { return }
        if self.recording?.id != recording.id {
            stopListening()
            discardClip()
            // Words taken from one recording don't belong to another.
            brief.lyrics = ""
        }
        self.recording = recording
        trim = 0...min(recording.duration, Self.limit)
        takeID = nil
        message = nil
        side = .take
        peaksTask?.cancel()
        if let known {
            peaks = known
        } else {
            peaks = []
            let url = studio.libraryStore.recordingURL(recording)
            let bins = Self.waveformBins(for: recording.duration)
            peaksTask = Task {
                let read = await MobilePreviewWaveform.read(from: url)
                guard !Task.isCancelled, self.recording?.id == recording.id else { return }
                // Drawn on the same decibel scale as the live waveform, so a recording looks the same either way.
                let levels = read.map { ClipRecorder.level(meanSquare: $0 * $0) }
                peaks = ClipRecorder.envelope(levels, bins: bins)
            }
        }
        resync()
    }

    /// Back to recording. The recording stays in Library.
    func recordAgain() {
        guard !isRendering else { return }
        stopListening()
        discardClip()
        peaksTask?.cancel()
        recording = nil
        peaks = []
        takeID = nil
        message = nil
        resync()
    }

    func rename(to name: String) async {
        guard let recording else { return }
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed != recording.title else { return }
        do {
            let renamed = try await studio.libraryStore.renameRecording(recording.id, to: trimmed)
            if self.recording?.id == renamed.id { self.recording = renamed }
            library = library.map { $0.id == renamed.id ? renamed : $0 }
            studio.recordingsDidChange()
        } catch {
            message = "Couldn’t rename the recording. \(error.localizedDescription)"
        }
    }

    /// Moves one end of the kept part, held to the recording, to at least `shortestPart` and at most `limit`.
    func moveTrim(_ edge: TrimEdge, to seconds: TimeInterval) {
        guard let recording, seconds.isFinite else { return }
        trim = Self.trimmed(trim, moving: edge, to: seconds, duration: recording.duration)
    }

    nonisolated static func trimmed(_ range: ClosedRange<TimeInterval>, moving edge: TrimEdge, to seconds: TimeInterval,
                                    duration: TimeInterval) -> ClosedRange<TimeInterval> {
        let shortest = min(shortestPart, duration)
        switch edge {
        case .start:
            let lower = min(max(seconds, max(0, range.upperBound - limit)), range.upperBound - shortest)
            return max(0, lower)...range.upperBound
        case .end:
            let upper = max(min(seconds, min(duration, range.lowerBound + limit)), range.lowerBound + shortest)
            return range.lowerBound...min(duration, upper)
        }
    }

    // MARK: - Listening

    var recordingURL: URL? { recording.map { studio.libraryStore.recordingURL($0) } }

    /// Plays or pauses the kept part of the recording, from the start of the part.
    func previewRecording() throws {
        guard let url = recordingURL else { return }
        if player.url == url, player.isPlaying {
            player.pause()
            return
        }
        if player.url != url || player.currentTime < trim.lowerBound || player.currentTime >= trim.upperBound - 0.05 {
            try player.seek(to: trim.lowerBound, in: url)
        }
        try player.toggle(url)
    }

    /// Where the review's playback is, from the start of the kept part, or nil when it isn't loaded.
    var previewPosition: TimeInterval? {
        guard let url = recordingURL, player.url == url else { return nil }
        return min(max(0, player.currentTime - trim.lowerBound), kept)
    }

    /// Stops the review's playback at the end of the kept part.
    func previewTick() {
        guard let url = recordingURL, player.url == url, player.isPlaying, player.currentTime >= trim.upperBound else { return }
        player.pause()
        try? player.seek(to: trim.lowerBound, in: url)
    }

    /// The audio each side of the switch plays: the part the take followed, or the take.
    func url(for side: Side) -> URL? {
        switch side {
        case .take:
            guard let take, take.status == .complete, MobileLibraryStore.hasFile(at: take.audio) else { return nil }
            return take.audio
        case .recording:
            if let source = take?.composition?.source, source.isAvailable { return source.url }
            if let clip, MobileLibraryStore.hasFile(at: clip.url) { return clip.url }
            return nil
        }
    }

    /// Plays or pauses the side the switch shows.
    func toggleListening() async throws {
        if url(for: side) == nil, side == .recording { _ = try await prepareClip() }
        guard let url = url(for: side) else { return }
        yieldMicrophone()
        try player.toggle(url)
    }

    /// Changes side, keeping the place and whether it plays.
    func listen(to next: Side) async throws {
        guard next != side else { return }
        let previous = url(for: side)
        side = next
        if url(for: next) == nil, next == .recording { _ = try await prepareClip() }
        guard let target = url(for: next) else { return }
        let loaded = previous != nil && player.url == previous
        let time = loaded ? player.currentTime : 0
        let playing = loaded && player.isPlaying
        if playing { player.pause() }
        try player.seek(to: time, in: target)
        if playing { try player.toggle(target) }
    }

    /// Where the switch's playback is, or nil when neither side is loaded.
    var listeningPosition: TimeInterval? {
        guard let url = player.url, url == self.url(for: .take) || url == self.url(for: .recording) else { return nil }
        return player.currentTime
    }

    /// Whether the player holds audio this room shows, so the workspace needn't show its own playback strip.
    func shows(_ url: URL?) -> Bool {
        guard let url else { return false }
        return url == recordingURL || url == self.url(for: .take) || url == self.url(for: .recording)
    }

    private func stopListening() {
        if shows(player.url) { player.stop() }
    }

    // MARK: - Takes

    /// Starts a take from the kept part. Without a model, opens Models instead, as Compose's button does.
    func reimagine(openModels: () -> Void) async {
        guard canReimagine, let recording else { return }
        if needsSetup {
            openModels()
            return
        }
        commitPendingTag()
        message = nil
        studio.recordMessage = nil
        preparing = true
        let part: (url: URL, range: ClosedRange<TimeInterval>)
        do {
            part = try await prepareClip()
        } catch {
            preparing = false
            message = error.localizedDescription
            return
        }
        preparing = false
        guard self.recording?.id == recording.id, studio.active == nil else { return }
        // The part that was cut, whatever the trim has done since.
        let source = MobileAudioInput(recording: recording, url: part.url,
                                      duration: part.range.upperBound - part.range.lowerBound)
        let number = (takeCounts[recording.id] ?? 0) + 1
        guard let id = studio.start(composition(source: source), from: .record, sound: sound) else {
            message = studio.recordMessage
            return
        }
        takeNumber = number
        takeID = id
        side = .take
        resync()
    }

    /// Stops the take that renders; the room returns to the brief once it has stopped.
    func stopTake() {
        guard isRendering else { return }
        stopping = true
        studio.cancel()
    }

    /// Called as the take changes, so a take the musician stopped returns the room to the brief, and a take
    /// deleted in Library is forgotten.
    func takeChanged() {
        if takeID != nil, take == nil {
            takeID = nil
            stopping = false
            return
        }
        guard stopping, !isRendering else { return }
        stopping = false
        if take?.status == .cancelled { backToBrief() }
    }

    /// Back to the recording and its brief. The take stays in Library.
    func backToBrief() {
        guard !isRendering else { return }
        if let take, player.url == take.audio { player.stop() }
        takeID = nil
        studio.recordMessage = nil
    }

    func commitPendingTag() {
        guard !pendingTag.isEmpty else { return }
        var composition = MobileComposition()
        composition.tagsText = brief.tagsText
        composition.addTags(from: pendingTag)
        pendingTag = ""
        brief.tagsText = composition.tagsText
    }

    /// The kept part as a file and the range it holds, cut from the recording in Library unless the last cut still
    /// holds it. One cut at a time: a second waits for the first.
    func prepareClip() async throws -> (url: URL, range: ClosedRange<TimeInterval>) {
        while let cutting { await cutting.task.value }
        guard let recording else { throw ClipTrim.TrimError.invalidRange }
        let range = trim
        if let clip, clip.recording == recording.id, clip.range == range, MobileLibraryStore.hasFile(at: clip.url) {
            return (clip.url, range)
        }
        let source = studio.libraryStore.recordingURL(recording)
        let token = UUID()
        let work = Task { try await Self.cut(source, range: range, in: scratch) }
        cutting = (token, Task { _ = try? await work.value })
        defer { if cutting?.token == token { cutting = nil } }
        let url = try await work.value
        discardClip()
        clip = (url, range, recording.id)
        return (url, range)
    }

    /// Writes down the words sung in the kept part into the empty lyrics: only while the room still holds the same
    /// recording, the same part and no lyrics.
    func takeWords() async {
        guard let recording, !lyricsListener.isWorking else { return }
        do {
            let part = try await prepareClip()
            listening = part.url
            lyricsListener.listen(to: part.url) { [weak self] words in
                guard let self else { return }
                listening = nil
                guard self.recording?.id == recording.id, trim == part.range, brief.lyrics.isEmpty else { return }
                brief.lyrics = words
                AccessibilityNotification.Announcement("Lyrics taken from the recording.").post()
            }
        } catch {
            message = error.localizedDescription
        }
    }

    @concurrent private static func cut(_ source: URL, range: ClosedRange<TimeInterval>, in scratch: URL) async throws -> URL {
        try ClipTrim.keep(source, from: range.lowerBound, to: range.upperBound, in: scratch)
    }

    /// Removes the last cut part, unless a render is reading it. Only a temporary cut is ever removed: a part that
    /// keeps the whole recording is the recording's own file.
    private func discardClip() {
        guard let clip else { return }
        self.clip = nil
        let folder = clip.url.deletingLastPathComponent()
        guard folder.lastPathComponent.hasPrefix(TemporaryWork.prefix),
              studio.active?.composition?.source?.url != clip.url,
              !(lyricsListener.isWorking && listening == clip.url) else { return }
        if shows(player.url), player.url == clip.url { player.stop() }
        try? FileManager.default.removeItem(at: folder)
    }

    /// The take ended on screen: it is here already, so it needs no take-ready pill.
    func acknowledgeTake() {
        guard let takeID, !isRendering else { return }
        studio.acknowledgeResult(takeID)
    }

    // MARK: - Helpers

    /// Bars for a waveform of a recording `duration` long: about five a second, up to 150.
    nonisolated static func waveformBins(for duration: TimeInterval) -> Int {
        max(24, min(150, Int((duration * 5).rounded())))
    }

    nonisolated static func clock(_ seconds: TimeInterval) -> String {
        Duration.seconds(max(0, seconds).rounded(.down)).formatted(.time(pattern: .minuteSecond))
    }

    private func persist() {
        if let data = try? JSONEncoder().encode(brief) { defaults.set(data, forKey: Self.briefKey) }
    }

    // MARK: - Demo

    #if DEBUG
    /// `--ui-demo-record <audio path>` keeps that file as a recording and opens it for review with a brief typed;
    /// `--ui-demo-record-live` opens the room and starts recording; `--ui-demo-record-reimagine` then presses
    /// Reimagine, which runs the demo renderer when `--ui-demo-render` is also given. Simulator only: the demo writes
    /// to Library, and only the simulator never holds a musician's own.
    static let demoReviewFlag = "--ui-demo-record"
    static let demoLiveFlag = "--ui-demo-record-live"
    static let demoReimagineFlag = "--ui-demo-record-reimagine"

    static var demoRequested: Bool {
        #if targetEnvironment(simulator)
        let arguments = ProcessInfo.processInfo.arguments
        return arguments.contains(demoReviewFlag) || arguments.contains(demoLiveFlag)
        #else
        false
        #endif
    }

    func runDemo(openModels: () -> Void) async {
        #if targetEnvironment(simulator)
        let arguments = ProcessInfo.processInfo.arguments
        if arguments.contains(Self.demoLiveFlag) {
            try? await Task.sleep(for: .seconds(1.2))
            await startRecording()
            NSLog("Cantis record demo: %@", recorder.isRecording ? "recording" : "couldn’t record: \(String(describing: recorder.phase))")
            return
        }
        guard let index = arguments.firstIndex(of: Self.demoReviewFlag), arguments.indices.contains(index + 1) else { return }
        let url = URL(filePath: arguments[index + 1])
        await refresh()
        guard await keep(fileAt: url) else {
            NSLog("Cantis record demo: couldn’t keep %@: %@", url.path, message ?? "")
            return
        }
        if brief.isEmpty {
            brief.prompt = "a warm lo-fi band with brushed drums and upright bass"
            brief.tagsText = "lofi, jazz"
        }
        if let recording, recording.duration > 24 { moveTrim(.end, to: min(recording.duration - 3, Self.limit)) }
        guard arguments.contains(Self.demoReimagineFlag) else { return }
        try? await Task.sleep(for: .seconds(1.5))
        await reimagine(openModels: openModels)
        NSLog("Cantis record demo: %@", takeID == nil ? "Reimagine unavailable: \(message ?? validationIssue ?? "")" : "reimagining")
        #endif
    }
    #endif
}
