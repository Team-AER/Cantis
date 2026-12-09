import Foundation
import Observation
import SwiftData

extension AppConstants {
    /// The longest recording the Mac's Record room keeps, in seconds.
    static let macRecordingLimit: TimeInterval = 120
    /// The shortest recording kept, and the shortest part trimming can keep, in seconds.
    static let recordingMinimum: TimeInterval = 5
    /// The styles Record offers first: the ones a hummed or sung idea is most often reimagined as.
    static let reimagineTags = ["lofi", "jazz", "piano", "strings", "cinematic"]
}

/// The Record room on the Mac: record an idea, review and trim it, write a brief and reimagine it as a take.
///
/// Record keeps its own draft (`draft`), apart from Compose's, so a brief written here never replaces what the
/// musician has in Compose, and a render started here reports its progress here. The engine renders one take at a
/// time, so a render on either page holds the other's back (`NativeInferenceEngine.busyHint`).
///
/// Every finished recording is kept in Library's recordings at once; the card then works from the library copy. The
/// part kept by trimming is cut (`ClipTrim`) only when Reimagine is pressed, into a temporary file that goes once the
/// render ends, so each new take is cut again from the library recording.
@MainActor
@Observable
final class RecordRoomViewModel {
    /// What the recording card shows.
    enum Stage: Equatable {
        /// Nothing recorded or chosen yet.
        case empty
        /// The microphone is off limits; the words say where to allow it.
        case denied(String)
        case recording
        /// A finished recording is being copied into Library.
        case keeping
        /// The finished recording couldn't be copied into Library: it waits, to try again or discard.
        case keepFailed(String)
        /// A recording to listen to, trim and reimagine.
        case review
    }

    /// What the take card's switch plays.
    enum Source: Hashable { case recording, take }

    /// The recording on the card: a recording in Library.
    struct Recording: Equatable {
        let id: UUID
        let title: String
        let url: URL
        let duration: TimeInterval
        let createdAt: Date
    }

    let recorder: ClipRecorder
    /// Record's own draft, always reimagining (`GenerationMode.cover`) the recording on the card.
    let draft: GenerationViewModel
    /// Plays the recording and its take on this page.
    let audition = AudioPlayerService()
    private let recordings: RecordingLibraryViewModel

    /// Pauses the library player and the mix before Record plays or records.
    @ObservationIgnored var willPlay: () -> Void = {}
    /// Where takes are saved and counted. Set by the page.
    @ObservationIgnored var context: ModelContext?

    private(set) var recording: Recording?
    /// The kept part of the recording, in seconds.
    private(set) var trimStart: TimeInterval = 0
    private(set) var trimEnd: TimeInterval = 0
    /// The recording's waveform for the card, loudest peak per bar, 0...1.
    private(set) var peaks: [Float] = []
    private(set) var keeping = false
    /// Something went wrong keeping or cutting the recording.
    private(set) var issue: String?
    /// The take on the take card: the latest made from the recording on the card.
    private(set) var take: GeneratedTrack?
    /// The take's number among the recording's takes, oldest first.
    private(set) var takeNumber = 0
    private(set) var takePeaks: [Float] = []
    /// What the take card plays.
    private(set) var listening: Source = .recording
    /// What the player holds now, if anything.
    private(set) var loaded: Source?
    /// Takes made from each library recording.
    private(set) var takeCounts: [UUID: Int] = [:]
    /// True while the kept part is cut, before the render begins.
    private(set) var preparing = false

    /// Whether the page opens the input to show its level. A Debug demo without a microphone turns it off.
    @ObservationIgnored var monitors = true
    /// The recorder's phase, or a Debug launch argument's stand-in for screenshots (`--ui-demo-record-phase`).
    @ObservationIgnored var phaseOverride: ClipRecorder.Phase?
    /// The cut part the running render reads, removed once it ends.
    @ObservationIgnored private var cutClip: URL?
    @ObservationIgnored private var recordingAtRender: UUID?
    @ObservationIgnored private var trimWatch: Task<Void, Never>?
    @ObservationIgnored private var peakRead: Task<Void, Never>?
    @ObservationIgnored private var takePeakRead: Task<Void, Never>?
    @ObservationIgnored private var lastRenderState: GenerationState = .idle
    /// The copy into Library in flight, so quitting can wait for it.
    @ObservationIgnored private var keepTask: Task<Void, Never>?
    /// The kept part cut for "From the recording", removed once the words are in.
    @ObservationIgnored private var wordsClip: URL?
    private let log = AppLogger.shared

    init(recorder: ClipRecorder, draft: GenerationViewModel, recordings: RecordingLibraryViewModel) {
        self.recorder = recorder
        self.draft = draft
        self.recordings = recordings
        draft.mode = .cover
        draft.prompt = ""
        draft.lyrics = ""
        draft.tags = []
        followRecorder()
        followRender()
    }

    // MARK: - What the page shows

    var phase: ClipRecorder.Phase { phaseOverride ?? recorder.phase }

    var stage: Stage { Self.stage(phase: phase, recording: recording, keeping: keeping, keepIssue: issue) }

    /// The card's stage for a recorder phase: a recording that failed or stopped short leaves the card as it was.
    /// `keepIssue` is why the last copy into Library failed, if it did.
    static func stage(phase: ClipRecorder.Phase, recording: Recording?, keeping: Bool, keepIssue: String? = nil) -> Stage {
        switch phase {
        case .recording: return .recording
        case .finished:
            if !keeping, let keepIssue { return .keepFailed(keepIssue) }
            return .keeping
        case .denied(let message): return recording == nil ? .denied(message) : .review
        case .ready, .failed: break
        }
        if keeping { return .keeping }
        return recording == nil ? .empty : .review
    }

    /// Why the last recording wasn't kept, such as a recording under five seconds.
    var recordingIssue: String? {
        if case .failed(let message) = phase { return message }
        return issue
    }

    var deniedMessage: String? {
        if case .denied(let message) = phase { return message }
        return nil
    }

    var isRecording: Bool { phase == .recording }
    /// A finished recording not yet in Library: being copied, or waiting after a failed copy.
    var holdsUnkeptRecording: Bool {
        if case .finished = recorder.phase { return true }
        return keeping
    }
    /// Recording, keeping, cutting or rendering: work a page change shouldn't lose.
    var isBusy: Bool { isRecording || holdsUnkeptRecording || preparing || draft.state.isBusy }

    /// Seconds kept by the trim.
    var keptLength: TimeInterval { max(0, trimEnd - trimStart) }
    /// Whether trimming leaves the whole recording.
    var keepsWhole: Bool {
        guard let recording else { return true }
        return trimStart <= 0.05 && trimEnd >= recording.duration - 0.05
    }

    /// Why Reimagine can't start, or nil when it can.
    var reimagineHint: String? {
        if recording == nil { return "Record an idea first." }
        if isRecording || holdsUnkeptRecording { return "Wait until the new recording is kept." }
        if let hint = draft.missingInput, hint != "Choose a source clip.", hint != "Choose a readable audio file." {
            return hint == "Describe your music to get started." ? "Say how it should sound." : hint
        }
        if keptLength + 1e-6 < min(AppConstants.recordingMinimum, recording?.duration ?? 0) {
            return "Keep at least \(Int(AppConstants.recordingMinimum)) seconds."
        }
        return nil
    }

    var isRendering: Bool { preparing || draft.state.isBusy }

    /// Takes made from library recording `id`.
    func takeCount(_ id: UUID) -> Int { takeCounts[id] ?? 0 }

    // MARK: - Recording

    /// Starts recording a new idea, pausing anything playing first.
    func record() async {
        guard !isRecording, !holdsUnkeptRecording, !isRendering else { return }
        issue = nil
        stopListening()
        willPlay()
        await recorder.record(named: nil)
    }

    /// Stops recording; a long enough recording is kept in Library.
    func stopRecording() {
        recorder.stop()
        handlePhase()
    }

    /// Stops a recording in progress and throws it away.
    func discardRecording() {
        guard isRecording else { return }
        recorder.discard()
    }

    /// Throws away a finished recording that couldn't be kept, so a new one can be made.
    func discardUnkept() {
        guard case .finished = recorder.phase, !keeping else { return }
        recorder.discard()
        issue = nil
    }

    /// Clears a note about the last recording.
    func dismissIssue() {
        issue = nil
        if case .failed = recorder.phase { recorder.discard() }
    }

    /// Copies a finished recording into Library and puts the library copy on the card. The scratch file goes once the
    /// copy is safe; if the copy fails it stays, so Try again can keep it.
    func keep(_ finished: ClipRecorder.Take) async {
        if let keepTask { return await keepTask.value }
        let task = Task {
            await copyIntoLibrary(finished)
            keepTask = nil
        }
        keepTask = task
        await task.value
    }

    private func copyIntoLibrary(_ finished: ClipRecorder.Take) async {
        keeping = true
        issue = nil
        defer { keeping = false }
        do {
            let kept = try await recordings.keep(finished.url)
            guard let entry = recordings.recordings.first(where: { Self.same(recordings.url(for: $0), kept) }) else {
                throw CocoaError(.fileNoSuchFile)
            }
            recorder.clearFinished()
            // A new recording always comes onto the card, whatever else is going on.
            load(entry, force: true)
        } catch {
            log.error("Couldn’t keep the recording: \(error.localizedDescription)", category: .app)
            issue = "Cantis couldn’t keep the recording. \(error.localizedDescription)"
        }
    }

    /// Keeps the finished recording again after a failed copy.
    func retryKeep() {
        guard case .finished(let finished) = recorder.phase else { return }
        issue = nil
        Task { await keep(finished) }
    }

    /// Quitting: a recording in progress stops and, like one being copied, is in Library before Cantis goes, so the
    /// quit-time sweep of scratch folders never takes it. Returns once nothing is left to keep.
    func finishBeforeQuit() async {
        if isRecording { recorder.stop() }
        if let keepTask { await keepTask.value }
        if case .finished(let finished) = recorder.phase, issue == nil { await keep(finished) }
    }

    /// Whether quitting has to wait for `finishBeforeQuit()`.
    var needsToFinishBeforeQuit: Bool {
        if isRecording || keepTask != nil { return true }
        if case .finished = recorder.phase, issue == nil { return true }
        return false
    }

    /// Chooses an input; nil follows the system's.
    func select(_ input: ClipRecorder.Input?) { recorder.select(input) }

    // MARK: - The card

    /// Puts a library recording on the card, with its latest take.
    func load(_ entry: LibraryRecording, force: Bool = false) {
        guard force || (!isRendering && !isRecording && !holdsUnkeptRecording) else { return }
        stopListening()
        let url = recordings.url(for: entry)
        recording = Recording(id: entry.id, title: entry.title, url: url, duration: entry.duration, createdAt: entry.createdAt)
        trimStart = 0
        trimEnd = entry.duration
        issue = nil
        draft.mode = .cover
        draft.useRecording(entry.id, clip: url)
        readPeaks(of: url)
        refreshTakes()
    }

    /// Library changed: a recording deleted there leaves the card, and counts follow new takes.
    func libraryChanged() {
        if let recording, !recordings.recordings.contains(where: { $0.id == recording.id }), !isRendering {
            stopListening()
            self.recording = nil
            peaks = []
            take = nil
            takePeaks = []
            draft.sourceAudioURL = nil
        }
        refreshTakes()
    }

    /// Moves the kept part's ends, keeping at least the minimum (or the whole of a shorter recording).
    func setTrim(start: TimeInterval? = nil, end: TimeInterval? = nil) {
        guard let recording else { return }
        let total = recording.duration
        let least = min(AppConstants.recordingMinimum, total)
        if let start { trimStart = min(max(0, start), trimEnd - least) }
        if let end { trimEnd = max(min(total, end), trimStart + least) }
        trimStart = max(0, trimStart)
        trimEnd = min(total, trimEnd)
    }

    // MARK: - Listening

    /// The position in what plays, in seconds.
    var position: TimeInterval { audition.currentTime }
    var isPlaying: Bool { audition.isPlaying }

    /// Plays or pauses the kept part of the recording, from the card.
    func toggleRecording() {
        if loaded == .recording, audition.isPlaying { return audition.pause() }
        listen(to: .recording, play: true)
    }

    /// Plays or pauses what the take card's switch chose.
    func toggleListening() {
        if loaded == listening, audition.isPlaying { return audition.pause() }
        listen(to: listening, play: true)
    }

    /// Moves playback of the recording to `seconds`, inside the kept part.
    func seekRecording(to seconds: TimeInterval) {
        if loaded != .recording { listen(to: .recording, play: false) }
        audition.seek(to: min(max(seconds, trimStart), trimEnd))
    }

    /// Moves playback of what the take card plays to `share` of its length.
    func seekListening(to share: Double) {
        if loaded != listening { listen(to: listening, play: false) }
        let length = listening == .recording ? keptLength : audition.duration
        audition.seek(to: absolutePosition(min(1, max(0, share)) * length, in: listening))
    }

    /// Switches between the recording and its take, keeping the place in the music and whether it plays.
    func switchListening(to source: Source) {
        guard source != listening else { return }
        let playing = audition.isPlaying
        let offset = loaded.map { relativePosition(in: $0) } ?? 0
        listening = source
        guard loaded != nil else { return }
        load(source)
        audition.seek(to: absolutePosition(offset, in: source))
        if playing { play() }
    }

    /// Stops playback and lets go of the file.
    func stopListening() {
        trimWatch?.cancel()
        audition.stop()
        loaded = nil
    }

    private func listen(to source: Source, play shouldPlay: Bool) {
        listening = source
        if loaded != source {
            load(source)
            audition.seek(to: absolutePosition(0, in: source))
        } else if source == .recording, audition.currentTime < trimStart || audition.currentTime >= trimEnd - 0.05 {
            audition.seek(to: trimStart)
        }
        if shouldPlay { play() }
    }

    private func load(_ source: Source) {
        let url: URL? = switch source {
        case .recording: recording?.url
        case .take: take.flatMap { Self.isLive($0) ? $0.audioFilePath : nil }.flatMap(FileUtilities.resolveAudioPath)
        }
        guard let url else { return }
        do {
            try audition.load(url: url)
            loaded = source
        } catch {
            loaded = nil
            issue = "Cantis couldn’t play this. \(error.localizedDescription)"
        }
    }

    private func play() {
        willPlay()
        audition.play()
        watchTrim()
    }

    /// The recording plays only its kept part.
    private func watchTrim() {
        trimWatch?.cancel()
        guard loaded == .recording else { return }
        trimWatch = Task { [weak self] in
            while let self, !Task.isCancelled, self.audition.isPlaying, self.loaded == .recording {
                if self.audition.currentTime >= self.trimEnd {
                    self.audition.pause()
                    self.audition.seek(to: self.trimStart)
                    return
                }
                try? await Task.sleep(for: .milliseconds(40))
            }
        }
    }

    private func relativePosition(in source: Source) -> TimeInterval {
        source == .recording ? max(0, audition.currentTime - trimStart) : audition.currentTime
    }

    private func absolutePosition(_ offset: TimeInterval, in source: Source) -> TimeInterval {
        switch source {
        case .recording: min(trimStart + offset, max(trimStart, trimEnd - 0.05))
        case .take: min(offset, max(0, audition.duration - 0.05))
        }
    }

    // MARK: - Reimagining

    /// Cuts the kept part from the library recording and renders a take from it with the brief.
    func reimagine() async {
        guard let recording, let context, !isRendering, !isRecording, !holdsUnkeptRecording, reimagineHint == nil else { return }
        preparing = true
        issue = nil
        if loaded == .take { stopListening() } else { audition.pause() }
        removeCutClip()
        let source = recording.url, start = trimStart, end = trimEnd
        let whole = keepsWhole
        do {
            let clip = whole ? source : try await Task.detached(priority: .userInitiated) {
                try ClipTrim.keep(source, from: start, to: end)
            }.value
            if clip != source { cutClip = clip }
            preparing = false
            // The recording may have changed while the part was cut.
            guard self.recording?.id == recording.id else { return removeCutClip() }
            draft.mode = .cover
            draft.useRecording(recording.id, clip: clip)
            // Each take is new: a fresh seed every time.
            draft.seedText = ""
            recordingAtRender = recording.id
            draft.generate(in: context)
            // A render refused before it began (a missing input, say) leaves nothing to follow: tidy up now.
            if !draft.state.isBusy { settleRender() }
        } catch {
            preparing = false
            removeCutClip()
            issue = error.localizedDescription
        }
    }

    /// The sung words of the kept part, for the lyric sheet: the part is cut if trimmed, transcribed, and its words
    /// land only while the draft still reimagines this recording, even if Reimagine cut a new clip meanwhile.
    func takeWords(listener: ClipLyricsListener, undoManager: UndoManager?) async {
        guard let recording, !listener.isWorking else { return }
        removeWordsClip()
        let source = recording.url, start = trimStart, end = trimEnd
        let clip: URL
        if keepsWhole {
            clip = source
        } else {
            do {
                clip = try await Task.detached(priority: .userInitiated) { try ClipTrim.keep(source, from: start, to: end) }.value
            } catch {
                issue = error.localizedDescription
                return
            }
            wordsClip = clip
        }
        guard self.recording?.id == recording.id else { return removeWordsClip() }
        LyricPenBar.takeWords(from: clip, into: draft, recording: recording.id, listener: listener, undoManager: undoManager)
    }

    /// The words are in, or listening stopped: the cut part goes.
    func wordsSettled() { removeWordsClip() }

    private func removeWordsClip() {
        guard let wordsClip else { return }
        try? FileManager.default.removeItem(at: wordsClip.deletingLastPathComponent())
        self.wordsClip = nil
    }

    /// Stops the render.
    func cancelRender() {
        draft.cancel()
    }

    /// Clears a failed render's note.
    func dismissRenderFailure() {
        if case .failed = draft.state { draft.state = .idle }
    }

    /// The draft's render moved on: a saved take goes on the card; once it ends the cut part goes and the draft
    /// reimagines the whole library recording again (so "From the recording" hears all of it).
    func renderChanged() {
        let state = draft.state
        guard state != lastRenderState else { return }
        lastRenderState = state
        guard !state.isBusy else { return }
        if state == .completed, let made = draft.lastTrack, Self.isLive(made),
           made.sourceRecordingID == recording?.id, made.sourceRecordingID == recordingAtRender {
            show(made)
            listening = .take
        }
        settleRender()
    }

    /// Once no render runs: the cut part goes and the draft hears the whole recording on the card again.
    private func settleRender() {
        removeCutClip()
        recordingAtRender = nil
        if let recording, draft.sourceAudioURL != recording.url { draft.useRecording(recording.id, clip: recording.url) }
        refreshTakeCounts()
    }

    /// A take still in the library: one deleted there must not be read.
    static func isLive(_ take: GeneratedTrack) -> Bool { !take.isDeleted && take.modelContext != nil }

    private func show(_ made: GeneratedTrack?) {
        if loaded == .take { stopListening() }
        let made = made.flatMap { Self.isLive($0) ? $0 : nil }
        take = made
        takePeaks = []
        takePeakRead?.cancel()
        guard let made, let url = made.audioFilePath.flatMap(FileUtilities.resolveAudioPath) else { return }
        takeNumber = recording.flatMap { takeCounts[$0.id] }.map { max($0, 1) } ?? 1
        takePeakRead = Task { [weak self] in
            let peaks = await PlayerViewModel.extractWaveform(from: url, targetSampleCount: 90)
            guard !Task.isCancelled else { return }
            self?.takePeaks = peaks
        }
    }

    private func refreshTakes() {
        refreshTakeCounts()
        guard let recording, let context else { return show(nil) }
        let takes = (try? HistoryService(context: context).takes(fromRecording: recording.id)) ?? []
        show(takes.first)
        takeNumber = takes.count
        if take == nil { listening = .recording }
    }

    private func refreshTakeCounts() {
        guard let context else { return }
        takeCounts = (try? HistoryService(context: context).takeCounts()) ?? takeCounts
        if let take, !Self.isLive(take) {
            self.take = nil
            takePeaks = []
            if loaded == .take { stopListening() }
            if listening == .take { listening = .recording }
        }
        if let take, let recording, take.sourceRecordingID == recording.id {
            takeNumber = takeCounts[recording.id] ?? takeNumber
        }
    }

    private func removeCutClip() {
        guard let cutClip else { return }
        try? FileManager.default.removeItem(at: cutClip.deletingLastPathComponent())
        self.cutClip = nil
    }

    private func readPeaks(of url: URL) {
        peaks = []
        peakRead?.cancel()
        peakRead = Task { [weak self] in
            let peaks = await PlayerViewModel.extractWaveform(from: url, targetSampleCount: 120)
            guard !Task.isCancelled else { return }
            self?.peaks = peaks
        }
    }

    /// Quitting: the input and the player close.
    func shutDown() {
        if isRecording { recorder.stop() }
        removeWordsClip()
        recorder.stopMonitoring()
        trimWatch?.cancel()
        audition.shutdown()
    }

    // MARK: - Following

    private func followRecorder() {
        withObservationTracking {
            _ = recorder.phase
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                self?.handlePhase()
                self?.followRecorder()
            }
        }
    }

    private func followRender() {
        withObservationTracking {
            _ = draft.state
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                self?.renderChanged()
                self?.followRender()
            }
        }
    }

    /// A finished recording, stopped by hand or at the limit, is kept at once.
    private func handlePhase() {
        guard case .finished(let finished) = recorder.phase, keepTask == nil, issue == nil else { return }
        Task { await keep(finished) }
    }

    private static func same(_ a: URL, _ b: URL) -> Bool {
        a.standardizedFileURL.resolvingSymlinksInPath().path == b.standardizedFileURL.resolvingSymlinksInPath().path
    }

    // MARK: - Words

    /// "1:02": minutes and seconds.
    static func clock(_ seconds: TimeInterval) -> String {
        guard seconds.isFinite else { return "0:00" }
        let whole = Int(max(0, seconds).rounded(.down))
        return String(format: "%d:%02d", whole / 60, whole % 60)
    }

    /// When a recording was made, in a few words: "Just now", "14:32", "Yesterday", "Dec 6".
    static func when(_ date: Date, now: Date = .now, calendar: Calendar = .current) -> String {
        if now.timeIntervalSince(date) < 60 { return "Just now" }
        if calendar.isDate(date, inSameDayAs: now) { return date.formatted(date: .omitted, time: .shortened) }
        if let yesterday = calendar.date(byAdding: .day, value: -1, to: now), calendar.isDate(date, inSameDayAs: yesterday) {
            return "Yesterday"
        }
        return date.formatted(.dateTime.month(.abbreviated).day())
    }

    /// "3 takes", "1 take", "no takes yet".
    static func takes(_ count: Int) -> String {
        switch count {
        case 0: "no takes yet"
        case 1: "1 take"
        default: "\(count) takes"
        }
    }
}
