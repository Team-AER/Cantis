import CoreGraphics
import Foundation
import Observation
import UIKit
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Apple Intelligence on iPhone and iPad: the lyric writer behind Compose's lyrics, the cover artist behind a take
/// page's cover desk, and the covers drawn for new takes while they are pressed.
///
/// One lives for the app's lifetime, so a lyric sheet that is writing, or a crate that is drawing, survives a tab
/// switch, a fold or a size change. Pages read it from the environment.
///
/// - Lyrics: `writeLyrics(for:undoManager:)` and `refineLyrics(_:for:undoManager:)` write into Compose's draft, and
///   `inkPhase` says what Compose's lyric ink shows. `handOffLyrics(undoManager:)` writes the finished sheet into the
///   draft as one undoable change on the scene's `UndoManager`, so Undo, shake to undo and ⌘Z put back what was
///   there. `prewarmLyrics()` loads Apple's model when the lyrics come into view.
/// - Covers: `artist` serves the one take page whose desk is open (`deskTake`). `openDesk(for:)` and `requestDesk`
///   start it; `setCover(_:for:actionName:undoManager:)` changes the take's cover through `MobileStudio`, undoably.
/// - New takes: with `coverEachTake` on, `renderStarted(_:)` asks `pressArtist` for one cover while the take renders:
///   drawn by Apple Intelligence where it can draw unattended, otherwise a studio print, after which the take page
///   offers to draw one with Image Playground (`suggestsDrawnCover(_:)`). A cover ready when the take finishes waits for Compose's pressing to come to rest
///   (`applyPressedCover(_:)`), so the jacket cross-develops into it before the sleeve is handed to the pill; with
///   no pressing on screen it goes straight onto the take.
@MainActor @Observable
final class MobileIntelligence {
    static let coverEachTakeKey = "intelligence.coverEachTake"

    let writer: LyricWriter
    /// The take page's cover desk.
    let artist: CoverArtist
    /// Covers for new takes, drawn while they render.
    let pressArtist: CoverArtist

    private(set) var lyricAvailability: IntelligenceAvailability?
    /// Whether this device can show any Apple Intelligence feature at all. False only on ineligible hardware, where
    /// the controls are left out entirely.
    var isEligible: Bool {
        if lyricAvailability?.issue?.kind == .deviceNotEligible { return false }
        if case .unavailable(let issue) = artist.capability, issue.kind == .deviceNotEligible { return false }
        return true
    }

    /// Whether Apple Intelligence can make covers on this device: drawn by Image Playground (automatically, or
    /// embedded in the take page's desk), or art-directed and pressed by Cantis where image generation isn't here.
    /// Covers are always made inside the desk; Image Playground is never presented as a sheet of its own.
    var offersCovers: Bool { artist.capability.canMake }

    /// Whether a new take can have a cover made for it while it renders: drawn where Image Playground can draw
    /// unattended, a studio print otherwise.
    var coversAreAutomatic: Bool { offersCovers }

    /// New takes that got a studio print while they rendered because Image Playground can't draw unattended here.
    private(set) var printedTakes: Set<UUID> = []

    /// Whether a take's page should offer to draw it an Apple Intelligence cover in Image Playground.
    func suggestsDrawnCover(_ id: UUID) -> Bool {
        artist.capability == .playground && printedTakes.contains(id) && deskTake != id
    }

    func dismissDrawnCoverSuggestion(_ id: UUID) {
        printedTakes.remove(id)
    }

    // MARK: Lyrics

    /// The draft's lyrics before the latest write or refinement, which its undo puts back.
    private(set) var lyricsBefore: String?
    /// The lyrics the writer last handed to the draft, to tell an untouched result from the musician's own edit.
    private(set) var lyricsHandedOff: String?
    /// The finished sheet has dissolved into the field.
    private var handedOff = true

    /// What Compose's lyric ink shows, or nil when the field is the musician's.
    var inkPhase: LyricInk.Phase? {
        guard !handedOff else { return nil }
        switch writer.state {
        case .writing: return .writing
        case .finished: return .finished
        // Stopping keeps the lines already written.
        case .cancelled: return writer.sheet.isEmpty ? nil : .finished
        case .idle, .failed: return nil
        }
    }

    // MARK: Cover desk

    /// The take whose page has the cover desk open, or nil.
    private(set) var deskTake: UUID?
    /// A take asked to open its desk from outside its page, such as Library's context menu.
    var deskRequest: UUID?
    /// The candidate chosen in the open desk's crate. Kept here, not on the page, so a fold or a size change that
    /// rebuilds the page keeps the choice.
    var coverSelection: CoverArtist.Candidate.ID?
    /// How many take pages for each take are on screen. A desk whose page has gone for good closes.
    @ObservationIgnored private var deskPages: [UUID: Int] = [:]
    @ObservationIgnored private var deskWatch: Task<Void, Never>?

    // MARK: Covers for new takes

    /// "Make a cover for each new take". Only offered, and only honoured, while covers are automatic.
    var coverEachTake: Bool {
        didSet { defaults.set(coverEachTake, forKey: Self.coverEachTakeKey) }
    }
    /// The take Compose shows pressing on screen. Its cover waits for the pressing to come to rest.
    var pressingOnScreen: UUID? {
        didSet { if oldValue != pressingOnScreen, let oldValue { deliver(oldValue) } }
    }
    private(set) var pressTake: UUID?
    @ObservationIgnored private var readyCovers: [UUID: CGImage] = [:]
    @ObservationIgnored private var finishedTakes: Set<UUID> = []
    @ObservationIgnored private var pressWatch: Task<Void, Never>?

    @ObservationIgnored private let studio: MobileStudio
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private var preparing = false
    /// A session prewarmed when the lyrics came into view, which keeps Apple's model loaded for the first write.
    @ObservationIgnored private var warmSession: AnyObject?

    init(studio: MobileStudio, defaults: UserDefaults = .standard, writer: LyricWriter = LyricWriter(),
         artist: CoverArtist = CoverArtist(), pressArtist: CoverArtist = CoverArtist()) {
        self.studio = studio
        self.defaults = defaults
        self.writer = writer
        self.artist = artist
        self.pressArtist = pressArtist
        coverEachTake = defaults.bool(forKey: Self.coverEachTakeKey)
        #if DEBUG
        if Debug.flag("--ui-cover-each-take") { coverEachTake = true }
        #endif
        // Generate renders the lyrics the musician sees: a dried sheet goes into the draft first.
        studio.prepareToGenerate = { [weak self] in self?.finishLyricsForGenerate() }
        studio.lyricsAreWriting = { [weak self] in self?.writer.state == .writing }
        // A preset or a reused brief replaces the draft: a sheet meant for the old one must not land in it.
        studio.draftWillBeReplaced = { [weak self] in self?.dropLyrics() }
    }

    /// Finds out what this device can do. Called at launch and whenever the app comes back to the front, since
    /// Apple Intelligence can be turned on, or finish downloading, meanwhile.
    func prepare() async {
        lyricAvailability = writer.availability
        guard !preparing else { return }
        preparing = true
        defer { preparing = false }
        await artist.prepare()
        await pressArtist.prepare()
        #if DEBUG
        NSLog("Cantis intelligence: lyrics=%@ covers=%@ stand-ins=%@ reduceMotion=%@",
              Self.describe(lyricAvailability), Self.describe(artist.capability), IntelligenceDemo.isEnabled ? "on" : "off",
              UIAccessibility.isReduceMotionEnabled ? "on" : "off")
        #endif
    }

    // MARK: Lyrics

    func lyricBrief(for draft: MobileComposition, pendingTag: String = "") -> LyricBrief {
        var tags = draft.tags
        tags += MobileComposition.tagEntries(in: pendingTag).filter { !tags.contains($0) }
        return LyricBrief(description: draft.wordsBrief, tags: tags, seconds: Double(draft.duration.rawValue),
                          existingLyrics: draft.lyrics)
    }

    /// Loads Apple's on-device model ahead of the first request, as Foundation Models recommends once a request is
    /// likely. Called when Compose's lyrics come into view; a no-op where lyrics can't be written or under the
    /// stand-ins.
    func prewarmLyrics() {
        guard warmSession == nil, lyricAvailability == .available else { return }
        #if DEBUG
        if IntelligenceDemo.isEnabled { return }
        #endif
        #if canImport(FoundationModels)
        let session = LanguageModelSession(instructions: LyricPrompt.instructions)
        session.prewarm()
        warmSession = session
        #endif
    }

    func writeLyrics(for brief: LyricBrief, undoManager: UndoManager?) {
        begin(brief, undoManager: undoManager)
        action = "Write Lyrics"
        writer.write(brief)
        announceLyrics()
    }

    func refineLyrics(_ refinement: LyricRefinement, for brief: LyricBrief, undoManager: UndoManager?) {
        begin(brief, undoManager: undoManager)
        action = "Refine Lyrics"
        writer.refine(brief, refinement)
        announceLyrics()
    }

    /// Tells VoiceOver how the writing ended: finished, stopped or failed.
    private func announceLyrics() {
        lyricWatch?.cancel()
        lyricWatch = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                switch self.writer.state {
                case .writing, .idle:
                    try? await Task.sleep(for: .milliseconds(150))
                    continue
                case .finished:
                    let count = self.writer.sheet.lineCount
                    Self.announce("Lyrics written, \(count) \(count == 1 ? "line" : "lines").")
                case .cancelled:
                    Self.announce("Stopped writing lyrics.")
                case .failed(let issue):
                    Self.announce("Couldn’t write lyrics. \(issue.message)")
                }
                return
            }
        }
    }

    /// A VoiceOver announcement, for changes that happen away from the focused element.
    static func announce(_ text: String) {
        AccessibilityNotification.Announcement(text).post()
    }

    @ObservationIgnored private var lyricWatch: Task<Void, Never>?
    /// Lyric changes register their undo steps on this, apart from cover changes, so a replaced draft can drop
    /// just its lyric steps.
    @ObservationIgnored private let lyricUndoTarget = NSObject()
    /// The scene's undo history the latest write belongs to, for hand-offs that don't come from the lyric desk.
    @ObservationIgnored private weak var lyricUndoManager: UndoManager?

    func stopLyrics() {
        writer.cancel()
    }

    /// The undo action name for the result being written.
    @ObservationIgnored private var action = "Write Lyrics"

    /// Writes the finished sheet into the draft as one undoable change. Called when the ink has dried and dissolves
    /// into the field.
    func handOffLyrics(undoManager: UndoManager?) {
        guard inkPhase == .finished else { return }
        let lyrics = writer.rendered
        let before = lyricsBefore ?? studio.draft.lyrics
        handedOff = true
        replaceLyrics(with: lyrics, previous: before, name: action, undoManager: undoManager)
        lyricsHandedOff = lyrics
    }

    private func replaceLyrics(with lyrics: String, previous: String, name: String, undoManager: UndoManager?) {
        studio.draft.lyrics = lyrics
        undoManager?.registerUndo(withTarget: lyricUndoTarget) { [weak self] _ in
            guard let intelligence = self else { return }
            // After an undo or redo the field is the musician's again, so the in-place Undo stands aside. Redo puts
            // back the lyrics as they were when undone, edits made by hand after the write included.
            let current = intelligence.studio.draft.lyrics
            intelligence.lyricsHandedOff = nil
            intelligence.replaceLyrics(with: previous, previous: current, name: name, undoManager: undoManager)
        }
        undoManager?.setActionName(name)
    }

    /// The in-place Undo: puts back the lyrics from before the latest write, whatever else is on top of the scene's
    /// undo history (a cover changed in Library, say). Redo through the history writes the result back.
    func undoLyrics(undoManager: UndoManager?) {
        guard canUndoLyrics, let before = lyricsBefore else { return }
        replaceLyrics(with: before, previous: studio.draft.lyrics, name: action, undoManager: undoManager)
        lyricsHandedOff = nil
    }

    /// Generate was pressed: a finished sheet, dried or still drying, goes into the draft now so the take renders it.
    func finishLyricsForGenerate() {
        if inkPhase == .finished { handOffLyrics(undoManager: lyricUndoManager) }
    }

    /// The draft is being replaced: stop writing, drop the sheet, and forget this draft's lyric undo steps, which
    /// would otherwise write into the new one.
    func dropLyrics() {
        lyricWatch?.cancel()
        writer.reset()
        handedOff = true
        lyricsBefore = nil
        lyricsHandedOff = nil
        lyricUndoManager?.removeAllActions(withTarget: lyricUndoTarget)
    }

    /// Whether the in-place Undo should show: the field still holds the result just written. Typing ends the offer;
    /// the scene's undo history keeps the change either way.
    var canUndoLyrics: Bool {
        handedOff && writer.state != .writing && lyricsHandedOff != nil && studio.draft.lyrics == lyricsHandedOff
    }

    private func begin(_ brief: LyricBrief, undoManager: UndoManager?) {
        // A result still dissolving goes into the field first, so its undo is in the history before the next.
        if inkPhase == .finished { handOffLyrics(undoManager: undoManager) }
        lyricUndoManager = undoManager
        lyricsBefore = studio.draft.lyrics
        handedOff = false
    }

    // MARK: Cover desk

    func coverBrief(for take: RenderMeasurement) -> CoverBrief {
        CoverBrief(description: take.prompt, tags: take.libraryTags, lyrics: take.lyrics, title: take.libraryTitle)
    }

    /// Opens a take's desk: Image Playground draws into it, or candidates are drawn or pressed into its crate.
    func openDesk(for take: RenderMeasurement) {
        printedTakes.remove(take.id)
        if deskTake != take.id {
            artist.reset()
        }
        deskTake = take.id
        coverSelection = nil
        if deskRequest == take.id { deskRequest = nil }
        artist.make(coverBrief(for: take))
        announceCandidates()
    }

    /// Tells VoiceOver when the crate's candidates arrive, or that none could be made.
    private func announceCandidates() {
        deskWatch?.cancel()
        deskWatch = Task { [weak self] in
            var announcedFirst = false
            while !Task.isCancelled {
                guard let self, self.deskTake != nil else { return }
                if !announcedFirst, !self.artist.candidates.isEmpty {
                    announcedFirst = true
                    Self.announce("Covers arriving in the crate.")
                }
                switch self.artist.state {
                case .finished:
                    let count = self.artist.candidates.count
                    Self.announce("\(count) \(count == 1 ? "cover" : "covers") ready to choose.")
                    return
                case .failed(let issue):
                    Self.announce("Couldn’t make covers. \(issue.message)")
                    return
                case .cancelled:
                    return
                default:
                    try? await Task.sleep(for: .milliseconds(200))
                }
            }
        }
    }

    /// Opens a take's desk with an image of the musician's own: first as chosen, then treated in the press's inks, to
    /// pick from. Needs no Apple Intelligence: the press is Cantis's own.
    func presentDesk(for take: RenderMeasurement, chosen image: CGImage) {
        if deskTake != take.id {
            artist.reset()
        }
        deskTake = take.id
        if deskRequest == take.id { deskRequest = nil }
        artist.present(chosen: image)
        // The image as chosen is chosen until the musician picks a treatment.
        coverSelection = artist.candidates.first?.id
    }

    /// Closes the desk. Its candidates are let go once the desk's close has played, so they don't stay in memory.
    func closeDesk() {
        artist.cancel()
        deskWatch?.cancel()
        deskTake = nil
        coverSelection = nil
        Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(600))
            guard let self, self.deskTake == nil else { return }
            self.artist.reset()
        }
    }

    /// A take page came on screen.
    func takePageAppeared(_ id: UUID) {
        deskPages[id, default: 0] += 1
    }

    /// A take page left the screen. If no page for the take comes back (a fold or a resize rebuilds the page at
    /// once; popping it or choosing another take doesn't), its desk closes and any request to open one is dropped,
    /// so nothing keeps drawing out of sight.
    func takePageDisappeared(_ id: UUID) {
        deskPages[id] = max(0, (deskPages[id] ?? 1) - 1)
        Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(700))
            guard let self, (self.deskPages[id] ?? 0) == 0 else { return }
            if self.deskTake == id { self.closeDesk() }
            if self.deskRequest == id { self.deskRequest = nil }
        }
    }

    /// A take is being deleted: its desk closes and a cover being pressed for it is dropped.
    func takeWillBeDeleted(_ id: UUID) {
        if deskTake == id { closeDesk() }
        if deskRequest == id { deskRequest = nil }
        dropPressedCover(id)
    }

    /// Opens the take's page with its desk, from outside the page.
    func requestDesk(for id: UUID) {
        deskRequest = id
    }

    /// Puts `image` on the take as its cover, or returns it to its print for nil, as one undoable change named
    /// `actionName`. The image is encoded off the main thread. The cover it replaces is kept by the undo as its file's
    /// bytes, so even a removed cover comes back exactly, without decoding or encoding it again.
    func setCover(_ image: CGImage?, for id: UUID, actionName: String, undoManager: UndoManager?) async throws {
        let data: Data?
        if let image {
            let quality = StoragePreferences.current.covers
            let box = ImageBox(image: image)
            data = await Task.detached(priority: .userInitiated) { TakeCoverFile.encoded(box.image, quality: quality) }.value
            guard data != nil else { throw CocoaError(.fileWriteUnknown) }
        } else {
            data = nil
        }
        try setCover(data: data, for: id, actionName: actionName, undoManager: undoManager)
    }

    /// `setCover(_:for:actionName:undoManager:)` with the cover's encoded bytes, as undo and redo put them back.
    func setCover(data: Data?, for id: UUID, actionName: String, undoManager: UndoManager?) throws {
        // The musician's choice wins over a cover still being drawn for the new take.
        dropPressedCover(id)
        let previous = studio.history.first { $0.id == id }?.coverURL.flatMap { try? Data(contentsOf: $0) }
        if let data {
            try studio.setCover(data: data, forTake: id)
            warm(id)
        } else {
            try studio.removeCover(fromTake: id)
        }
        undoManager?.registerUndo(withTarget: self) { intelligence in
            try? intelligence.setCover(data: previous, for: id, actionName: actionName, undoManager: undoManager)
        }
        undoManager?.setActionName(actionName)
        let title = studio.history.first { $0.id == id }?.libraryTitle ?? "the take"
        Self.announce(data == nil ? "Cover removed from \(title)." : "Cover set on \(title).")
    }

    /// Puts a new take's cover on it, outside the undo history, encoded off the main thread. A take that has a cover
    /// by now (the musician set one while this one was drawn) keeps it.
    func use(_ image: CGImage, for id: UUID) async throws {
        guard studio.history.first(where: { $0.id == id })?.coverURL == nil else { return }
        let quality = StoragePreferences.current.covers
        let box = ImageBox(image: image)
        guard let data = await Task.detached(priority: .userInitiated, operation: { TakeCoverFile.encoded(box.image, quality: quality) }).value
        else { throw CocoaError(.fileWriteUnknown) }
        guard studio.history.first(where: { $0.id == id })?.coverURL == nil else { return }
        try studio.setCover(data: data, forTake: id)
        warm(id)
        if artist.capability == .playground { printedTakes.insert(id) }
        let title = studio.history.first { $0.id == id }?.libraryTitle ?? "the new take"
        Self.announce("Cover added to \(title).")
    }

    private struct ImageBox: @unchecked Sendable { let image: CGImage }

    /// Forgets a cover being drawn, or waiting, for a new take.
    private func dropPressedCover(_ id: UUID) {
        readyCovers[id] = nil
        finishedTakes.remove(id)
        if pressTake == id {
            pressWatch?.cancel()
            pressArtist.cancel()
            pressTake = nil
        }
    }

    /// Decodes a new cover at the sizes the jackets, the pill and a flying sleeve draw it, so none of them shows
    /// the print for a frame before the cover.
    private func warm(_ id: UUID) {
        guard let url = studio.history.first(where: { $0.id == id })?.coverURL else { return }
        Task {
            for side in [96, 384, 768] { _ = await TakeCoverImages.shared.image(url, side: side) }
        }
    }

    // MARK: Covers for new takes

    func renderStarted(_ take: RenderMeasurement) {
        pressWatch?.cancel()
        pressArtist.reset()
        pressTake = nil
        guard coverEachTake, pressArtist.capability.canMake || pressArtist.capability == .unknown,
              artist.capability.canMake else { return }
        let id = take.id
        pressTake = id
        pressArtist.make(coverBrief(for: take), route: artist.capability.unattendedRoute)
        #if DEBUG
        let started = ContinuousClock.now
        #endif
        pressWatch = Task { [weak self] in
            while !Task.isCancelled {
                guard let self, self.pressTake == id else { return }
                if let first = self.pressArtist.candidates.first {
                    // One cover is all a new take needs.
                    self.pressArtist.cancel()
                    self.readyCovers[id] = first.image
                    #if DEBUG
                    Debug.report("new take cover", "pressed in \(ContinuousClock.now - started)")
                    #endif
                    self.deliver(id)
                    return
                }
                if !self.pressArtist.isWorking && self.pressArtist.state != .idle { return }
                try? await Task.sleep(for: .milliseconds(150))
            }
        }
    }

    func renderEnded(_ take: RenderMeasurement) {
        #if DEBUG
        Debug.report("render ended", "press=\(pressTake == take.id) ready=\(readyCovers[take.id] != nil) onScreen=\(pressingOnScreen == take.id) status=\(take.status)")
        #endif
        guard pressTake == take.id || readyCovers[take.id] != nil else { return }
        guard take.status == .complete else {
            pressWatch?.cancel()
            pressArtist.cancel()
            readyCovers[take.id] = nil
            pressTake = nil
            return
        }
        finishedTakes.insert(take.id)
        collect(take.id)
        deliver(take.id)
    }

    /// Takes the first candidate the press artist has drawn for the take, if it hasn't been taken yet.
    private func collect(_ id: UUID) {
        guard readyCovers[id] == nil, pressTake == id, let first = pressArtist.candidates.first else { return }
        pressWatch?.cancel()
        pressArtist.cancel()
        readyCovers[id] = first.image
    }

    /// Whether a cover for the take is ready and waiting.
    func hasPressedCover(_ id: UUID) -> Bool {
        collect(id)
        return finishedTakes.contains(id) && readyCovers[id] != nil
    }

    /// Puts the take's waiting cover on it, now that its pressing has come to rest. Returns whether it went on: a
    /// take the musician has already given a cover keeps theirs.
    @discardableResult
    func applyPressedCover(_ id: UUID) async -> Bool {
        collect(id)
        guard finishedTakes.contains(id), let image = readyCovers.removeValue(forKey: id) else { return false }
        finishedTakes.remove(id)
        if pressTake == id { pressTake = nil }
        guard studio.history.first(where: { $0.id == id })?.coverURL == nil else { return false }
        do {
            try await use(image, for: id)
            return studio.history.first { $0.id == id }?.coverURL != nil
        } catch {
            return false
        }
    }

    /// A finished take's cover goes on at once unless Compose is showing the take's pressing, which applies it as
    /// the record comes to rest.
    private func deliver(_ id: UUID) {
        guard pressingOnScreen != id, hasPressedCover(id) else { return }
        Task { await applyPressedCover(id) }
    }

    // MARK: Descriptions

    static func describe(_ availability: IntelligenceAvailability?) -> String {
        switch availability {
        case nil: "checking"
        case .available?: "available"
        case .unavailable(let issue)?: "unavailable (\(issue.kind.rawValue))"
        }
    }

    static func describe(_ capability: CoverArtist.Capability) -> String {
        switch capability {
        case .unknown: "checking"
        case .automatic: "automatic"
        case .playground: "image playground"
        case .pressed: "studio prints"
        case .unavailable(let issue): "unavailable (\(issue.kind.rawValue))"
        }
    }
}

#if DEBUG
extension MobileIntelligence {
    /// Debug launch arguments that drive the Apple Intelligence flows without touching the screen, for captures and
    /// UI tests. Combine with `--ui-demo-intelligence` for the stand-ins, or leave it off to try the real path.
    ///
    /// - `--ui-auto-lyrics "<brief>"`: Compose fills the brief, opens Style & lyrics and writes lyrics.
    ///   `--ui-auto-tags "a, b"` sets the style tags first (`instrumental` shows the instrumental note).
    ///   `--ui-auto-lyrics-stop <seconds>` presses Stop that long into the writing; `--ui-auto-lyrics-refine
    ///   <tighterRhymes|simpler|moreVivid|fitToLength>` refines the result once it is in the field, and
    ///   `--ui-auto-lyrics-undo` then presses Undo.
    /// - `--ui-auto-cover`: opens the newest finished take's page and starts its cover desk, once a finished take
    ///   exists (it waits for `--ui-auto-generate`). `--ui-auto-cover-use <n>` chooses the nth candidate and uses
    ///   it; `--ui-auto-cover-remove` then removes the cover again. Before that, `--ui-auto-cover-steer
    ///   "mood=nocturnal,palette=neonDusk,motif=sea,texture=riso"` steers with chips, `--ui-auto-cover-nudge "<words>"`
    ///   asks for "more like…", and `--ui-auto-cover-remix` remixes the chosen candidate.
    ///   With `--ui-auto-cover`, `--ui-auto-cover-treat <image path>` opens the desk with that image as if chosen
    ///   from Photos instead.
    /// - `--ui-cover-facet <mood|inks|motif|finish>`: the facet the cover desk's guidance opens on.
    /// - `--ui-cover-each-take`: turns on "Make a cover for each new take" for this launch.
    /// - `--ui-open-models`: opens Models, where Apple Intelligence's status shows. `--ui-open-storage` then scrolls
    ///   to the Storage panel.
    enum Debug {
        static func flag(_ name: String) -> Bool { ProcessInfo.processInfo.arguments.contains(name) }

        static func option(_ name: String) -> String? {
            let arguments = ProcessInfo.processInfo.arguments
            guard let index = arguments.firstIndex(of: name), arguments.indices.contains(index + 1) else { return nil }
            return arguments[index + 1]
        }

        static var autoLyrics: String? { option("--ui-auto-lyrics") }
        static var autoTags: String? { option("--ui-auto-tags") }
        static var autoLyricsStop: Double? { option("--ui-auto-lyrics-stop").flatMap(Double.init) }
        static var autoLyricsRefine: LyricRefinement? { option("--ui-auto-lyrics-refine").flatMap(LyricRefinement.init(rawValue:)) }
        static var autoLyricsUndo: Bool { flag("--ui-auto-lyrics-undo") }
        static var autoCover: Bool { flag("--ui-auto-cover") }
        static var autoCoverUse: Int? { option("--ui-auto-cover-use").flatMap(Int.init) }
        static var autoCoverRemove: Bool { flag("--ui-auto-cover-remove") }
        static var autoCoverNudge: String? { option("--ui-auto-cover-nudge") }
        static var autoCoverRemix: Bool { flag("--ui-auto-cover-remix") }
        static var autoCoverTreat: String? { option("--ui-auto-cover-treat") }

        /// `--ui-auto-cover-steer` read onto guidance, or nil when absent.
        static func autoCoverSteer(_ guidance: CoverSteering) -> CoverSteering? {
            guard let text = option("--ui-auto-cover-steer") else { return nil }
            var guidance = guidance
            for pair in text.split(separator: ",") {
                let parts = pair.split(separator: "=").map { $0.trimmingCharacters(in: .whitespaces) }
                guard parts.count == 2 else { continue }
                switch parts[0] {
                case "mood": guidance.mood = CoverSpec.Mood(rawValue: parts[1])
                case "palette": guidance.palette = CoverPalette(rawValue: parts[1])
                case "motif": guidance.motif = CoverSpec.Motif(rawValue: parts[1])
                case "composition": guidance.composition = CoverSpec.Composition(rawValue: parts[1])
                case "texture": guidance.texture = CoverSpec.Texture(rawValue: parts[1])
                default: break
                }
            }
            return guidance
        }
        static var openModels: Bool { flag("--ui-open-models") }

        /// Each automation runs once per launch, however often its page appears.
        @MainActor static var ran: Set<String> = []

        @MainActor static func once(_ name: String) -> Bool {
            ran.insert(name).inserted
        }

        static func report(_ name: String, _ detail: String) {
            NSLog("INTELLIGENCE CHECK %@: %@", name, detail)
        }
    }
}
#endif
