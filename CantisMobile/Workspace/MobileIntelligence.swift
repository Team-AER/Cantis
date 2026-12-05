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
/// - New takes: with `coverEachTake` on and covers automatic, `renderStarted(_:)` asks `pressArtist` for one cover
///   while the take renders. A cover ready when the take finishes waits for Compose's pressing to come to rest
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

    /// Whether Apple Intelligence can make covers on this device: art-directed by Foundation Models and pressed by
    /// Cantis, wherever Foundation Models works. Covers are always made inside Cantis, guided by the musician; Apple's
    /// Image Playground sheet is never offered in its place.
    var offersCovers: Bool { artist.capability.canMake }

    /// Whether a new take can have a cover made for it while it renders.
    var coversAreAutomatic: Bool { offersCovers }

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
    }

    func refineLyrics(_ refinement: LyricRefinement, for brief: LyricBrief, undoManager: UndoManager?) {
        begin(brief, undoManager: undoManager)
        action = "Refine Lyrics"
        writer.refine(brief, refinement)
    }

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
        undoManager?.registerUndo(withTarget: self) { intelligence in
            // After an undo or redo the field is the musician's again, so the in-place Undo stands aside.
            intelligence.lyricsHandedOff = nil
            intelligence.replaceLyrics(with: previous, previous: lyrics, name: name, undoManager: undoManager)
        }
        undoManager?.setActionName(name)
    }

    /// Whether the in-place Undo should show: the field still holds the result just written. Typing ends the offer;
    /// the scene's undo history keeps the change either way.
    var canUndoLyrics: Bool {
        handedOff && writer.state != .writing && lyricsHandedOff != nil && studio.draft.lyrics == lyricsHandedOff
    }

    private func begin(_ brief: LyricBrief, undoManager: UndoManager?) {
        // A result still dissolving goes into the field first, so its undo is in the history before the next.
        if inkPhase == .finished { handOffLyrics(undoManager: undoManager) }
        lyricsBefore = studio.draft.lyrics
        handedOff = false
    }

    // MARK: Cover desk

    func coverBrief(for take: RenderMeasurement) -> CoverBrief {
        CoverBrief(description: take.prompt, tags: take.libraryTags, lyrics: take.lyrics, title: take.libraryTitle)
    }

    /// Opens a take's desk and starts drawing candidates into its crate.
    func openDesk(for take: RenderMeasurement) {
        if deskTake != take.id {
            artist.reset()
        }
        deskTake = take.id
        if deskRequest == take.id { deskRequest = nil }
        artist.make(coverBrief(for: take))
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
    }

    func closeDesk() {
        artist.cancel()
        deskTake = nil
    }

    /// Opens the take's page with its desk, from outside the page.
    func requestDesk(for id: UUID) {
        deskRequest = id
    }

    /// Puts `image` on the take as its cover, or returns it to its print for nil, as one undoable change named
    /// `actionName`. The cover it replaces is kept in memory by the undo, so even a removed cover comes back.
    func setCover(_ image: CGImage?, for id: UUID, actionName: String, undoManager: UndoManager?) throws {
        let previous = studio.history.first { $0.id == id }?.coverURL
            .flatMap { TakeCoverFile.load($0, maxPixelSize: TakeCoverFile.maximumSide) }
        if let image {
            try studio.setCover(image, forTake: id)
            warm(id)
        } else {
            try studio.removeCover(fromTake: id)
        }
        undoManager?.registerUndo(withTarget: self) { intelligence in
            try? intelligence.setCover(previous, for: id, actionName: actionName, undoManager: undoManager)
        }
        undoManager?.setActionName(actionName)
    }

    /// Puts `image` on the take as its cover, outside the undo history, as a new take's cover goes on.
    func use(_ image: CGImage, for id: UUID) throws {
        try studio.setCover(image, forTake: id)
        warm(id)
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
        pressArtist.make(coverBrief(for: take))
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

    /// Puts the take's waiting cover on it, now that its pressing has come to rest. Returns whether there was one.
    @discardableResult
    func applyPressedCover(_ id: UUID) -> Bool {
        collect(id)
        guard finishedTakes.contains(id), let image = readyCovers.removeValue(forKey: id) else { return false }
        finishedTakes.remove(id)
        if pressTake == id { pressTake = nil }
        do {
            try use(image, for: id)
            return true
        } catch {
            return false
        }
    }

    /// A finished take's cover goes on at once unless Compose is showing the take's pressing, which applies it as
    /// the record comes to rest.
    private func deliver(_ id: UUID) {
        guard pressingOnScreen != id, hasPressedCover(id) else { return }
        applyPressedCover(id)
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
        case .pressed: "pressed"
        case .pressedAndPainted: "pressed and painted"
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
    /// - `--ui-open-models`: opens Models, where Apple Intelligence's status shows.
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
        static func autoCoverSteer(_ guidance: CoverGuidance) -> CoverGuidance? {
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
