import CoreGraphics
import Foundation
import ImageIO
import Observation
import SwiftData

/// Apple Intelligence in the Mac studio: lyric writing on Compose, cover making for takes and a cover for each new
/// take. One instance lives for the app, so a lyric sheet keeps writing and a cover keeps developing when the musician
/// moves between pages.
///
/// - `lyricDesk` writes and refines a draft's lyrics with `LyricWriter`, lands them in the draft's lyrics in the
///   bracketed form the music model reads, and keeps one step of undo.
/// - `makeCover(for:in:undoManager:)` opens a cover session on a take's jacket in the player: Apple Intelligence
///   art-directs, Cantis's press fills the crate, the musician steers and picks, and the chosen sleeve is saved beside
///   the take's audio, where every jacket that shows the take develops it. `present(_:on:in:undoManager:)` does the
///   same for an image the musician chose, offered plain and in the press's treatment.
/// - With "Make a cover for each new take" on, `followRender(of:settings:in:)` makes a cover alongside each render
///   and puts it on the take once the pressing has finished. Where Apple Intelligence draws unattended
///   (`.automatic`) that cover is drawn by Image Playground. Where Image Playground needs the musician's hands
///   (`.playground`) the new take gets a studio print, and the player offers "Make an Apple Intelligence cover"
///   for it (`suggestsDrawnCover(for:)`).
///
/// `lyricAvailability` and `coverCapability` say what this Mac can do; `refresh()` checks again, as when the musician
/// comes back from System Settings.
@MainActor @Observable
final class StudioIntelligence {
    let lyricDesk: LyricDesk
    /// The artist behind cover sessions. It also reports what this Mac can do.
    let artist: CoverArtist
    private(set) var lyricAvailability = IntelligenceAvailability.available
    private(set) var session: TakeCoverSession?
    /// The take a cover is being made for alongside its render, if any.
    private(set) var autoCover: AutoCoverRun?

    @ObservationIgnored private let autoArtist: CoverArtist
    @ObservationIgnored private var sessionTask: Task<Void, Never>?
    @ObservationIgnored private var autoTask: Task<Void, Never>?
    /// Waits for the new take's cover image.
    @ObservationIgnored private var autoPollTask: Task<Void, Never>?
    @ObservationIgnored private var lastRenderState: GenerationState = .idle

    init(lyricEngine: LyricEngine = .automatic, coverEngine: CoverEngine = .automatic) {
        lyricDesk = LyricDesk(writer: LyricWriter(engine: lyricEngine))
        artist = CoverArtist(engine: coverEngine)
        autoArtist = CoverArtist(engine: coverEngine)
    }

    var coverCapability: CoverArtist.Capability { artist.capability }

    /// What the player and Library offer for a take's cover.
    func coverActions(hasCover: Bool) -> [TakeCoverAction] {
        TakeCoverAction.offered(for: coverCapability, hasCover: hasCover)
    }

    /// Finds out what this Mac can do. Call once at launch and again when the app becomes active.
    func refresh() async {
        lyricAvailability = lyricDesk.writer.availability
        guard session == nil, autoCover == nil else { return }
        await artist.prepare()
    }

    // MARK: Cover sessions

    /// Starts making a cover for `track` on its jacket in the player.
    func makeCover(for track: GeneratedTrack, in context: ModelContext, undoManager: UndoManager? = nil) {
        cancelCover()
        guard !track.isDeleted, track.modelContext != nil else { return }
        if autoCover?.take == track.id { stopAutoCover() }
        let session = TakeCoverSession(track: track, context: context, replacing: track.coverURL != nil)
        session.undoManager = undoManager
        self.session = session
        printedTakes.remove(track.id)
        artist.reset()
        artist.make(Self.brief(for: track))
    }

    /// What the cover artist is given for a take: its brief, tags, lyrics, title and personal sound.
    static func brief(for track: GeneratedTrack) -> CoverBrief {
        let sound = [track.soundName, track.soundVersionName].compactMap { $0?.isEmpty == false ? $0 : nil }.joined(separator: " · ")
        return CoverBrief(description: track.prompt, tags: track.tags, lyrics: track.lyrics, title: track.title, sound: sound)
    }

    /// New takes that got a studio print while they rendered because Image Playground can't draw unattended here.
    private(set) var printedTakes: Set<UUID> = []

    /// Whether the player should offer to draw an Apple Intelligence cover for this take: it got a studio print as a
    /// new take, and Image Playground is here to draw one with the musician.
    func suggestsDrawnCover(for take: GeneratedTrack) -> Bool {
        coverCapability == .playground && printedTakes.contains(take.id) && session?.take != take.id
    }

    /// The musician set the suggestion aside.
    func dismissDrawnCoverSuggestion(for take: GeneratedTrack) {
        printedTakes.remove(take.id)
    }

    /// Puts the chosen candidate on the take.
    func use(_ candidate: CoverArtist.Candidate) {
        // Only once: a second Use while the first cover develops would save it twice.
        guard let session, session.phase == .choosing else { return }
        artist.cancel()
        apply(candidate.image, to: session)
    }

    /// Ends the session without changing the take.
    func cancelCover() {
        sessionTask?.cancel()
        sessionTask = nil
        if session != nil { artist.cancel() }
        session = nil
    }

    /// Back to the take's printed sleeve. Edit ▸ Undo puts the cover back.
    func removeCover(from track: GeneratedTrack, in context: ModelContext, undoManager: UndoManager? = nil) {
        if session?.take == track.id { cancelCover() }
        let previous = track.coverURL.flatMap { try? Data(contentsOf: $0) }
        do {
            try HistoryService(context: context).removeCover(from: track)
            registerCoverUndo(for: track, restoring: previous, named: "Remove Cover", in: context, undoManager: undoManager)
        } catch {
            AppLogger.shared.error("Couldn’t remove the cover: \(error.localizedDescription)", category: .app)
        }
    }

    /// Offers an image the musician chose (from Finder or Photos) for the take, plain and in the press's treatment, on
    /// the jacket's stage like a made cover.
    func present(_ image: CGImage, on track: GeneratedTrack, in context: ModelContext, undoManager: UndoManager? = nil) {
        cancelCover()
        guard !track.isDeleted, track.modelContext != nil else { return }
        if autoCover?.take == track.id { stopAutoCover() }
        let session = TakeCoverSession(track: track, context: context, replacing: track.coverURL != nil)
        session.undoManager = undoManager
        self.session = session
        artist.reset()
        artist.present(chosen: image)
        session.selection = artist.candidates.first?.id
    }

    /// The image picker the studio should show, if any: Finder's open panel or the Photos picker.
    var imageRequest: TakeImageRequest?

    /// Asks for an image of the musician's own for `track`.
    func chooseImage(for track: GeneratedTrack, from source: TakeImageRequest.Source) {
        imageRequest = TakeImageRequest(track: track, source: source)
    }

    /// When a cover went onto a take by itself (a new take's cover), so the take can wait for its develop.
    @ObservationIgnored private(set) var autoCoverApplied: (take: UUID, at: ContinuousClock.Instant)?

    /// How long the take should still wait before opening in the player, so its cover finishes developing on the
    /// pressing first. Zero when no cover is developing.
    func developRemaining(for take: GeneratedTrack) -> Duration {
        guard let applied = autoCoverApplied, applied.take == take.id else { return .zero }
        let left = AutoCoverRun.develop - (ContinuousClock.now - applied.at)
        return left > .zero ? left : .zero
    }

    private func apply(_ image: CGImage, to session: TakeCoverSession) {
        guard !session.track.isDeleted, session.track.modelContext != nil else {
            self.session = nil
            return
        }
        let previous = session.track.coverURL.flatMap { try? Data(contentsOf: $0) }
        do {
            try HistoryService(context: session.context).setCover(image, for: session.track)
            registerCoverUndo(for: session.track, restoring: previous, named: previous == nil ? "Add Cover" : "Replace Cover",
                              in: session.context, undoManager: session.undoManager)
        } catch {
            session.problem = "Cantis couldn’t save the cover. \(error.localizedDescription)"
            return
        }
        session.phase = .developing
        sessionTask?.cancel()
        sessionTask = Task { [weak self] in
            // The jackets develop the cover; the stage stays for the develop and a settled beat, then closes.
            try? await Task.sleep(for: TakeCoverSession.developHold)
            guard let self, self.session === session, !Task.isCancelled else { return }
            self.session = nil
        }
    }

    /// Registers the inverse of a cover change with the window's undo manager, so ⌘Z and Edit ▸ Undo put the take's
    /// previous cover (or its printed sleeve) back, and redo makes the change again. Each step develops on the jackets.
    /// Covers are kept as their file's bytes, so stepping back and forth never re-encodes them. A step that can't be
    /// carried out (the take was deleted, the file couldn't be written) registers no redo.
    private func registerCoverUndo(for track: GeneratedTrack, restoring previous: Data?, named name: String,
                                   in context: ModelContext, undoManager: UndoManager?) {
        guard let undoManager else { return }
        undoManager.registerUndo(withTarget: self) { studio in
            guard !track.isDeleted, track.modelContext != nil else { return }
            let current = track.coverURL.flatMap { try? Data(contentsOf: $0) }
            let history = HistoryService(context: context)
            do {
                if let previous { try history.setCover(previous, for: track) } else { try history.removeCover(from: track) }
            } catch {
                AppLogger.shared.error("Couldn’t undo the cover change: \(error.localizedDescription)", category: .app)
                return
            }
            studio.registerCoverUndo(for: track, restoring: current, named: name, in: context, undoManager: undoManager)
        }
        undoManager.setActionName(name)
    }

    // MARK: A cover for each new take

    /// Follows the draft's render: starts a cover when a render starts, puts it on the take once the pressing has
    /// finished, and lets it go if the render stops. Call whenever the draft's state or take changes.
    func followRender(of draft: GenerationViewModel, settings: SettingsViewModel, in context: ModelContext) {
        followRender(state: draft.state, take: draft.lastTrack,
                     brief: CoverBrief(description: draft.prompt, tags: draft.tags, lyrics: draft.lyrics, title: draft.prompt),
                     enabled: settings.coverEachTake, in: context)
    }

    /// `followRender(of:settings:in:)` with the draft's parts spelled out.
    func followRender(state: GenerationState, take: GeneratedTrack?, brief: @autoclosure () -> CoverBrief, enabled: Bool,
                      in context: ModelContext) {
        defer { lastRenderState = state }
        switch state {
        case .preparing where !lastRenderState.isBusy:
            guard AutoCoverRun.shouldStart(enabled: enabled, capability: coverCapability) else { return }
            startAutoCover(brief())
        case .completed:
            guard var run = autoCover, run.take == nil, let take else { return }
            run.take = take.id
            autoCover = run
            autoTask = Task { [weak self] in
                // The pressing finishes first: the print completes and the record slides home. Then the jacket
                // cross-develops from the print into the cover, if it is ready.
                try? await Task.sleep(for: AutoCoverRun.pressingSettles)
                guard let self, !Task.isCancelled, self.autoCover?.take == take.id else { return }
                self.autoCover?.pressed = true
                self.applyAutoCoverIfReady(to: take, in: context)
            }
        case .failed, .idle:
            if autoCover?.take == nil { stopAutoCover() }
        default:
            break
        }
    }

    private func startAutoCover(_ brief: CoverBrief) {
        stopAutoCover()
        autoCover = AutoCoverRun()
        autoArtist.reset()
        // Image Playground's view controller can't run unattended: a new take gets a studio print there instead.
        autoArtist.make(brief, route: AutoCoverRun.route(for: coverCapability))
        autoPollTask = Task { [weak self] in
            // One cover is enough: keep the first and stop drawing.
            while let self, !Task.isCancelled, self.autoCover != nil, self.autoArtist.candidates.isEmpty, self.autoArtist.isWorking {
                try? await Task.sleep(for: .milliseconds(100))
            }
            guard let self, !Task.isCancelled, self.autoCover != nil else { return }
            guard let first = self.autoArtist.candidates.first else { return self.stopAutoCover() }
            self.autoArtist.cancel()
            self.autoCover?.image = first.image
            self.autoCover?.imageReady = true
            if let take = self.autoTake { self.applyAutoCoverIfReady(to: take, in: take.modelContext) }
        }
    }

    /// The saved take waiting for its cover.
    @ObservationIgnored private var autoTake: GeneratedTrack?

    private func applyAutoCoverIfReady(to take: GeneratedTrack, in context: ModelContext?) {
        autoTake = take
        guard let run = autoCover, run.shouldApply, let image = run.image, let context else { return }
        defer { stopAutoCover() }
        guard !take.isDeleted, take.modelContext != nil, take.coverURL == nil else { return }
        do {
            try HistoryService(context: context).setCover(image, for: take)
            autoCoverApplied = (take.id, .now)
            if coverCapability == .playground { printedTakes.insert(take.id) }
        } catch {
            AppLogger.shared.error("Couldn’t save the new take’s cover: \(error.localizedDescription)", category: .app)
        }
    }

    private func stopAutoCover() {
        autoTask?.cancel()
        autoTask = nil
        autoPollTask?.cancel()
        autoPollTask = nil
        autoArtist.cancel()
        autoCover = nil
        autoTake = nil
    }
}

/// One cover being made for a take, shown on its jacket in the player.
@MainActor @Observable
final class TakeCoverSession: Identifiable {
    enum Phase: Equatable {
        /// Art direction, pressing and steering: the crate is out and the chosen candidate shows on the jacket.
        case choosing
        /// The chosen cover is going onto the take: the crate drops away and every jacket for the take develops it.
        case developing
    }

    /// How long the stage stays once a cover is chosen: the take's other jackets develop it, then a settled beat.
    static let developHold = Duration.milliseconds(1_900)

    let id = UUID()
    let track: GeneratedTrack
    /// The take's id, read once: safe to compare after the take is deleted.
    let take: UUID
    let context: ModelContext
    /// The take already had a cover.
    let replacing: Bool
    var phase = Phase.choosing
    var selection: CoverArtist.Candidate.ID?
    /// Something the musician should know, such as a cover that couldn't be saved.
    var problem: String?
    /// The window's undo manager, which takes the cover change.
    @ObservationIgnored weak var undoManager: UndoManager?

    init(track: GeneratedTrack, context: ModelContext, replacing: Bool) {
        self.track = track
        take = track.id
        self.context = context
        self.replacing = replacing
    }
}

/// What the player and Library offer for a take's cover. A control that could only fail is never offered: making a
/// cover appears only where Apple Intelligence can make one here, while an image of the musician's own always can.
enum TakeCoverAction: Hashable {
    /// Make a cover with Apple Intelligence: drawn by Image Playground where it can, otherwise pressed by Cantis.
    case make
    /// Make a new cover over the current one.
    case replace
    /// An image from Finder.
    case chooseImage
    /// An image from Photos.
    case choosePhoto
    /// Back to the printed sleeve.
    case remove

    static func offered(for capability: CoverArtist.Capability, hasCover: Bool) -> [TakeCoverAction] {
        let canMake = capability.canMake
        var actions: [TakeCoverAction] = []
        if canMake { actions.append(hasCover ? .replace : .make) }
        actions += [.chooseImage, .choosePhoto]
        if hasCover { actions.append(.remove) }
        return actions
    }

    /// Made with Apple Intelligence, as opposed to the musician's own image or the print.
    var usesIntelligence: Bool { self == .make || self == .replace }

    var title: String {
        switch self {
        case .make: "Make Cover…"
        case .replace: "Make New Cover…"
        case .chooseImage: "Choose Image…"
        case .choosePhoto: "Choose from Photos…"
        case .remove: "Remove Cover"
        }
    }

    var systemImage: String {
        switch self {
        case .make, .replace: "apple.intelligence"
        case .chooseImage: "folder"
        case .choosePhoto: "photo.on.rectangle"
        case .remove: "arrow.uturn.backward"
        }
    }
}

/// A cover being made alongside a render. It goes on the take once the take is saved, the pressing has finished and
/// the image is ready, whichever comes last.
struct AutoCoverRun: Equatable {
    /// The pressing completes, the record slides home and nudges the jacket; then the cover cross-develops.
    static let pressingSettles = Duration.milliseconds(900)
    /// A cover's develop onto a jacket (`StudioMotion.coverDevelop`) and a settled beat after it.
    static let develop = Duration.milliseconds(2_200)

    var take: UUID?
    var pressed = false
    var imageReady = false
    var image: CGImage?

    var shouldApply: Bool { take != nil && pressed && imageReady }

    static func shouldStart(enabled: Bool, capability: CoverArtist.Capability) -> Bool {
        enabled && capability.canMake
    }

    /// How a new take's cover is made with nobody at the controls: drawn where Image Playground can draw
    /// unattended, otherwise pressed.
    static func route(for capability: CoverArtist.Capability) -> CoverArtist.Route {
        capability.unattendedRoute
    }

    static func == (lhs: AutoCoverRun, rhs: AutoCoverRun) -> Bool {
        lhs.take == rhs.take && lhs.pressed == rhs.pressed && lhs.imageReady == rhs.imageReady
    }
}

/// An image of the musician's own for a take's cover, from Finder or Photos.
struct TakeImageRequest: Identifiable {
    enum Source { case files, photos }

    let id = UUID()
    let track: GeneratedTrack
    /// The take's id, read once, so the chosen image goes to this take even if another is asked for meanwhile.
    let take: UUID
    let source: Source

    init(track: GeneratedTrack, source: Source) {
        self.track = track
        take = track.id
        self.source = source
    }
}

extension TakeCoverFile {
    /// Decodes image data, such as a photo from the Photos picker, at most `maxPixelSize` on its longer side.
    static func image(from data: Data, maxPixelSize: Int) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }
}
