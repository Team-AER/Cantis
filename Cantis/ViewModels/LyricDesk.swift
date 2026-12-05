import Foundation
import Observation
#if canImport(FoundationModels)
import FoundationModels
#endif

/// Writes a draft's lyrics with Apple Intelligence on the Mac: fresh lyrics from the brief, tags and length, or a
/// refinement of the lyrics already there.
///
/// While the writer streams, `inkPhase` is `.writing` and the lyric field shows lyric ink over its text. When the sheet
/// is finished its bracketed text goes straight into the draft's lyrics (the field is still covered by the ink, so the
/// change is not seen yet) and `inkPhase` turns `.finished`; the ink then dissolves into the editable text and the
/// field calls `handedOff()`. Stopping keeps the lines written so far. Each landing is registered with the window's
/// undo manager, so ⌘Z and Edit ▸ Undo put back what the draft held before (and redo brings the new lyrics back);
/// `undo` mirrors the latest step for the lyric bar's own Undo until the musician edits the result.
///
/// The desk follows the writer itself, so lyrics land in the draft even when Compose is not on screen.
@MainActor @Observable
final class LyricDesk {
    let writer: LyricWriter
    /// The ink over the target draft's lyric field, or nil when the field shows its own text.
    private(set) var inkPhase: LyricInk.Phase?
    /// One step back to the lyrics before the latest write.
    private(set) var undo: LyricUndo?
    /// The draft the latest request writes into. Compose's draft, or a Mix sheet's.
    @ObservationIgnored private(set) weak var target: GenerationViewModel?
    /// Asks Compose to open its lyric sheet, for example when writing starts from a collapsed sheet.
    private(set) var openRequests = 0
    /// Lyric fields on screen for the target draft. When none shows, finished lyrics land without the hand-off.
    @ObservationIgnored private var fieldsShown = 0
    /// The window's undo manager for the latest request.
    @ObservationIgnored private weak var undoManager: UndoManager?
    @ObservationIgnored private var actionName = "Write Lyrics"
    @ObservationIgnored private static var prewarmed = false

    init(writer: LyricWriter) {
        self.writer = writer
    }

    var isWriting: Bool { writer.isWriting }
    /// The issue the latest request ended with, for the lyric bar to show quietly.
    var issue: IntelligenceIssue? { writer.issue }

    /// Whether the desk's ink and undo belong to `draft`'s lyric field.
    func serves(_ draft: GenerationViewModel) -> Bool { target === draft }

    /// The brief Apple Intelligence writes from.
    static func brief(for draft: GenerationViewModel) -> LyricBrief {
        LyricBrief(description: draft.typingBrief ?? draft.prompt, tags: draft.tags,
                   seconds: draft.trackLength ?? draft.duration, language: nil, existingLyrics: draft.lyrics)
    }

    func write(for draft: GenerationViewModel, undoManager: UndoManager? = nil) {
        begin(for: draft, undoManager: undoManager, action: draft.lyrics.isEmpty ? "Write Lyrics" : "Rewrite Lyrics")
        writer.write(Self.brief(for: draft))
        follow()
    }

    func refine(_ refinement: LyricRefinement, for draft: GenerationViewModel, undoManager: UndoManager? = nil) {
        begin(for: draft, undoManager: undoManager, action: "Refine Lyrics")
        writer.refine(Self.brief(for: draft), refinement)
        follow()
    }

    /// Loads Apple's language model ahead of the first request, once, when a lyric field first appears where lyrics
    /// can be written. Skipped under the Debug stand-ins.
    func prewarm() {
        guard !Self.prewarmed, writer.availability.isAvailable else { return }
        Self.prewarmed = true
        #if DEBUG
        if IntelligenceDemo.isEnabled { return }
        #endif
        #if canImport(FoundationModels)
        if #available(macOS 26.0, *) {
            LanguageModelSession(instructions: LyricPrompt.instructions).prewarm()
        }
        #endif
    }

    /// Stops writing and keeps the lines written so far.
    func stop() {
        writer.cancel()
    }

    /// Puts back the lyrics from before the latest write, through the undo manager when the write is its latest step,
    /// so Edit ▸ Redo can bring the new lyrics back.
    func revert() {
        guard let undo, let target, target.lyrics == undo.result else { return }
        if let undoManager, undoManager.canUndo, undoManager.undoActionName == actionName {
            undoManager.undo()
        } else {
            target.lyrics = undo.before
            self.undo = nil
        }
    }

    /// Whether `draft`'s lyrics are still the latest result, so Undo can offer to put back what was there before.
    func canUndo(in draft: GenerationViewModel) -> Bool {
        guard serves(draft), let undo, inkPhase == nil else { return false }
        return draft.lyrics == undo.result
    }

    /// Clears the latest issue.
    func dismissIssue() {
        if writer.issue != nil { writer.reset() }
    }

    /// The ink has dissolved into the field's text.
    func handedOff() {
        if inkPhase == .finished { inkPhase = nil }
    }

    /// A lyric field for `draft` appeared or disappeared.
    func fieldShown(_ shown: Bool, for draft: GenerationViewModel) {
        guard serves(draft) else { return }
        fieldsShown = max(0, fieldsShown + (shown ? 1 : -1))
        if !shown, fieldsShown == 0, inkPhase == .finished { inkPhase = nil }
    }

    /// Asks Compose to open its lyric sheet.
    func requestOpen() {
        openRequests &+= 1
    }

    private func begin(for draft: GenerationViewModel, undoManager: UndoManager?, action: String) {
        if target !== draft { fieldsShown = 0 }
        target = draft
        self.undoManager = undoManager
        actionName = action
        undo = LyricUndo(before: draft.lyrics, result: nil)
        openRequests &+= 1
    }

    private func follow() {
        apply(writer.state)
        guard writer.state == .writing else { return }
        withObservationTracking {
            _ = writer.state
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in self?.follow() }
        }
    }

    private func apply(_ state: LyricWriter.State) {
        switch state {
        case .writing:
            inkPhase = .writing
        case .finished:
            land(writer.rendered)
            inkPhase = fieldsShown > 0 ? .finished : nil
        case .cancelled:
            // What was written so far stays; nothing written leaves the lyrics as they were.
            let written = writer.rendered
            if written.isEmpty { undo = nil } else { land(written) }
            inkPhase = nil
        case .failed:
            undo = nil
            inkPhase = nil
        case .idle:
            inkPhase = nil
        }
    }

    private func land(_ lyrics: String) {
        guard let target else { return }
        let before = undo?.before ?? target.lyrics
        target.lyrics = lyrics
        undo = before == lyrics ? nil : LyricUndo(before: before, result: lyrics)
        if before != lyrics { registerUndo(in: target, back: before, forward: lyrics) }
    }

    /// Undo puts `back` in the draft and registers the redo that puts `forward` back again.
    private func registerUndo(in draft: GenerationViewModel, back: String, forward: String) {
        guard let undoManager else { return }
        let name = actionName
        undoManager.registerUndo(withTarget: self) { desk in
            draft.lyrics = back
            desk.undo = back == desk.undo?.before ? nil : LyricUndo(before: forward, result: back)
            desk.registerUndo(in: draft, back: forward, forward: back)
        }
        undoManager.setActionName(name)
    }
}

/// The lyrics before a write and the lyrics it left.
struct LyricUndo: Equatable {
    let before: String
    /// Nil while the writer is still writing.
    let result: String?
}

/// What the lyric bar under a lyric field offers, given what this Mac can do and what the draft asks for.
enum LyricToolState: Equatable {
    /// This Mac can't run Apple Intelligence: nothing is shown.
    case hidden
    /// Apple Intelligence is off or still getting ready. The issue says what to do.
    case unavailable(IntelligenceIssue)
    /// The draft asks for no vocals, so there is nothing to write.
    case instrumental(IntelligenceIssue)
    case ready

    static func make(availability: IntelligenceAvailability, brief: LyricBrief) -> LyricToolState {
        if let issue = availability.issue {
            return issue.kind == .deviceNotEligible ? .hidden : .unavailable(issue)
        }
        return brief.isInstrumental ? .instrumental(IntelligenceIssue(.instrumental)) : .ready
    }

    var canWrite: Bool { self == .ready }
}

/// Words for the lyric bar.
enum LyricDeskCopy {
    /// "Shaped for 30 seconds: verse and chorus." The shape the writer gives a take of this length.
    static func shape(for seconds: Double) -> String {
        let plan = LyricPlan.forLength(seconds: seconds)
        var kinds: [String] = []
        for kind in plan.kinds where !kinds.contains(kind.title.lowercased()) { kinds.append(kind.title.lowercased()) }
        let parts = kinds == ["hook"] ? "a hook" : kinds.formatted(.list(type: .and))
        return "Shaped for \(length(seconds)): \(parts)."
    }

    /// "15 seconds", "1 minute", "2 minutes", "90 seconds".
    static func length(_ seconds: Double) -> String {
        let whole = Int((seconds.isFinite ? max(0, seconds) : 30).rounded())
        if whole >= 60, whole % 60 == 0 {
            let minutes = whole / 60
            return minutes == 1 ? "1 minute" : "\(minutes) minutes"
        }
        return "\(whole) seconds"
    }

    /// "Writing the chorus…" for the section the writer is on.
    static func progress(_ sheet: LyricSheet) -> String {
        guard let kind = sheet.sections.last?.kind else { return "Finding the words…" }
        return "Writing the \(kind.title.lowercased())…"
    }
}
