import SwiftUI

/// The studio's one motion vocabulary. Every curve in the Mac app, and in the components it shares with iPhone and
/// iPad, comes from here, so things that mean the same move the same way.
///
/// Reduce Motion: views pass `nil` (no animation) for decoration that only moves, and `reduced` where a change of
/// state still needs to read as a change.
enum StudioMotion {
    // MARK: Selection and lift

    /// A thumb sliding to a new segment, a chip highlight or a mark moving to the chosen item.
    static let select = Animation.spring(duration: 0.32, bounce: 0.08)
    /// A sleeve lifting off the shelf, a record peeking out, a panel opening.
    static let panel = Animation.spring(duration: 0.35, bounce: 0.12)
    /// A press acknowledged: a jacket or button giving under the pointer and springing back.
    static let tapBounce = Animation.spring(duration: 0.24, bounce: 0.3)

    // MARK: Records

    /// A record sliding out of its jacket to turn.
    static let recordOut = Animation.spring(duration: 0.6, bounce: 0.12)
    /// A record sliding home into its jacket once it has come to rest.
    static let recordHome = Animation.spring(duration: 0.5, bounce: 0.08)
    /// Artwork travelling a long way or changing size: the pressing growing into the masthead band and back.
    static let travel = Animation.spring(duration: 0.55, bounce: 0.1)
    /// A pressing settling into its first pose when a page opens. Plays once.
    static let entrance = Animation.spring(duration: 0.8, bounce: 0.08)

    // MARK: Content

    /// Small content changes: a line of text replaced, a control appearing, a page switching.
    static let quick = Animation.smooth(duration: 0.22)
    /// Content reflowing: shelves inserting or removing cells, panels opening beside the page.
    static let layout = Animation.smooth(duration: 0.3)
    /// A jacket printing its art onto blank stock.
    static let print = Animation.smooth(duration: 0.45)
    /// Pointer hover feedback.
    static let hover = Animation.easeOut(duration: 0.14)
    /// Something coming to rest after a longer move, such as a finished take's beat before it settles.
    static let settle = Animation.easeOut(duration: 0.5)
    /// A bar following reported progress. Linear, so successive updates join into one steady motion.
    static let progress = Animation.linear(duration: 0.18)

    // MARK: Signature one-offs

    /// The tonearm swinging onto the record when a render starts, and lifting when it ends.
    static let turntableEngagement = Animation.easeInOut(duration: 0.45)
    /// A whole new pressing printing from left to right after a take is saved.
    static let pressingPrint = Animation.easeInOut(duration: 0.7)
    /// A sleeve turning edge-on before its new art comes round.
    static let turnoverOut = Animation.easeIn(duration: 0.12)
    /// The new face of a turned sleeve coming round.
    static let turnoverIn = Animation.easeOut(duration: 0.16)
    /// A landed record nudging its jacket, then the jacket springing back.
    static let nudge = Animation.easeOut(duration: 0.07)
    static let nudgeBack = Animation.spring(duration: 0.4, bounce: 0.3)

    // MARK: Apple Intelligence

    /// A generated cover developing onto a jacket: the halftone edge runs across, then the colour resolves behind
    /// it. Slower than the pressing's print, so the image reads as arriving rather than swapped.
    static let coverDevelop = Animation.timingCurve(0.3, 0.12, 0.3, 1, duration: 1.9)
    /// A cover loaded from disk appearing on a jacket that was showing its print.
    static let coverFade = Animation.easeOut(duration: 0.25)
    /// A candidate sleeve pulled up out of the crate into the fan.
    static let crateLift = Animation.spring(duration: 0.62, bounce: 0.16)
    /// One written line drying from wet cobalt to ink, and settling onto its baseline.
    static let inkSettle = Animation.spring(duration: 0.5, bounce: 0.18)

    // MARK: Reduce Motion

    /// The single Reduce Motion fallback: a cross-fade with no travel or bounce.
    static let reduced = Animation.easeInOut(duration: 0.3)

    /// `animation`, or the Reduce Motion fallback.
    static func motion(_ animation: Animation, reduceMotion: Bool) -> Animation {
        reduceMotion ? reduced : animation
    }
}
