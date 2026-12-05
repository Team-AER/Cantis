import SwiftUI

/// How the Mix page moves, from the studio's one vocabulary (`StudioMotion`), shared with the Mac. With Reduce
/// Motion, nothing travels: views cross-fade in place with `StudioMotion.reduced`.
enum MobileMixMotion {
    /// The track inspector rising from below and settling, or leaving.
    static func panel(_ reduceMotion: Bool) -> Animation { StudioMotion.motion(StudioMotion.panel, reduceMotion: reduceMotion) }
    /// Lanes inserted, removed or restored by undo; the Timeline ⇄ Mixer swap.
    static func layout(_ reduceMotion: Bool) -> Animation { StudioMotion.motion(StudioMotion.layout, reduceMotion: reduceMotion) }
    /// A lane becoming the selection.
    static func select(_ reduceMotion: Bool) -> Animation { StudioMotion.motion(StudioMotion.select, reduceMotion: reduceMotion) }

    /// How far the inspector travels: a short rise rather than its full height, so it reads as settling
    /// into place instead of being pushed up from off screen.
    static let panelTravel: CGFloat = 56

    /// New lanes open from their top edge; removed ones fold away where they were.
    static func lane(_ reduceMotion: Bool) -> AnyTransition {
        reduceMotion ? .opacity : .asymmetric(
            insertion: .opacity.combined(with: .scale(scale: 0.96, anchor: .top)),
            removal: .opacity.combined(with: .scale(scale: 0.96, anchor: .center)))
    }

    /// Timeline ⇄ Mixer: the outgoing view fades, the incoming one fades in with a 6 pt rise.
    static func swap(_ reduceMotion: Bool) -> AnyTransition {
        reduceMotion ? .opacity : .asymmetric(insertion: .opacity.combined(with: .offset(y: 6)), removal: .opacity)
    }
}

extension EnvironmentValues {
    /// False while the track inspector is hidden or on its way out, so its rows can follow it in one by one.
    @Entry var mobileMixRevealed = true
}

extension View {
    /// Inspector rows arrive a beat after the panel, each a little later than the one above. They leave
    /// together with it. With Reduce Motion they simply fade with the panel.
    func mobileMixReveal(order: Int) -> some View {
        modifier(MobileMixReveal(order: order))
    }
}

private struct MobileMixReveal: ViewModifier {
    let order: Int
    @Environment(\.mobileMixRevealed) private var revealed
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func body(content: Content) -> some View {
        if reduceMotion {
            content
        } else {
            content.animation(revealed ? MobileStudioMotion.panel.delay(0.035 * Double(order)) : MobileStudioMotion.quick) {
                $0.opacity(revealed ? 1 : 0)
                    .offset(y: revealed ? 0 : 10)
            }
        }
    }
}
