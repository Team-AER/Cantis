import SwiftUI

extension View {
    /// Top edge for a studio page that hides its navigation bar. Apply it to the page's `ScrollView`.
    ///
    /// Content fades and softens before it reaches the status bar, and a compact centred
    /// `title` fades in once the page has scrolled `revealAfter` points, which should be
    /// the distance at which the page's own masthead has left the screen.
    func studioScrollEdge(_ title: String, revealAfter: CGFloat) -> some View {
        modifier(MobileScrollEdge(title: title, revealAfter: revealAfter))
    }
}

extension EnvironmentValues {
    /// Height of the `studioScrollEdge` bar, available to the scroll view's content so it can
    /// tell whether a view is hidden under the bar.
    @Entry var studioScrollEdgeInset: CGFloat = 0
}

private struct MobileScrollEdge: ViewModifier {
    let title: String
    let revealAfter: CGFloat
    @State private var state = EdgeState()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @ScaledMetric(relativeTo: .headline) private var barHeight: CGFloat = 38
    private let fade: CGFloat = 14

    private struct EdgeState: Equatable {
        var scrolled = false
        var revealed = false
    }

    func body(content: Content) -> some View {
        content
            .onScrollGeometryChange(for: EdgeState.self) { geometry in
                let offset = geometry.contentOffset.y + geometry.contentInsets.top
                return EdgeState(scrolled: offset > 1, revealed: offset > max(revealAfter, 1))
            } action: { _, next in
                withAnimation(reduceMotion ? nil : MobileStudioMotion.quick) { state = next }
            }
            .environment(\.studioScrollEdgeInset, barHeight)
            // The bar is a solid backdrop from the top of the screen through the compact title,
            // so nothing is readable behind the status bar or the title. Only a short fade sits below it.
            .scrollEdgeEffectStyle(.soft, for: .top)
            .safeAreaBar(edge: .top, spacing: 0) { bar }
    }

    private var bar: some View {
        Text(title)
            .font(.headline)
            .lineLimit(1)
            .minimumScaleFactor(0.8)
            .opacity(state.revealed ? 1 : 0)
            .frame(maxWidth: .infinity, minHeight: barHeight)
            .padding(.horizontal, 60)
            .background {
                StudioPalette.backdrop
                    .overlay(alignment: .bottom) {
                        // Reduce Transparency keeps a hard, fully opaque edge.
                        if !reduceTransparency {
                            LinearGradient(colors: [StudioPalette.backdrop, StudioPalette.backdrop.opacity(0)],
                                           startPoint: .top, endPoint: .bottom)
                                .frame(height: fade)
                                .offset(y: fade)
                        }
                    }
                    .ignoresSafeArea(edges: .top)
                    .opacity(state.scrolled ? 1 : 0)
                    .allowsHitTesting(false)
            }
            // The masthead remains the page heading for VoiceOver.
            .accessibilityHidden(true)
            .allowsHitTesting(false)
    }
}
