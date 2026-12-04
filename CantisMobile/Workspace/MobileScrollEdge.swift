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

private struct MobileScrollEdge: ViewModifier {
    let title: String
    let revealAfter: CGFloat
    @State private var state = EdgeState()
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ScaledMetric(relativeTo: .headline) private var barHeight: CGFloat = 38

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
                withAnimation(reduceMotion ? nil : .easeOut(duration: 0.2)) { state = next }
            }
            // The system edge effect blurs content under the bar; the backdrop fade below
            // keeps the status bar clear wherever that effect is lighter.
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
            .background(alignment: .top) {
                // Extends up behind the status bar: opaque there, then fading across the bar.
                GeometryReader { proxy in
                    let total = max(1, proxy.size.height)
                    let inset = min(proxy.safeAreaInsets.top, total)
                    let bar = total - inset
                    LinearGradient(stops: [
                        .init(color: StudioPalette.backdrop, location: 0),
                        .init(color: StudioPalette.backdrop, location: (inset + bar * 0.3) / total),
                        .init(color: StudioPalette.backdrop.opacity(state.revealed ? 0.75 : 0.35),
                              location: (inset + bar * 0.7) / total),
                        .init(color: StudioPalette.backdrop.opacity(0), location: 1)
                    ], startPoint: .top, endPoint: .bottom)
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
