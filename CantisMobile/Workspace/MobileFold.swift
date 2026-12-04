import SwiftUI

extension EnvironmentValues {
    /// Where a half-open hinge creases this window, as an x position in global coordinates, or nil when
    /// nothing folds across it. Two-column pages put their gutter on it, so the crease never runs through
    /// a control and each half of a book-held iPhone Duo reads as a page of its own.
    @Entry var mobileFoldLine: CGFloat?
}

/// Splits a row into a leading column and a trailing column with a gutter between them.
enum MobileFold {
    /// The leading column's width that centres the gutter on `foldLine`, or nil when the fold misses the row
    /// or would leave either column narrower than its minimum, in which case the page keeps its usual split.
    ///
    /// - Parameters:
    ///   - foldLine: The crease in the coordinate space of `rowMinX`.
    ///   - rowMinX: Where the row starts.
    ///   - rowWidth: The row's full width, gutter included.
    ///   - gutter: The space between the columns, centred on the crease.
    static func leadingWidth(foldLine: CGFloat?, rowMinX: CGFloat, rowWidth: CGFloat, gutter: CGFloat,
                             minimumLeading: CGFloat, minimumTrailing: CGFloat) -> CGFloat? {
        guard let foldLine, rowWidth > 0 else { return nil }
        let leading = (foldLine - gutter / 2 - rowMinX).rounded()
        let trailing = rowWidth - gutter - leading
        guard leading >= minimumLeading, trailing >= minimumTrailing else { return nil }
        return leading
    }

    /// The crease of a window `size` wide and tall, given the hinge's state. Only a half-open hinge that runs
    /// top to bottom counts: held flat, the crease is barely visible and the regular layout reads best, and a
    /// window taller than it is wide has been turned so the hinge lies across it.
    static func foldLine(halfOpen: Bool, windowSize: CGSize) -> CGFloat? {
        guard halfOpen, windowSize.width > windowSize.height else { return nil }
        return windowSize.width / 2
    }
}

extension View {
    /// Reports whether the device's hinge is half open. Devices without a hinge, and systems before the
    /// hinge API, always report false. Changes arrive inside `animation`, so layouts that follow the
    /// crease move with the posture instead of jumping.
    func onHalfOpenChange(animation: Animation?, _ action: @escaping (Bool) -> Void) -> some View {
        modifier(MobileHingeObserver(animation: animation, action: action))
    }

    /// Reports the edge a vertical tab bar runs down, as on iPhone Duo's outer screen, or nil for a
    /// horizontal bar or a system that cannot say.
    func onVerticalTabBarEdgeChange(_ action: @escaping (HorizontalEdge?) -> Void) -> some View {
        modifier(MobileTabBarEdgeReader(action: action))
    }
}

private struct MobileHingeObserver: ViewModifier {
    let animation: Animation?
    let action: (Bool) -> Void

    func body(content: Content) -> some View {
        if #available(iOS 27.1, *) {
            content.onHingeChange { _, context in
                let halfOpen = context.hinge?.status == .partiallyOpen
                withAnimation(animation) { action(halfOpen) }
            }
        } else {
            content
        }
    }
}

private struct MobileTabBarEdgeReader: ViewModifier {
    let action: (HorizontalEdge?) -> Void

    func body(content: Content) -> some View {
        if #available(iOS 27.1, *) {
            content.modifier(Reader(action: action))
        } else {
            content
        }
    }

    @available(iOS 27.1, *)
    private struct Reader: ViewModifier {
        let action: (HorizontalEdge?) -> Void
        @Environment(\.toolbarVerticalEdge) private var edge

        func body(content: Content) -> some View {
            content.onChange(of: edge, initial: true) { _, edge in action(edge) }
        }
    }
}
