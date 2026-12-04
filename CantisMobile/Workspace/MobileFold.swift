import SwiftUI

extension EnvironmentValues {
    /// Where a half-open hinge creases this window, as an x position in global coordinates, or nil when
    /// nothing folds across it. Two-column pages put their gutter on it, so the crease never runs through
    /// a control and each half of a book-held iPhone Duo reads as a page of its own.
    @Entry var mobileFoldLine: CGFloat?
    /// Where the hinge runs down this window whenever the device is unfolded, held flat or half open, as an x
    /// position in global coordinates, or nil without one. Grids that span it keep a gutter on it, so the crease
    /// never runs through a jacket even when it is barely visible.
    @Entry var mobileHingeLine: CGFloat?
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

    /// The hinge of an unfolded device across a window `size` wide and tall, flat or half open.
    static func hingeLine(unfolded: Bool, windowSize: CGSize) -> CGFloat? {
        guard unfolded, windowSize.width > windowSize.height else { return nil }
        return windowSize.width / 2
    }

    /// Equal columns for a grid row from `rowMinX` to `rowMaxX` that keep a `hingeGutter` centred on `hinge`,
    /// or nil when the hinge misses the row, or when either side couldn't hold a column `minimum` wide. Each
    /// item is the column's width and the space after it. The columns fill the side before the hinge exactly;
    /// any slack sits at the trailing end, as in a leading-aligned grid.
    static func hingeColumns(hinge: CGFloat?, rowMinX: CGFloat, rowMaxX: CGFloat, minimum: CGFloat, maximum: CGFloat,
                             spacing: CGFloat, hingeGutter: CGFloat) -> [(width: CGFloat, spacing: CGFloat)]? {
        guard let hinge else { return nil }
        let leading = hinge - hingeGutter / 2 - rowMinX
        let trailing = rowMaxX - hinge - hingeGutter / 2
        guard leading >= minimum, trailing >= minimum else { return nil }
        // The fewest leading columns that stay within the maximum width, so each is as large as it can be.
        var count = max(1, Int(((leading + spacing) / (maximum + spacing)).rounded(.up)))
        var width = (leading - CGFloat(count - 1) * spacing) / CGFloat(count)
        while width > maximum {
            count += 1
            width = (leading - CGFloat(count - 1) * spacing) / CGFloat(count)
        }
        // A column a little under the minimum is better than one far over the maximum.
        guard width >= minimum * 0.9 else { return nil }
        let after = Int(((trailing + spacing) / (width + spacing)).rounded(.down))
        guard after >= 1 else { return nil }
        return (0..<(count + after)).map { index in
            (width, index == count - 1 ? hingeGutter : spacing)
        }
    }
}

extension View {
    /// Reports whether the device's hinge is half open. Devices without a hinge, and systems before the
    /// hinge API, always report false. Changes arrive inside `animation`, so layouts that follow the
    /// crease move with the posture instead of jumping.
    func onHalfOpenChange(animation: Animation?, _ action: @escaping (Bool) -> Void) -> some View {
        modifier(MobileHingeObserver(animation: animation) { action($0 == .halfOpen) })
    }

    /// Reports whether the device is unfolded, held flat or half open. Devices without a hinge always report false.
    func onUnfoldChange(_ action: @escaping (Bool) -> Void) -> some View {
        modifier(MobileHingeObserver(animation: nil) { action($0 != .closed) })
    }

    /// Reports the edge a vertical tab bar runs down, as on iPhone Duo's outer screen, or nil for a
    /// horizontal bar or a system that cannot say.
    func onVerticalTabBarEdgeChange(_ action: @escaping (HorizontalEdge?) -> Void) -> some View {
        modifier(MobileTabBarEdgeReader(action: action))
    }
}

private enum MobileHingePosture { case closed, halfOpen, open }

private struct MobileHingeObserver: ViewModifier {
    let animation: Animation?
    let action: (MobileHingePosture) -> Void

    func body(content: Content) -> some View {
        if #available(iOS 27.1, *) {
            content.onHingeChange { _, context in
                let status = context.hinge?.status
                let posture: MobileHingePosture = status == .partiallyOpen ? .halfOpen
                    : status == .fullyOpen ? .open : .closed
                withAnimation(animation) { action(posture) }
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
