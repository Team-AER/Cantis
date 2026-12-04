import SwiftUI

/// Equal-width columns for the track actions, read left to right then down, so the order is the same in
/// every layout: Mute, Solo, Trim, Split, Reimagine, Options. Uses up to `maxColumns` columns, as many as
/// fit the widest action; a row is never left with a single orphaned control while another has room.
struct MobileMixActionGrid: Layout {
    var maxColumns = 3
    var spacing: CGFloat = 8

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let ideal = idealCell(subviews)
        let columns = columnCount(for: proposal.width, ideal: ideal, count: subviews.count)
        let width = proposal.width ?? CGFloat(columns) * ideal.width + CGFloat(columns - 1) * spacing
        let cell = cellWidth(width, columns: columns)
        let heights = rowHeights(subviews, columns: columns, cell: cell)
        return CGSize(width: width, height: heights.reduce(0, +) + CGFloat(max(0, heights.count - 1)) * spacing)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let columns = columnCount(for: bounds.width, ideal: idealCell(subviews), count: subviews.count)
        let cell = cellWidth(bounds.width, columns: columns)
        let heights = rowHeights(subviews, columns: columns, cell: cell)
        var y = bounds.minY
        for (row, height) in heights.enumerated() {
            for column in 0..<columns {
                let index = row * columns + column
                guard index < subviews.count else { break }
                let x = bounds.minX + CGFloat(column) * (cell + spacing)
                subviews[index].place(at: CGPoint(x: x, y: y), anchor: .topLeading,
                                      proposal: ProposedViewSize(width: cell, height: height))
            }
            y += height + spacing
        }
    }

    private func idealCell(_ subviews: Subviews) -> CGSize {
        subviews.reduce(.zero) { size, view in
            let ideal = view.sizeThatFits(.unspecified)
            return CGSize(width: max(size.width, ideal.width), height: max(size.height, ideal.height))
        }
    }

    private func columnCount(for width: CGFloat?, ideal: CGSize, count: Int) -> Int {
        guard count > 0 else { return 1 }
        var columns = min(maxColumns, count)
        if let width {
            while columns > 1, CGFloat(columns) * ideal.width + CGFloat(columns - 1) * spacing > width { columns -= 1 }
        }
        // Prefer an even split (3 × 2 over 4 + 2) when the actions do not fill whole rows.
        while columns > 2, count % columns != 0, count % (columns - 1) == 0 { columns -= 1 }
        return columns
    }

    private func cellWidth(_ width: CGFloat, columns: Int) -> CGFloat {
        max(0, (width - CGFloat(columns - 1) * spacing) / CGFloat(columns))
    }

    private func rowHeights(_ subviews: Subviews, columns: Int, cell: CGFloat) -> [CGFloat] {
        stride(from: 0, to: subviews.count, by: columns).map { start in
            subviews[start..<min(subviews.count, start + columns)]
                .map { $0.sizeThatFits(ProposedViewSize(width: cell, height: nil)).height }
                .max() ?? 0
        }
    }
}
