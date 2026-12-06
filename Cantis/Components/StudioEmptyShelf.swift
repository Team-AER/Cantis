import SwiftData
import SwiftUI

/// The shelf rhythm every sleeve grid on the Mac shares: Compose's presets, the empty libraries and Library's takes
/// and recordings.
enum StudioShelf {
    static let minimumCell: CGFloat = 118
    static let maximumCell: CGFloat = 150
    static let columnSpacing: CGFloat = 22
    static let rowSpacing: CGFloat = 18

    static var columns: [GridItem] {
        [GridItem(.adaptive(minimum: minimumCell, maximum: maximumCell), spacing: columnSpacing, alignment: .topLeading)]
    }

    /// How many columns `columns` lays out in a width, for moving through a shelf with the arrow keys.
    static func columnCount(for width: CGFloat) -> Int {
        max(1, Int((width + columnSpacing) / (minimumCell + columnSpacing)))
    }

    /// How cells arrive and leave as the shelf changes: they scale from 0.92 and fade while their neighbours
    /// reflow. Reduce Motion only fades them.
    static func transition(reduceMotion: Bool) -> AnyTransition {
        reduceMotion ? .opacity : .scale(scale: 0.92).combined(with: .opacity)
    }
}

/// A shelf's heading: its title, one line beneath it and the shelf's action on the right, or beneath them when
/// the row is too narrow.
struct StudioShelfHeading<Action: View>: View {
    let title: String
    let message: String
    @ViewBuilder let action: Action

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .center, spacing: 16) {
                heading
                Spacer(minLength: 0)
                action
            }
            VStack(alignment: .leading, spacing: 12) {
                heading
                action
            }
        }
    }

    private var heading: some View {
        VStack(alignment: .leading, spacing: 4) {
            StudioSectionTitle(title)
                .contentTransition(.opacity)
            Text(message).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                .contentTransition(.opacity)
        }
    }
}

/// A slot waiting for a sleeve.
struct StudioShelfGhost: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            RoundedRectangle(cornerRadius: 6)
                .strokeBorder(StudioPalette.rule, style: StrokeStyle(lineWidth: 0.75, dash: [4, 4]))
                .background(RoundedRectangle(cornerRadius: 6).fill(.white.opacity(0.02)))
                .aspectRatio(1, contentMode: .fit)
            // Matches the jacket caption height so every row stays aligned.
            VStack(alignment: .leading, spacing: 3) {
                Text(verbatim: " ").font(.headline)
                Text(verbatim: " ").font(.caption)
            }
        }
        .accessibilityHidden(true)
    }
}

/// An empty library laid out as the shelf it will become. The starter jackets
/// sit at low ink in the first slots and write their brief into Compose, the
/// remaining slots wait for the first result, and the page's one primary
/// action sits beside the heading. A shelf for audio the musician brings in
/// leaves the jackets out and shows only the waiting slots.
struct StudioEmptyShelf<Action: View>: View {
    let title: String
    let message: String
    /// The Library shelf seeds its first slots with starter jackets. Other shelves show only the waiting slots.
    var showsStarters = true
    var slots = 6
    @ViewBuilder let action: Action

    @Environment(GenerationViewModel.self) private var draft
    @Environment(StudioIntelligence.self) private var intelligence: StudioIntelligence?
    @Environment(SidebarViewModel.self) private var sidebar
    @Query(sort: \Preset.updatedAt, order: .reverse) private var presets: [Preset]
    /// Columns on the shelf. The waiting slots fill one row, so a narrow page never shows a second row of empties.
    @State private var columnCount = 6

    var body: some View {
        let starters = showsStarters ? StudioStarterPreset.shelf(from: presets, limit: 3) : []
        let filled = max(starters.count, min(slots, columnCount))
        VStack(alignment: .leading, spacing: 18) {
            StudioShelfHeading(title: title, message: message) { action }
            LazyVGrid(columns: StudioShelf.columns, alignment: .leading, spacing: StudioShelf.rowSpacing) {
                ForEach(starters) { preset in
                    StudioPresetJacket(preset: preset, ghost: true,
                                       hint: "Opens Compose with this brief.") { compose(preset) }
                }
                ForEach(starters.count..<filled, id: \.self) { _ in
                    StudioShelfGhost()
                }
            }
            .onGeometryChange(for: Int.self) { StudioShelf.columnCount(for: $0.size.width) } action: { columnCount = $0 }
        }
        .accessibilityElement(children: .contain)
    }

    private func compose(_ preset: StudioStarterPreset) {
        if draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio { draft.mode = .text2music }
        // Lyrics being written for the old brief would land on the new one.
        intelligence?.lyricDesk.briefReplaced(in: draft)
        preset.apply(to: draft)
        sidebar.open(.generate, in: draft)
    }
}
