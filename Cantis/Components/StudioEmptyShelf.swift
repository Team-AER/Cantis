import SwiftData
import SwiftUI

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
    @Environment(SidebarViewModel.self) private var sidebar
    @Query(sort: \Preset.updatedAt, order: .reverse) private var presets: [Preset]

    var body: some View {
        let starters = showsStarters ? StudioStarterPreset.shelf(from: presets, limit: 3) : []
        VStack(alignment: .leading, spacing: 18) {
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
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 118, maximum: 150), spacing: 22, alignment: .topLeading)],
                      alignment: .leading, spacing: 18) {
                ForEach(starters) { preset in
                    StudioPresetJacket(preset: preset, ghost: true,
                                       hint: "Opens Compose with this brief.") { compose(preset) }
                }
                ForEach(starters.count..<max(starters.count, slots), id: \.self) { _ in
                    ghostSlot
                }
            }
        }
        .accessibilityElement(children: .contain)
    }

    private var heading: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.title3.weight(.semibold)).accessibilityAddTraits(.isHeader)
            Text(message).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
    }

    private var ghostSlot: some View {
        VStack(alignment: .leading, spacing: 9) {
            RoundedRectangle(cornerRadius: 6)
                .strokeBorder(StudioPalette.rule, style: StrokeStyle(lineWidth: 1, dash: [4, 4]))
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

    private func compose(_ preset: StudioStarterPreset) {
        if draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio { draft.mode = .text2music }
        preset.apply(to: draft)
        sidebar.open(.generate, in: draft)
    }
}
