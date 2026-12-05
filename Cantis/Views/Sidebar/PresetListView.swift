import SwiftData
import SwiftUI

/// The Compose preset shelf: printed jackets that write their brief into the draft.
struct PresetListView: View {
    @Environment(GenerationViewModel.self) private var draft
    @Query(sort: \Preset.updatedAt, order: .reverse) private var presets: [Preset]
    @SceneStorage("studio.lastAppliedPreset") private var lastAppliedID: String?

    var body: some View {
        let items = StudioStarterPreset.shelf(from: presets, limit: 6)
        if !items.isEmpty {
            shelf(items)
        } else if draft.prompt.isEmpty && draft.lyrics.isEmpty && draft.tags.isEmpty {
            Button {
                draft.useLofiExample()
            } label: {
                Label("Try a lofi example", systemImage: "sparkles")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(StudioPalette.ink)
        }
    }

    /// Editing any preset field releases its selection. Keep the tapped identity
    /// if two presets happen to have identical contents.
    private func shelf(_ items: [StudioStarterPreset]) -> some View {
        let selection = items.first { $0.id == lastAppliedID && $0.matches(draft) }?.id
            ?? items.first { $0.matches(draft) }?.id
        return VStack(alignment: .leading, spacing: 14) {
            Text("Start with a preset")
                .font(.title3.weight(.semibold))
                .accessibilityAddTraits(.isHeader)
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 118, maximum: 150), spacing: 22, alignment: .topLeading)],
                      alignment: .leading, spacing: 18) {
                ForEach(items) { preset in
                    StudioPresetJacket(preset: preset, selected: selection == preset.id) {
                        preset.apply(to: draft)
                        lastAppliedID = preset.id
                    }
                }
            }
        }
        .accessibilityElement(children: .contain)
    }
}
