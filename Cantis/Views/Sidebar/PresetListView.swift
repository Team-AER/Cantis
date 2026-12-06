import AppKit
import SwiftData
import SwiftUI

/// The Compose preset shelf: printed jackets that write their brief into the draft.
struct PresetListView: View {
    @Environment(GenerationViewModel.self) private var draft
    @Environment(StudioIntelligence.self) private var intelligence: StudioIntelligence?
    @Query(sort: \Preset.updatedAt, order: .reverse) private var presets: [Preset]
    @SceneStorage("studio.lastAppliedPreset") private var lastAppliedID: String?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var pressedID: String?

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
            StudioSectionTitle("Start with a preset")
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 118, maximum: 150), spacing: 22, alignment: .topLeading)],
                      alignment: .leading, spacing: 18) {
                ForEach(items) { preset in
                    StudioPresetJacket(preset: preset, selected: selection == preset.id,
                                       pressed: pressedID == preset.id && draft.typingBrief != nil) {
                        choose(preset)
                    }
                    .studioDemoCell("preset", items.firstIndex { $0.id == preset.id })
                }
            }
        }
        .accessibilityElement(children: .contain)
    }

    /// The jacket presses in while its brief types into the draft. Reduce Motion
    /// and VoiceOver get the whole brief at once.
    private func choose(_ preset: StudioStarterPreset) {
        // Lyrics being written for the old brief would land on the new one.
        intelligence?.lyricDesk.briefReplaced(in: draft)
        preset.apply(to: draft)
        lastAppliedID = preset.id
        guard !reduceMotion, !NSWorkspace.shared.isVoiceOverEnabled else { return }
        pressedID = preset.id
        draft.typeBrief(preset.prompt)
    }
}
