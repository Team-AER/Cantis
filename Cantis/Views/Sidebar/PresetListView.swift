import SwiftData
import SwiftUI

struct PresetListView: View {
    enum Presentation {
        case sidebar, shelf
    }

    var presentation: Presentation = .sidebar
    var didChoose: () -> Void = {}
    @Environment(GenerationViewModel.self) private var draft
    @Environment(SidebarViewModel.self) private var sidebar
    @Query(sort: \Preset.updatedAt, order: .reverse) private var presets: [Preset]
    @SceneStorage("studio.lastAppliedPreset") private var lastAppliedID: String?

    /// Editing any preset field releases its selection. Keep the tapped identity
    /// if two saved presets happen to have identical contents.
    private var selectedID: UUID? {
        let matches = presets.prefix(6).filter {
            $0.prompt == draft.prompt && $0.lyricTemplate == draft.lyrics && $0.tags == draft.tags
                && $0.duration == draft.duration && $0.variance == draft.variance
        }
        return matches.first { $0.id.uuidString == lastAppliedID }?.id ?? matches.first?.id
    }

    var body: some View {
        switch presentation {
        case .sidebar:
            if !presets.isEmpty { Section("Presets") { choices } }
        case .shelf:
            if !shelf.isEmpty {
                shelfView
            } else if draft.prompt.isEmpty && draft.lyrics.isEmpty && draft.tags.isEmpty {
                Button {
                    draft.useLofiExample()
                    showDraft()
                } label: {
                    Label("Try a lofi example", systemImage: "sparkles")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(StudioPalette.ink)
            }
        }
    }

    /// Saved presets when there are any, otherwise the jackets bundled with the app.
    private var shelf: [StudioStarterPreset] {
        presets.isEmpty ? StudioStarterPreset.bundled : presets.prefix(6).map(StudioStarterPreset.init)
    }

    private var shelfView: some View {
        let items = shelf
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
                        showDraft()
                    }
                }
            }
        }
        .accessibilityElement(children: .contain)
    }

    private var choices: some View {
        let selection = selectedID
        return ForEach(presets.prefix(6)) { preset in
            PresetButton(preset: preset, presentation: presentation, selected: selection == preset.id) {
                draft.applyPreset(preset)
                lastAppliedID = preset.id.uuidString
                showDraft()
            }
        }
    }

    private func showDraft() {
        didChoose()
        if presentation == .sidebar {
            sidebar.selectedSection = draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio ? .audioToAudio : .generate
        }
    }
}

private struct PresetButton: View {
    let preset: Preset
    let presentation: PresetListView.Presentation
    let selected: Bool
    let apply: () -> Void
    @State private var hovered = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var isShelf: Bool { presentation == .shelf }
    private var duration: String { Duration.seconds(preset.duration).formatted(.time(pattern: .minuteSecond)) }

    var body: some View {
        Button(action: apply) {
            HStack(alignment: isShelf ? .top : .center, spacing: isShelf ? 16 : 10) {
                RecordSleeve(name: preset.name, tags: preset.tags, lifted: hovered || selected)
                    .frame(width: isShelf ? 74 : 32, height: isShelf ? 74 : 32)
                VStack(alignment: .leading, spacing: isShelf ? 5 : 3) {
                    Text(preset.name)
                        .font(isShelf ? .headline : .callout.weight(.medium))
                        .lineLimit(isShelf ? 2 : 1)
                    Text(preset.summary)
                        .font(isShelf ? .callout : .caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(isShelf ? 2 : 1)
                    if isShelf {
                        HStack(spacing: 9) {
                            Text(duration).monospacedDigit().foregroundStyle(.secondary)
                            Label(selected ? "Applied" : "Apply", systemImage: selected ? "checkmark" : "arrow.up.left")
                                .foregroundStyle(StudioPalette.ink)
                                .contentTransition(.opacity)
                        }
                        .font(.caption.weight(.medium))
                        .padding(.top, 3)
                    }
                }
                Spacer(minLength: 0)
            }
            .padding(.vertical, isShelf ? 6 : 3)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: selected)
        .help("Apply \(preset.name) to your draft")
        .accessibilityLabel(preset.name)
        .accessibilityValue("\(preset.summary), \(Int(preset.duration)) seconds")
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityHint("Apply this preset to the studio draft.")
    }
}
