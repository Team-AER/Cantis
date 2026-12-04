import SwiftUI

struct GenerationView: View {
    let action: StudioAction
    let showSetup: () -> Void

    @Environment(GenerationViewModel.self) private var viewModel
    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var tagText = ""
    @State private var lyricsExpanded = false

    var body: some View {
        ScrollView {
            fields
        }
        .background(StudioPalette.backdrop)
        .onAppear { lyricsExpanded = !viewModel.lyrics.isEmpty }
        .onChange(of: viewModel.lyrics.isEmpty) { _, empty in
            if !empty { lyricsExpanded = true }
        }
    }

    private var fields: some View {
        @Bindable var draft = viewModel
        return VStack(alignment: .leading, spacing: 24) {
            ComposeIntroduction()
            Divider()
            if let sound = engine.draftSound {
                HStack(spacing: 12) {
                    RecordSleeve(name: sound.name, tags: []).frame(width: 42, height: 42)
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Personal sound").font(.caption).foregroundStyle(.secondary)
                        Text(sound.name).font(.headline).lineLimit(2)
                    }
                    Spacer()
                    Button("Remove from draft") { try? engine.selectSound(nil) }
                        .buttonStyle(.borderless).font(.callout)
                        .disabled(!engine.canBeginModelOperation)
                }
                .padding(12)
                .background(StudioPalette.panel, in: .rect(cornerRadius: 10))
                .accessibilityElement(children: .contain)
            }
            CompositionBrief(action: action, showSetup: showSetup)
            generationFeedback
            PresetListView()
            TagEditorView(tags: viewModel.tags, draftTag: $tagText, onAddTag: viewModel.addTag, onRemoveTag: viewModel.removeTag)
            DisclosureGroup(isExpanded: $lyricsExpanded) {
                LyricEditorView(lyrics: $draft.lyrics).padding(.top, 6)
            } label: {
                Label(viewModel.lyrics.isEmpty ? "Add lyrics" : "Your lyrics", systemImage: "text.alignleft")
            }
            advancedSection
        }
        .animation(reduceMotion ? nil : .smooth(duration: 0.22), value: viewModel.mode)
        .padding(.vertical, 24)
        .studioPageWidth()
    }

    /// Advanced controls unfold below everything else, so switching levels never
    /// moves the brief, the shelf or the lyrics.
    private var advancedSection: some View {
        VStack(alignment: .leading, spacing: 0) {
            if settings.advancedStudio {
                ParameterControlsView()
                    .transition(.asymmetric(insertion: .opacity.combined(with: .offset(y: -10)), removal: .opacity))
            }
        }
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .clipped()
        .animation(reduceMotion ? nil : .easeOut(duration: 0.18), value: settings.advancedStudio)
    }

    @ViewBuilder
    private var generationFeedback: some View {
        if case .error(let message) = engine.modelState {
            Label(message, systemImage: "exclamationmark.circle").foregroundStyle(.secondary).textSelection(.enabled)
        } else {
            switch viewModel.state {
            case .preparing, .generating:
                VStack(alignment: .leading, spacing: 6) {
                    Text(viewModel.progressMessage).font(.callout.monospacedDigit())
                    if viewModel.state == .generating { ProgressView(value: viewModel.progress) }
                    else { ProgressView() }
                }
                .progressViewStyle(.linear)
                .accessibilityIdentifier("generation-progress-counter")
            case .completed:
                Label("Track saved", systemImage: "checkmark.circle").font(.callout)
            case .failed(let message):
                HStack {
                    Label(message, systemImage: "exclamationmark.circle")
                    Spacer()
                    Button("Dismiss") { viewModel.state = .idle }.buttonStyle(.borderless)
                }.font(.callout)
            case .idle:
                if engine.modelState.isReady, let hint = viewModel.missingInput {
                    Label(hint, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary)
                }
            }
        }
    }
}

/// The Compose masthead. The title stays put across starting points; the
/// line beneath it and the artwork follow the draft.
private struct ComposeIntroduction: View {
    @Environment(SettingsViewModel.self) private var settings
    @Environment(GenerationViewModel.self) private var draft

    private var usesAudio: Bool { draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio }

    var body: some View {
        StudioMasthead(lead: "Compose", accent: "studio.") {
            Text(usesAudio
                 ? "Choose a clip to reinterpret, edit, or use as a reference."
                 : "Start with a description or a preset. Add lyrics if you like.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            StudioModePicker()
        } artwork: {
            if usesAudio {
                StudioInstrument(page: .audio)
            } else {
                StudioPressing(mode: draft.mode, tags: draft.tags, expanded: settings.advancedStudio,
                               progress: draft.state.isBusy ? min(draft.progress, 0.99) : draft.state == .completed ? 1 : nil)
            }
        }
    }
}
