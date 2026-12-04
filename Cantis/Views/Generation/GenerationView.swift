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
            StudioIntroduction()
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
            TagEditorView(tags: viewModel.tags, draftTag: $tagText, onAddTag: viewModel.addTag, onRemoveTag: viewModel.removeTag)
            DisclosureGroup(isExpanded: $lyricsExpanded) {
                LyricEditorView(lyrics: $draft.lyrics).padding(.top, 6)
            } label: {
                Label(viewModel.lyrics.isEmpty ? "Add lyrics" : "Your lyrics", systemImage: "text.alignleft")
            }
            if settings.advancedStudio {
                ParameterControlsView()
                    .transition(.move(edge: .top).combined(with: .opacity))
            } else {
                PresetListView(presentation: .shelf)
                    .transition(.opacity)
            }
        }
        .animation(reduceMotion ? nil : .smooth(duration: 0.26), value: settings.advancedStudio)
        .animation(reduceMotion ? nil : .smooth(duration: 0.22), value: viewModel.mode)
        .padding(.vertical, 24)
        .studioPageWidth()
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
