import SwiftData
import SwiftUI

struct GenerationView: View {
    let action: StudioAction
    let showSetup: () -> Void

    @Environment(GenerationViewModel.self) private var viewModel
    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.modelContext) private var modelContext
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
        #if DEBUG
        .task {
            guard DemoRender.autostarts, viewModel.prompt.isEmpty else { return }
            try? await Task.sleep(for: .seconds(2))
            viewModel.prompt = "synthwave track with pulsing bass arpeggios and gated snare"
            viewModel.tags = ["electronic", "synth", "driving"]
            viewModel.generate(in: modelContext)
            guard DemoRender.autocancels else { return }
            try? await Task.sleep(for: .seconds(4.5))
            viewModel.cancel()
        }
        #endif
    }

    private var fields: some View {
        @Bindable var draft = viewModel
        return VStack(alignment: .leading, spacing: 24) {
            ComposeIntroduction()
            Divider()
            if let sound = engine.draftSound {
                DraftSoundCard(sound: sound)
            }
            VStack(alignment: .leading, spacing: 14) {
                CompositionBrief(action: action, showSetup: showSetup)
                statusRow
            }
            PresetListView()
            TagEditorView(tags: viewModel.tags, draftTag: $tagText, onAddTag: viewModel.addTag, onRemoveTag: viewModel.removeTag)
            DisclosureGroup(isExpanded: $lyricsExpanded) {
                LyricEditorView(lyrics: $draft.lyrics).padding(.top, 6)
            } label: {
                Label(viewModel.lyrics.isEmpty ? "Add lyrics" : "Your lyrics", systemImage: "text.alignleft")
            }
            advancedSection
        }
        .animation(reduceMotion ? nil : StudioMotion.quick, value: viewModel.mode)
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
        .animation(reduceMotion ? nil : StudioMotion.quick, value: settings.advancedStudio)
    }

    /// The render's phase, percentage and bar, or a note when nothing renders. The row keeps one height in every
    /// state, so a render starting or ending never moves the presets, tags or lyrics below it.
    private var statusRow: some View {
        ZStack(alignment: .topLeading) {
            StudioRenderStatus(phase: renderPhase, fraction: viewModel.progress)
            note
                .transition(.opacity)
        }
        .frame(maxWidth: .infinity, minHeight: Self.statusHeight, alignment: .topLeading)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: noteID)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("generation-progress-counter")
    }

    private var modelError: String? {
        if case .error(let message) = engine.modelState { message } else { nil }
    }

    /// One callout line, the gap and the bar.
    private static let statusHeight: CGFloat = 28

    private var renderPhase: String? {
        guard modelError == nil else { return nil }
        switch viewModel.state {
        case .preparing, .generating: return viewModel.progressMessage
        case .completed: return "Take ready"
        case .idle, .failed: return nil
        }
    }

    /// Identifies which note shows, so notes cross-fade rather than snap.
    private var noteID: String {
        if let message = modelError { return "model:" + message }
        switch viewModel.state {
        case .failed(let message): return "failed:" + message
        case .idle where engine.modelState.isReady: return "hint:" + (viewModel.missingInput ?? "")
        default: return ""
        }
    }

    @ViewBuilder private var note: some View {
        if let message = modelError {
            Label(message, systemImage: "exclamationmark.circle")
                .font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        } else if case .failed(let message) = viewModel.state {
            HStack(alignment: .firstTextBaseline) {
                Label(message, systemImage: "exclamationmark.circle")
                    .foregroundStyle(StudioPalette.pink)
                    .fixedSize(horizontal: false, vertical: true)
                Spacer()
                Button("Dismiss") { viewModel.state = .idle }
                    .buttonStyle(.borderless)
                    .foregroundStyle(StudioPalette.ink)
            }
            .font(.callout)
        } else if viewModel.state == .idle, engine.modelState.isReady, let hint = viewModel.missingInput {
            Label(hint, systemImage: "info.circle").font(.callout).foregroundStyle(.secondary)
        }
    }
}

/// The Compose masthead. The title stays put across starting points; the
/// line beneath it and the artwork follow the draft.
private struct ComposeIntroduction: View {
    @Environment(SettingsViewModel.self) private var settings
    @Environment(GenerationViewModel.self) private var draft

    private var usesAudio: Bool { draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio }

    /// The pressing follows the render: it prints while the take renders, completes when it is saved and lifts its
    /// ink if the render stops.
    private var render: StudioPressing.Render? {
        switch draft.state {
        case .preparing, .generating: .pressing(draft.progress)
        case .completed: .pressed
        case .failed: .stopped
        case .idle: nil
        }
    }

    /// While a take renders the jacket prints that take's sleeve, as Library and the player will show it. A pressed
    /// take keeps its print until the brief moves on.
    private var pressedSleeve: GenerationViewModel.RenderSleeve? {
        guard let sleeve = draft.renderSleeve else { return nil }
        if draft.state.isBusy { return sleeve }
        guard let take = draft.lastTrack, !take.isDeleted, take.modelContext != nil, take.title == sleeve.title,
              draft.prompt == take.prompt, draft.tags == sleeve.tags else { return nil }
        return sleeve
    }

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
                StudioPressing(mode: draft.mode, tags: pressedSleeve?.tags ?? draft.tags, title: pressedSleeve?.title,
                               expanded: settings.advancedStudio, render: render)
            }
        }
    }
}
