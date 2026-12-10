import SwiftData
import SwiftUI

struct GenerationView: View {
    let action: StudioAction
    let showSetup: () -> Void

    @Environment(GenerationViewModel.self) private var viewModel
    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(StudioIntelligence.self) private var intelligence
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var tagText = ""
    /// A saved take has settled into the player, so its status can go.
    @State private var takeSettled = false
    @State private var lyricsExpanded = false

    var body: some View {
        ScrollViewReader { scroller in
            ScrollView {
                fields
            }
            // Writing opens the sheet and brings it into view, so the ink is seen.
            .onChange(of: intelligence.lyricDesk.openRequests) { _, _ in
                let desk = intelligence.lyricDesk
                guard desk.target == nil || desk.serves(viewModel) else { return }
                withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout) { lyricsExpanded = true }
                Task {
                    // Once the sheet has opened.
                    try? await Task.sleep(for: .milliseconds(reduceMotion ? 120 : 320))
                    withAnimation(reduceMotion ? nil : StudioMotion.travel) { scroller.scrollTo("lyric-sheet", anchor: .center) }
                }
            }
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
                DraftSoundCard(sound: sound)
            }
            DraftSoundNotice()
            CompositionBrief(action: action, showSetup: showSetup, status: AnyView(status))
            if let modelError {
                Label(modelError, systemImage: "exclamationmark.circle")
                    .font(.callout).foregroundStyle(.secondary).textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            PresetListView()
            TagEditorView(tags: viewModel.tags, draftTag: $tagText, onAddTag: viewModel.addTag, onRemoveTag: viewModel.removeTag)
            DisclosureGroup(isExpanded: $lyricsExpanded) {
                LyricEditorView(lyrics: $draft.lyrics).padding(.top, 6)
            } label: {
                LyricSheetLabel(expanded: lyricsExpanded)
            }
            .id("lyric-sheet")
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

    /// The render's phase, percentage and bar on the Length row, or a short note when nothing renders. It sits in
    /// the room between the chips and Generate, so a render starting or ending never moves the page below it.
    private var status: some View {
        ZStack(alignment: .leading) {
            StudioRenderStatus(phase: renderPhase, fraction: viewModel.progress,
                               indeterminate: viewModel.progressIsIndeterminate, inline: true)
            note
                .transition(.opacity)
        }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: noteID)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("generation-progress-counter")
        // A saved take's "Take ready" stays only until the pressing settles and the take opens in the player.
        .task(id: viewModel.state) {
            takeSettled = false
            guard viewModel.state == .completed else { return }
            try? await Task.sleep(for: reduceMotion ? .milliseconds(600) : StudioPressing.handoff)
            if !Task.isCancelled { takeSettled = true }
        }
    }

    private var modelError: String? {
        if case .error(let message) = engine.modelState { message } else { nil }
    }

    private var renderPhase: String? {
        guard modelError == nil else { return nil }
        switch viewModel.state {
        case .preparing, .generating: return viewModel.progressMessage
        case .completed: return takeSettled ? nil : "Take ready"
        case .idle, .failed: return nil
        }
    }

    /// Identifies which note shows, so notes cross-fade rather than snap.
    private var noteID: String {
        switch viewModel.state {
        case .failed(let message): return "failed:" + message
        case .idle where engine.modelState.isReady: return "hint:" + (viewModel.missingInput ?? "")
        default: return ""
        }
    }

    @ViewBuilder private var note: some View {
        if modelError == nil, case .failed(let message) = viewModel.state {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Label(message, systemImage: "exclamationmark.circle")
                    .foregroundStyle(StudioPalette.pink)
                    .lineLimit(2)
                    .help(message)
                Spacer(minLength: 0)
                Button("Dismiss") { viewModel.state = .idle }
                    .buttonStyle(.borderless)
                    .foregroundStyle(StudioPalette.ink)
            }
            .font(.caption)
        } else if modelError == nil, viewModel.state == .idle, engine.modelState.isReady, let hint = viewModel.missingInput {
            Label(hint, systemImage: "info.circle").font(.caption).foregroundStyle(.secondary).lineLimit(2)
        }
    }
}

/// The lyric sheet's disclosure label. Folded with no lyrics yet, it also carries the pen, so lyrics can be written
/// without opening the sheet first; writing opens it.
private struct LyricSheetLabel: View {
    let expanded: Bool
    @Environment(GenerationViewModel.self) private var draft
    @Environment(StudioIntelligence.self) private var intelligence
    @Environment(\.undoManager) private var undoManager
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var offersPen: Bool {
        !expanded && draft.lyrics.isEmpty && !intelligence.lyricDesk.isWriting
            && LyricToolState.make(availability: intelligence.lyricAvailability, brief: LyricDesk.brief(for: draft)).canWrite
    }

    var body: some View {
        HStack(spacing: 12) {
            Label(draft.lyrics.isEmpty && !intelligence.lyricDesk.isWriting ? "Add lyrics" : "Your lyrics",
                  systemImage: "text.alignleft")
            Spacer(minLength: 12)
            if offersPen {
                Button {
                    intelligence.lyricDesk.write(for: draft, undoManager: undoManager)
                } label: {
                    Label { Text("Write lyrics") } icon: { LyricPenNib() }
                }
                .buttonStyle(LyricPenButtonStyle())
                .help("Write lyrics from your description, style and length with Apple Intelligence")
                .transition(.opacity)
            }
        }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: offersPen)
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

    /// A pressed take's cover, which cross-develops onto the jacket from its print when it is made with the render.
    private var pressedCover: URL? {
        guard pressedSleeve != nil, !draft.state.isBusy else { return nil }
        return draft.lastTrack?.coverURL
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
                               cover: pressedCover, expanded: settings.advancedStudio, render: render)
            }
        }
    }
}
