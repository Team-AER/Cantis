import SwiftUI

/// Each editor request has its own brief so it can use the same renderer without overwriting the studio draft.
@MainActor
struct MixGenerationDraft: Identifiable {
    let id = UUID()
    let mixID: UUID
    let source: MixTrack?
    let isRedraw: Bool
    let generation: GenerationViewModel

    init(mixID: UUID, source: MixTrack?, redraw: Bool, engine: NativeInferenceEngine, settings: SettingsViewModel) {
        self.mixID = mixID
        self.source = source
        isRedraw = source != nil && redraw
        generation = GenerationViewModel(engine: engine)
        generation.applySamplingDefaults(from: settings)
        generation.mode = isRedraw ? .repaint : (source == nil ? .text2music : .cover)
    }
}

struct MixGenerationSheet: View {
    let request: MixGenerationDraft
    let editor: MusicEditorViewModel
    let didGenerate: (GeneratedTrack, InstrumentLayer?) -> Void

    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.dismiss) private var dismiss
    @State private var showSetup = false
    @State private var ready = false
    @State private var preparationError: String?
    @State private var lyricsExpanded = false

    private var sourceURL: URL {
        TemporaryWork.file("clip-\(request.id).caf")
    }

    var body: some View {
        @Bindable var draft = request.generation
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                HStack {
                    Text(request.isRedraw ? "Redraw as a new track" : (request.source == nil ? "Generate a track" : "Reimagine a track"))
                        .font(.title.weight(.medium)).accessibilityAddTraits(.isHeader)
                    Spacer()
                    Button("Close") { dismiss() }
                        .keyboardShortcut(.cancelAction)
                        .disabled(draft.state.isBusy)
                }
                if let source = request.source {
                    Text(request.isRedraw
                         ? "Redraw uses the trimmed audio from “\(source.name)”. The new track starts at \(PlayerTime.string(source.offset)) alongside the original."
                         : "A new take of “\(source.name)” will start at \(PlayerTime.string(source.offset)) in your mix.")
                        .lineLimit(3).foregroundStyle(.secondary)
                } else {
                    Text("Your new recording will appear on its own track in the mix.")
                        .foregroundStyle(.secondary)
                }
                if draft.mode != .instrumentLayer, let sound = engine.draftSound {
                    let named = [sound.name, sound.version(for: engine.currentVariant)?.name].compactMap(\.self).joined(separator: " · ")
                    Label(named, systemImage: "opticaldisc")
                        .font(.callout).accessibilityLabel("Personal sound: \(named)")
                }
                if let preparationError {
                    Label(preparationError, systemImage: "exclamationmark.circle")
                } else if ready {
                    if request.isRedraw { redrawOptions.disabled(draft.state.isBusy) }
                    CompositionBrief(action: StudioAction(draft: draft, engine: engine, settings: settings),
                                     redraw: request.isRedraw) { showSetup = true }
                    if draft.state.isBusy {
                        ProgressView(value: draft.progress) { Text(draft.progressMessage) }
                            .progressViewStyle(.linear).accessibilityIdentifier("mix-generation-progress")
                    } else if case let .failed(message) = draft.state {
                        Label(message, systemImage: "exclamationmark.circle").textSelection(.enabled)
                    } else if let hint = draft.missingInput, !draft.prompt.isEmpty {
                        Text(hint).font(.callout).foregroundStyle(.secondary)
                    }
                    DisclosureGroup("Add lyrics", isExpanded: $lyricsExpanded) {
                        LyricEditorView(lyrics: $draft.lyrics)
                    }
                    if settings.advancedStudio { ParameterControlsView() }
                } else {
                    ProgressView("Preparing the selected audio…")
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading).padding(24)
        }
        .frame(width: 580, height: 470)
        .background(StudioPalette.backdrop)
        .environment(request.generation)
        .interactiveDismissDisabled(draft.state.isBusy)
        .sheet(isPresented: $showSetup) {
            if draft.mode == .instrumentLayer {
                ModelDownloadSheet(variant: .base, setupOnly: true)
            } else {
                ModelDownloadSheet(variant: settings.ditVariant, customModel: engine.activeCustomModel)
            }
        }
        .task {
            do {
                if let source = request.source {
                    if request.isRedraw && !(0.2...600).contains(source.duration) {
                        preparationError = "Choose a clip between 0.2 seconds and ten minutes long."
                        return
                    }
                    try await Self.prepare(source, in: request.mixID, using: editor.store, to: sourceURL)
                    try Task.checkCancellation()
                    draft.sourceAudioURL = sourceURL
                    if request.isRedraw, let duration = draft.sourceDuration {
                        draft.repaintRanges = [RepaintRange(start: 0, end: duration)]
                    }
                }
                ready = true
            } catch is CancellationError {
                try? FileManager.default.removeItem(at: sourceURL)
            } catch {
                preparationError = error.localizedDescription
            }
        }
        .onChange(of: settings.ditVariant) { _, _ in
            draft.applySamplingDefaults(from: settings)
        }
        .onChange(of: draft.lastTrack?.id) { _, id in
            if id != nil, let result = draft.lastTrack { didGenerate(result, draft.instrumentLayer) }
        }
        .onDisappear {
            if draft.state.isBusy && draft.lastTrack == nil { draft.cancel() }
            try? FileManager.default.removeItem(at: sourceURL)
        }
    }

    private var redrawOptions: some View {
        let draft = request.generation
        return VStack(alignment: .leading, spacing: 6) {
            Picker("Add to Mix", selection: Binding(get: { draft.instrumentLayer }, set: { layer in
                draft.instrumentLayer = layer
                draft.mode = layer == nil ? .repaint : .instrumentLayer
                draft.applySamplingDefaults(from: settings)
            })) {
                Text("Whole take").tag(nil as InstrumentLayer?)
                ForEach(InstrumentLayer.allCases) { layer in
                    Text(layer.title).tag(Optional(layer))
                }
            }
            .fixedSize().accessibilityIdentifier("redraw-output")
            Text(draft.instrumentLayer.map { "Generate a separate \($0.rawValue) track using the original clip as context. Uses the Exploratory model." }
                 ?? "Keep the full redraw as a separate take.")
                .font(.callout).foregroundStyle(.secondary)
        }
    }

    @concurrent private static func prepare(_ source: MixTrack, in session: UUID, using store: MixSessionStore, to url: URL) async throws {
        try store.renderClip(source, in: session, to: url)
    }
}
