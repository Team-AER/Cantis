import SwiftData
import SwiftUI

/// One position in the toolbar follows the musician from installation through rendering.
enum StudioAction: Equatable {
    case setup, selectModel, installPack, requiresCoreAI, retryLoad, generate, cancel, loading
    case downloadProgress(Double)

    @MainActor
    init(draft: GenerationViewModel, engine: NativeInferenceEngine, settings: SettingsViewModel) {
        #if DEBUG
        if DemoRender.isEnabled { self = draft.state.isBusy ? .cancel : .generate; return }
        #endif
        if !MusicRenderer.isAvailable { self = .requiresCoreAI; return }
        if draft.mode == .instrumentLayer {
            if draft.state.isBusy { self = .cancel }
            else if engine.activeDownloadVariant == .base { self = .downloadProgress(engine.downloadProgress) }
            else if !engine.isDownloaded(.base) { self = .setup }
            else if !engine.hasCoreAIPack(for: .base) { self = .installPack }
            else { self = .generate }
            return
        }
        if !draft.state.isBusy, engine.currentVariant == .flash, draft.mode != .text2music { self = .selectModel; return }
        if !draft.state.isBusy, engine.currentVariant == .flash, engine.weightsExist, settings.needsFlashAgreement {
            self = .setup
            return
        }
        if !draft.state.isBusy, engine.selectedCustomModelMissing { self = .selectModel; return }
        if !draft.state.isBusy, engine.weightsExist, engine.needsCoreAIPack, !engine.modelState.isLoading {
            self = .installPack
            return
        }
        let base = engine.activeCustomModel?.baseVariant ?? settings.ditVariant
        if !draft.state.isBusy, engine.activeDownloadVariant == .turbo,
           (engine.activeCustomModel != nil || !base.canDownloadInApp), base.requiresTurboBase, !engine.modelState.isReady {
            self = .downloadProgress(engine.downloadProgress)
            return
        }
        self.init(model: engine.modelState, generating: draft.state.isBusy, canReload: engine.weightsExist)
    }

    init(model: ModelState, generating: Bool, canReload: @autoclosure () -> Bool) {
        if generating {
            self = .cancel
            return
        }
        switch model {
        case .notDownloaded: self = .setup
        case .error: self = canReload() ? .retryLoad : .setup
        case .downloaded, .ready: self = .generate
        case .loading: self = .loading
        case .downloading(let progress): self = .downloadProgress(progress)
        }
    }
}

struct StudioToolbarAction: View {
    let action: StudioAction
    var generateTitle = "Generate"
    let showSetup: () -> Void
    @State private var choosingModel = false
    /// Remaining download for the selected model, measured once per setup state
    /// instead of on every redraw.
    @State private var downloadSize: String?
    @Environment(GenerationViewModel.self) private var generation
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.modelContext) private var context

    var body: some View {
        switch action {
        case .selectModel:
            Button("Choose a music model…") { choosingModel = true }
                .help(engine.currentVariant == .flash ? "Flash starts with words. Choose another model for clips." : "Your selected custom model is unavailable")
                .popover(isPresented: $choosingModel) {
                    MusicModelPicker().padding(16).frame(width: 320)
                }
        case .installPack:
            CoreAIPackSetupAction(variant: generation.mode == .instrumentLayer ? .base : nil, compact: true)
        case .requiresCoreAI:
            Label("Requires macOS 27", systemImage: "info.circle")
                .font(.callout)
                .help("Generation uses Core AI on macOS 27 or later. You can still play tracks and train sounds on this Mac.")
        case .setup:
            Button(action: showSetup) {
                Label(setupTitle, systemImage: "arrow.down.circle")
            }
            .labelStyle(.titleAndIcon)
            .help("Review the music model and download size")
            .accessibilityIdentifier("model-setup-button")
            .task(id: SetupForecastKey(variant: settings.ditVariant, model: engine.modelState,
                                       downloading: engine.activeDownloadID)) {
                let request = ModelDownloadRequest(variant: settings.ditVariant, customModel: nil, engine: engine)
                downloadSize = request.canDownloadTarget && request.remainingBytes > 0 ? request.downloadSize : nil
            }
        case .generate:
            Button {
                generation.generate(in: context)
            } label: {
                Label(generateTitle, systemImage: "waveform.badge.plus")
            }
            .labelStyle(.titleAndIcon)
            .disabled(engine.isGenerating || generation.missingInput != nil ||
                      (generation.mode == .instrumentLayer && !engine.canBeginModelOperation))
            .help(generation.missingInput ?? "Generate a track from this draft")
            .keyboardShortcut("g", modifiers: .command)
            .accessibilityIdentifier("generate-cancel-button")
        case .cancel:
            Button {
                generation.cancel()
            } label: {
                Label("Cancel", systemImage: "stop.fill")
            }
            .labelStyle(.titleAndIcon)
            .keyboardShortcut("g", modifiers: .command)
            .help("Cancel this generation")
            .accessibilityIdentifier("generate-cancel-button")
        case .retryLoad:
            Button {
                Task { await engine.loadModels() }
            } label: {
                Label("Reload model", systemImage: "arrow.clockwise")
            }
            .labelStyle(.titleAndIcon)
        case .downloadProgress(let progress):
            HStack(spacing: 8) {
                ProgressView(value: progress).progressViewStyle(.linear).frame(width: 54)
                    .accessibilityHidden(true)
                Text("Downloading \(progress.formatted(.percent.precision(.fractionLength(0))))")
                    .font(.callout.monospacedDigit())
            }
            .accessibilityElement(children: .combine)
        case .loading:
            HStack(spacing: 8) {
                ProgressView().controlSize(.small)
                Text("Loading model…").font(.callout)
            }
            .accessibilityElement(children: .combine)
        }
    }

    /// The first-run action names what it fetches and how much, using the
    /// same forecast as the download sheet.
    private var setupTitle: String {
        if generation.mode == .instrumentLayer { return "Set up the Exploratory model…" }
        if engine.currentVariant == .flash && engine.weightsExist && settings.needsFlashAgreement { return "Review Flash terms…" }
        guard engine.activeCustomModel == nil else { return "Set up model…" }
        return downloadSize.map { "Download model · " + $0 } ?? "Download model…"
    }
}

private struct SetupForecastKey: Equatable {
    let variant: DiTVariant
    let model: ModelState
    let downloading: ModelID?
}
