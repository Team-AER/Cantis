import SwiftUI

/// The Models pane's first card: the selected music model, what it needs before
/// it can make music, and the one action that moves setup forward.
struct ModelSetupCard: View {
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SettingsViewModel.self) private var settings
    @State private var requested = false
    @State private var failure: String?
    @State private var freeBytes: Int64?
    @State private var reviewing = false

    private var request: ModelDownloadRequest {
        ModelDownloadRequest(variant: settings.ditVariant, customModel: engine.activeCustomModel, engine: engine)
    }

    private enum Stage { case unsupported, setup, ready, review }

    private var stage: Stage {
        let request = request
        if !MusicRenderer.isAvailable { return .unsupported }
        if engine.selectedCustomModelMissing { return .review }
        if request.installed { return engine.needsCoreAIPack ? .setup : .ready }
        if request.downloadingName != nil || !request.packages.isEmpty { return .setup }
        return .review
    }

    var body: some View {
        let stage = stage
        VStack(alignment: .leading, spacing: 16) {
            title
            Text(summary(for: stage))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let engineError {
                Label(engineError, systemImage: "exclamationmark.triangle")
                    .font(.callout)
                    .foregroundStyle(StudioPalette.pink)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
            }
            switch stage {
            case .unsupported:
                Divider()
                ModelSetupWithoutModel()
            case .setup:
                storage
                Divider()
                steps
                action
                Divider()
                ModelSetupWithoutModel()
            case .ready:
                if request.base == .flash { flashInfo }
                if request.base == .flash && settings.needsFlashAgreement {
                    FlashAgreementButton().buttonStyle(.studioPrimary)
                } else {
                    readyStatus
                }
            case .review:
                Button("Review setup…") { reviewing = true }
                    .buttonStyle(.studioSecondary)
                    .disabled(!engine.canBeginModelOperation)
            }
        }
        .padding(20)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 12))
        .overlay {
            RoundedRectangle(cornerRadius: 12)
                .strokeBorder(stage == .setup ? StudioPalette.ink.opacity(0.6) : StudioPalette.rule)
                .allowsHitTesting(false)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Music model setup")
        .task(id: engine.activeDownloadID) { freeBytes = Self.freeBytes() }
        .sheet(isPresented: $reviewing) {
            ModelDownloadSheet(variant: settings.ditVariant, customModel: engine.activeCustomModel, presentedInSettings: true)
        }
    }

    /// The engine's last failure for the selected model, shown whatever the stage.
    private var engineError: String? {
        if case .error(let message) = engine.modelState { return message }
        return nil
    }

    // MARK: - Parts

    private var title: some View {
        Text(engine.activeCustomModel?.displayName ?? settings.ditVariant.modelName)
            .font(.system(.title2, design: .default, weight: .semibold))
            .foregroundStyle(.white)
            .accessibilityAddTraits(.isHeader)
    }

    private func summary(for stage: Stage) -> String {
        switch stage {
        case .unsupported:
            "Making new music needs macOS 27 with Core AI. Everything else in Cantis works on this Mac now."
        case .setup, .ready:
            engine.activeCustomModel.map { "A custom model based on the " + $0.baseVariant.modelName + "." }
                ?? settings.ditVariant.summary
        case .review:
            engine.selectedCustomModelMissing
                ? "Your selected custom model is unavailable. Choose another model below, or add it again."
                : "This model needs files Cantis can’t download for you. Review its setup for the next step."
        }
    }

    @ViewBuilder private var storage: some View {
        let request = request
        if !request.installed, request.remainingBytes > 0 {
            let free = freeBytes
            VStack(alignment: .leading, spacing: 4) {
                Text(free.map { request.downloadSize + " download · " + Self.size($0) + " free on this Mac" }
                     ?? request.downloadSize + " download")
                    .font(.callout.monospacedDigit())
                if let free, free < request.remainingBytes {
                    Label("Free up about " + Self.size(request.remainingBytes - free) + " before downloading.",
                          systemImage: "exclamationmark.triangle")
                        .font(.callout)
                        .foregroundStyle(StudioPalette.pink)
                }
            }
        }
    }

    private var flashInfo: some View {
        VStack(alignment: .leading, spacing: 4) {
            FlashTerms()
            FlashModelCredit()
        }
    }

    private var steps: some View {
        let request = request
        let modelBytes = request.remainingBytes - request.packBytes
        let size = (request.customModel?.isHFManaged == true ? "About " : "") + Self.size(modelBytes)
        return VStack(alignment: .leading, spacing: 14) {
            ModelSetupStep(number: 1, title: "Download the model",
                           detail: modelBytes > 0 && !request.installed
                               ? size + " from Hugging Face."
                               : "The model files are on this Mac.",
                           done: modelBytes == 0 && engine.weightsExist)
            if request.base != .flash {
                ModelSetupStep(number: 2, title: request.customModel == nil ? "Download its Core AI pack" : "Add its Core AI pack",
                               detail: packStepDetail(request),
                               done: request.installed && engine.hasCoreAIPack)
            }
            ModelSetupStep(number: request.base == .flash ? 2 : 3, title: "Compose",
                           detail: "Write a brief and choose Generate. Music is made on this Mac, offline.",
                           done: false)
        }
    }

    private func packStepDetail(_ request: ModelDownloadRequest) -> String {
        if request.customModel != nil { return CoreAIPackFolderButton.explanation }
        switch engine.packOffer(for: request.variant) {
        case .unavailable:
            return CoreAIPackDownloadError.notPublished(request.variant).localizedDescription
        case .download(let bytes) where !request.installed:
            return Self.size(bytes) + ", downloaded with the model. It lets Cantis make music on this Mac."
        case .download(let bytes) where bytes > 0:
            return Self.size(bytes) + " from Hugging Face. It lets Cantis make music on this Mac."
        case .download:
            return "Its files are here. Finish setting it up to make music on this Mac."
        case .none, .update, .repair:
            return "It lets Cantis make music on this Mac."
        }
    }

    @ViewBuilder private var action: some View {
        let request = request
        VStack(alignment: .leading, spacing: 8) {
            if request.base == .flash { flashInfo }
            if request.installed {
                CoreAIPackSetupAction()
                    .buttonStyle(.studioPrimary)
            } else if let name = request.downloadingName {
                let percent = engine.downloadProgress.formatted(.percent.precision(.fractionLength(0)))
                VStack(alignment: .leading, spacing: 6) {
                    let title = request.progressTitle ?? "Downloading " + name
                    ProgressView(value: engine.packStage == .checking ? nil : engine.downloadProgress)
                        .progressViewStyle(.linear)
                        .tint(StudioPalette.ink)
                        .accessibilityLabel(title)
                        .accessibilityValue(percent)
                    HStack {
                        Text(title)
                        Spacer()
                        Text(percent)
                    }
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                }
            } else if engine.activeDownloadID != nil {
                Text("Another model is downloading. You can start this one when it finishes.")
                    .font(.callout).foregroundStyle(.secondary)
            } else if request.base == .flash && settings.needsFlashAgreement {
                FlashAgreementButton().buttonStyle(.studioPrimary)
            } else {
                Button(request.remainingBytes == 0 ? "Finish setup" : "Download model",
                       systemImage: "arrow.down.circle", action: download)
                    .buttonStyle(.studioPrimary)
                    .disabled(requested || !engine.canBeginModelOperation)
                    .accessibilityHint(request.remainingBytes == 0 ? "Connects the files already on this Mac"
                                       : "Downloads " + request.downloadSize)
                    .accessibilityIdentifier("settings-download-model")
            }
            if let failure, failure != engineError {
                Label(failure, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(StudioPalette.pink)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder private var readyStatus: some View {
        VStack(alignment: .leading, spacing: 10) {
            switch engine.modelState {
            case .loading:
                Label { Text("Loading into memory…") } icon: { ProgressView().controlSize(.small) }
            case .error:
                Button("Retry loading") { Task { await engine.loadModels() } }
                    .buttonStyle(.studioPrimary)
            case .ready:
                Label("Loaded and ready to generate", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(StudioPalette.ink)
            default:
                Label("Installed. Cantis loads it when you generate.", systemImage: "checkmark.circle.fill")
                    .foregroundStyle(StudioPalette.ink)
            }
            if AppConstants.isLowMemoryMachine {
                Label("This Mac has 16 GB or less, so Cantis uses less memory while generating.", systemImage: "memorychip")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if engine.activeCustomModel != nil {
                CoreAIPackFolderButton(replacing: true)
                    .buttonStyle(.studioSecondary)
            } else if engine.packOffer(for: settings.ditVariant).bytes != nil || engine.activeDownloadVariant == settings.ditVariant {
                // A newer pack, or a fresh copy when this one won't load, so Retry loading is never the only way on.
                CoreAIPackDownloadButton(variant: settings.ditVariant)
                    .buttonStyle(.studioSecondary)
            }
        }
        .font(.callout)
    }

    // MARK: - Actions

    // The card shows the total before the button, so one press confirms it.
    private func download() {
        guard !requested, engine.canBeginModelOperation else { return }
        requested = true
        failure = nil
        let request = request
        Task { @MainActor in
            defer { requested = false; freeBytes = Self.freeBytes() }
            do { try await request.download() }
            catch { failure = error.localizedDescription }
        }
    }

    private static func freeBytes() -> Int64? {
        let values = try? FileUtilities.appSupportDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }

    private static func size(_ bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .decimal)
    }
}

/// One numbered setup step. VoiceOver reads the number, title, detail and whether it is done.
private struct ModelSetupStep: View {
    let number: Int
    let title: String
    let detail: String
    let done: Bool

    private let total = 3

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            ZStack {
                if done {
                    Circle().fill(StudioPalette.ink)
                    Image(systemName: "checkmark").font(.caption.weight(.bold)).foregroundStyle(.black)
                } else {
                    Circle().strokeBorder(StudioPalette.ink, lineWidth: 1.2)
                    Text(number, format: .number).font(.callout.weight(.semibold).monospacedDigit())
                }
            }
            .foregroundStyle(.white)
            .frame(width: 24, height: 24)
            .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 4 }
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.headline)
                Text(detail)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .opacity(done ? 0.7 : 1)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Step \(number) of \(total). \(title)")
        .accessibilityValue(done ? "Done. " + detail : detail)
    }
}

/// What works on this Mac before any music model is installed.
private struct ModelSetupWithoutModel: View {
    var body: some View {
        Text("Playback, the Library and Mix work without a model.")
            .font(.callout)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }
}
