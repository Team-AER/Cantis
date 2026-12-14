import SwiftUI

struct ModelDownloadSheet: View {
    let variant: DiTVariant
    var customModel: CustomModel? = nil
    var setupOnly = false
    /// Settings is already showing the model list, so the sheet doesn't offer to open it.
    var presentedInSettings = false

    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.openSettings) private var openSettings
    @AppStorage(SettingsPane.storageKey) private var settingsPane = SettingsPane.general
    @Environment(\.dismiss) private var dismiss
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var showDetails = false
    @State private var requested = false
    @State private var failure: String?

    private var request: ModelDownloadRequest {
        ModelDownloadRequest(variant: variant, customModel: customModel, engine: engine)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 18) {
            Text(customModel?.displayName ?? variant.plainName)
                .font(.system(size: 29, weight: .medium, design: .serif).italic())
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)

            Text(purpose)
                .font(.body).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if request.remainingBytes > 0, request.downloadingName == nil {
                HStack {
                    Text(customModel?.isHFManaged == true ? "Estimated download" : "Download size")
                    Spacer()
                    Text(request.downloadSize).font(.headline.monospacedDigit())
                }
                .padding(.vertical, 11)
                .overlay(alignment: .top) { Divider() }
                .overlay(alignment: .bottom) { Divider() }
            }

            if !request.installed {
                if let downloadingName = request.downloadingName {
                    VStack(alignment: .leading, spacing: 6) {
                        ProgressView(value: engine.packStage == .checking ? nil : engine.downloadProgress)
                        HStack {
                            Text(request.progressTitle ?? "Downloading " + downloadingName)
                            Spacer()
                            Text(engine.downloadProgress, format: .percent.precision(.fractionLength(0)))
                        }
                        .font(.caption.monospacedDigit())
                    }
                } else if engine.activeDownloadID != nil {
                    Text("Another model is downloading. You can start this one when it finishes.")
                        .font(.callout).foregroundStyle(.secondary)
                }
                if let failure {
                    Label(failure, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(StudioPalette.pink).font(.callout)
                }
            }

            if variant == .flash {
                FlashTerms()
            }
            DisclosureGroup("Model details", isExpanded: $showDetails) {
                details
                    .padding(.top, 8)
                    .textSelection(.enabled)
            }

            HStack {
                Button("Close") { dismiss() }
                    .keyboardShortcut(.cancelAction)
                Spacer()
                if variant == .flash && settings.needsFlashAgreement {
                    FlashAgreementButton().buttonStyle(.borderedProminent)
                } else if request.installed, MusicRenderer.isAvailable {
                    if (setupOnly || selected), !hasPack, packOffer != .unavailable {
                        if customModel == nil {
                            CoreAIPackDownloadButton(variant: variant).buttonStyle(.borderedProminent)
                        } else {
                            CoreAIPackFolderButton(replacing: false, explains: false)
                        }
                    } else if setupOnly || selected {
                        Button("Done") { dismiss() }.keyboardShortcut(.defaultAction)
                    } else {
                        Button("Use " + request.theName) {
                            _ = settings.selectModel(request.base, customModelID: customModel?.id, engine: engine)
                        }
                        .disabled(!engine.canBeginModelOperation)
                    }
                } else if !request.installed, engine.activeDownloadID != request.targetID {
                    if !request.packages.isEmpty {
                        Button(action: download) {
                            if request.needsTurbo && !request.canDownloadTarget {
                                Text("Download prerequisite")
                            } else {
                                Text(request.remainingBytes == 0 ? "Finish setup" : "Download")
                            }
                        }
                        .buttonStyle(.borderedProminent)
                        // No Return shortcut: a stray key press must never start a multi-gigabyte download.
                        .disabled(requested || !engine.canBeginModelOperation)
                    } else if request.local && presentedInSettings {
                        Button("Done") { dismiss() }
                            .keyboardShortcut(.defaultAction)
                    } else if request.local {
                        Button("Open model settings") {
                            settingsPane = .models
                            dismiss()
                            openSettings()
                        }
                        .buttonStyle(.borderedProminent)
                    }
                }
            }
            .padding(.top, 4)
        }
        .padding(26)
        .frame(width: 430)
        .background(StudioPalette.panel)
        .preferredColorScheme(.dark)
        .tint(StudioPalette.cobalt)
        .onAppear { showDetails = settings.advancedStudio }
        .animation(reduceMotion ? nil : StudioMotion.quick, value: showDetails)
    }

    private var selected: Bool {
        settings.ditVariant == request.base && settings.activeCustomModelID == customModel?.id
    }

    private var hasPack: Bool {
        if variant == .flash { return true }
        if selected { return engine.hasCoreAIPack }
        return customModel.map(engine.hasCoreAIPack(for:)) ?? engine.hasCoreAIPack(for: variant)
    }

    private var packOffer: NativeInferenceEngine.CoreAIPackOffer {
        customModel == nil ? engine.packOffer(for: variant) : .none
    }

    /// The pack's part of the story, after the model's own description.
    private var packNote: String {
        guard MusicRenderer.isAvailable, !hasPack else { return "" }
        if customModel != nil { return " " + CoreAIPackFolderButton.explanation }
        switch packOffer {
        case .download: return " The download includes its Core AI pack, so it’s ready to make music."
        case .unavailable: return " " + CoreAIPackDownloadError.notPublished(variant).localizedDescription
        case .none, .update, .repair: return ""
        }
    }

    private var purpose: String {
        if request.installed {
            if !MusicRenderer.isAvailable { return "The model files are on this Mac. Music generation needs macOS 27 and Core AI." }
            if hasPack {
                let subject = customModel?.displayName ?? "The " + variant.modelName
                return selected ? subject + " is set up for generation on this Mac." : subject + " is installed and ready to select."
            }
            guard selected || setupOnly else { return "The model files are here. Choose this model to check its generation setup." }
            if customModel != nil { return "The model files are here. " + CoreAIPackFolderButton.explanation }
            if packOffer == .unavailable { return "The model files are here. " + CoreAIPackDownloadError.notPublished(variant).localizedDescription }
            return "The model files are here. Download its Core AI pack to make music."
        }
        if request.local {
            if request.needsTurbo { return "This local model uses audio files from the Fast model. Download the Fast model to restore them, then check your model folder." }
            return "Cantis can’t find all the files for this local model. Restore its folder, or add the model again in Settings."
        }
        if !request.base.canDownloadInApp {
            return "Convert this model on your Mac with the command in Model details. The conversion uses the Fast model’s shared files."
        }
        if request.remainingBytes == 0 { return "The model files are on this Mac. Finish setup to connect them." + packNote }
        let description = customModel == nil ? variant.summary : "A custom model based on the " + request.base.modelName + "."
        if request.needsTurbo { return description + " This download includes shared files and the Fast model." + packNote }
        if request.includesSharedFiles { return description + " Includes shared audio and text files." + packNote }
        return description + packNote
    }

    @ViewBuilder
    private var details: some View {
        VStack(alignment: .leading, spacing: 7) {
            Text(request.base.technicalDescription)
                .font(.caption)
            if request.local || request.installed {
                let path = customModel?.localDirectory ?? engine.mlxModelDirectory(for: variant)
                Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([path]) }
                    .font(.caption)
            }
            if !request.local, !request.base.canDownloadInApp, !request.installed {
                Text("python tools/convert_weights.py --variant \(request.base.rawValue)")
                    .font(.caption.monospaced())
            }
            if !request.packages.isEmpty, customModel?.isHFManaged != true {
                LabeledContent("Bytes to download", value: request.remainingBytes.formatted())
                    .font(.caption.monospacedDigit())
            }
            if request.packBytes > 0 {
                LabeledContent("Core AI pack", value: ByteCountFormatter.string(fromByteCount: request.packBytes, countStyle: .decimal))
                    .font(.caption.monospacedDigit())
            }
            let sources = Dictionary(grouping: request.remainingFiles, by: \.repoID)
            ForEach(sources.keys.sorted(), id: \.self) { source in
                let entries = sources[source] ?? []
                let label = source == ModelManagerService.mlxRepoID ? DiTVariant.turbo.modelName : request.name
                Text(label).font(.caption.weight(.medium))
                    .padding(.top, 3)
                ForEach(["dit", "vae", "text", "lm-mlx-4bit", "decoder"], id: \.self) { directory in
                    let bytes = entries.filter { $0.path.hasPrefix(directory + "/") }.reduce(Int64(0)) { $0 + $1.bytes }
                    if bytes > 0 {
                        let label = switch directory {
                        case "dit": "Music generator"
                        case "vae": "Audio encoder and decoder"
                        case "lm-mlx-4bit": "Language model"
                        case "decoder": "Audio decoder"
                        default: "Text encoder"
                        }
                        LabeledContent(label, value: ByteCountFormatter.string(fromByteCount: bytes, countStyle: .decimal))
                            .font(.caption.monospacedDigit())
                    }
                }
            }
        }
        .foregroundStyle(.secondary)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // One explicit confirmation covers the packages and total shown above.
    // The download continues if the sheet is closed between the two stages.
    private func download() {
        guard !requested, engine.canBeginModelOperation else { return }
        requested = true
        failure = nil
        Task { @MainActor in
            defer { requested = false }
            do { try await request.download() }
            catch { failure = error.localizedDescription }
        }
    }
}
