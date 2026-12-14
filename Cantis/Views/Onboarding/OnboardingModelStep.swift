import SwiftUI

/// The tour owns its navigation. The engine owns setup, so listening and editing
/// can continue after the visitor turns the page or leaves the sheet.
struct OnboardingModelStep: View {
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.openSettings) private var openSettings
    @AppStorage(SettingsPane.storageKey) private var settingsPane = SettingsPane.general
    @State private var requested = false
    @State private var failure: String?

    private var request: ModelDownloadRequest {
        .init(variant: settings.ditVariant, customModel: engine.activeCustomModel, engine: engine)
    }

    var body: some View {
        Group {
            if !MusicRenderer.isAvailable {
                row("The editor is ready", "Music generation needs macOS 27 and Core AI.", icon: "waveform") { EmptyView() }
            } else if engine.selectedCustomModelMissing {
                row("Choose a music model", "Your selected custom model is unavailable.", icon: "waveform") {
                    Button("Model settings", action: openModelSettings)
                }
            } else if let name = request.downloadingName {
                let percent = engine.downloadProgress.formatted(.percent.precision(.fractionLength(0)))
                VStack(alignment: .leading, spacing: 8) {
                    row("Downloading " + name, "You can keep editing while it downloads.", icon: "arrow.down") {
                        Text(percent).font(.callout.monospacedDigit().weight(.medium))
                    }
                    ProgressView(value: engine.downloadProgress)
                        .progressViewStyle(.linear)
                        .accessibilityLabel("Model download")
                        .accessibilityValue(percent)
                }
            } else if engine.modelWork == .installation || engine.modelState == .loading {
                row("Preparing your music model", "You can carry on with the piano.", icon: "cpu") {
                    ProgressView().controlSize(.small)
                }
            } else if request.installed {
                installedContent
            } else if engine.activeDownloadID != nil {
                row("Another model is downloading", "You can set up this model when it finishes.", icon: "arrow.down") { EmptyView() }
            } else if request.base == .flash && settings.needsFlashAgreement {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Flash model · " + request.downloadSize + " download").font(.body.weight(.semibold))
                    HStack(spacing: 10) {
                        FlashTerms()
                        FlashAgreementButton()
                    }
                }
            } else if !request.packages.isEmpty {
                let problem = failure ?? engineError
                let name = request.canDownloadTarget ? request.name : "Shared files and the Fast model"
                let size = (request.customModel?.isHFManaged == true ? "about " : "") + request.downloadSize
                let cached = request.remainingBytes == 0
                let note = cached ? "Your files are here. Finish setup to connect them."
                    : size.prefix(1).uppercased() + size.dropFirst() + " download. You only need it to make new music."
                row(problem == nil ? name : "Download interrupted",
                    problem ?? note, icon: "arrow.down.circle") {
                    Button(problem != nil ? "Retry" : cached ? "Finish setup" : "Download", action: download)
                        .disabled(requested || !engine.canBeginModelOperation)
                        .accessibilityIdentifier("welcome-download-model")
                        .accessibilityHint("Downloads " + size + " for " + name)
                }
            } else {
                row(request.name + " needs setup", "Manage this model’s files in Settings.", icon: "folder") {
                    Button("Model settings", action: openModelSettings)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .buttonStyle(.bordered)
        .controlSize(.regular)
    }

    private func openModelSettings() {
        settingsPane = .models
        engine.isOnboarding = false
        openSettings()
    }

    @ViewBuilder
    private var installedContent: some View {
        if engine.needsCoreAIPack, request.customModel != nil {
            row("Add the pack for " + request.name, CoreAIPackFolderButton.explanation, icon: "shippingbox") {
                CoreAIPackFolderButton(replacing: false, explains: false)
            }
        } else if engine.needsCoreAIPack, engine.packOffer(for: request.variant) == .unavailable {
            row(request.name + " is installed", CoreAIPackDownloadError.notPublished(request.variant).localizedDescription,
                icon: "clock") { EmptyView() }
        } else if engine.needsCoreAIPack {
            row(request.name + " needs its Core AI pack", "Your model files are here. The pack lets Cantis make new music.",
                icon: "shippingbox") {
                CoreAIPackDownloadButton(variant: request.variant, compact: true)
            }
        } else if let message = engineError {
            row("The model needs another try", message, icon: "arrow.clockwise") {
                Button("Try again") { Task { await engine.loadModels() } }
                    .disabled(!engine.canBeginModelOperation)
            }
        } else {
            row(request.name + " is installed", "Ready to generate on this Mac.", icon: "checkmark.circle.fill") { EmptyView() }
        }
    }

    private var engineError: String? {
        if case .error(let message) = engine.modelState { return message }
        return nil
    }

    private func row<Control: View>(_ title: String, _ note: String, icon: String,
                                     @ViewBuilder control: () -> Control) -> some View {
        HStack(spacing: 12) {
            Image(systemName: icon)
                .font(.system(size: 17, weight: .medium))
                .foregroundStyle(.secondary)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                Text(title).font(.body.weight(.semibold))
                Text(note).font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 4)
            control().fixedSize()
        }
    }

    private func download() {
        guard !requested, engine.canBeginModelOperation else { return }
        let download = request
        requested = true
        failure = nil
        Task {
            defer { requested = false }
            do { try await download.download() }
            catch { failure = error.localizedDescription }
        }
    }
}
