import SwiftUI
import UniformTypeIdentifiers

/// The selected model's way to its Core AI pack: a download for built-in models,
/// a folder for custom ones.
struct CoreAIPackSetupAction: View {
    /// A specific built-in model, such as the Exploratory model for an instrument layer. Nil follows the selection.
    var variant: DiTVariant? = nil
    var compact = false
    @Environment(NativeInferenceEngine.self) private var engine

    var body: some View {
        if variant == nil, engine.activeCustomModel != nil {
            CoreAIPackFolderButton(replacing: false, explains: !compact)
        } else {
            CoreAIPackDownloadButton(variant: variant ?? engine.currentVariant, compact: compact)
        }
    }
}

/// Downloads a built-in model's prebuilt pack from Hugging Face, or says plainly that none is published yet.
struct CoreAIPackDownloadButton: View {
    let variant: DiTVariant
    /// Toolbar and row placements keep to one line and move longer notes into the help tag.
    var compact = false
    @Environment(NativeInferenceEngine.self) private var engine

    var body: some View {
        if engine.activeDownloadID == .builtin(variant) {
            progress
        } else {
            switch engine.packOffer(for: variant) {
            case .download(let bytes):
                offer(bytes: bytes)
            case .unavailable:
                let message = CoreAIPackDownloadError.notPublished(variant).localizedDescription
                if compact {
                    Label("Core AI pack not available yet", systemImage: "clock")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .help(message)
                        .accessibilityLabel(message)
                } else {
                    Text(message)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            case .none:
                EmptyView()
            }
        }
    }

    @ViewBuilder private func offer(bytes: Int64) -> some View {
        let size = ByteCountFormatter.string(fromByteCount: bytes, countStyle: .decimal)
        let failure = engine.packFailures[variant]
        VStack(alignment: .leading, spacing: 6) {
            Button {
                Task { await engine.downloadCoreAIPack(for: variant) }
            } label: {
                Label("Download Core AI pack · " + size, systemImage: "arrow.down.circle")
            }
            .labelStyle(.titleAndIcon)
            .disabled(!engine.canBeginModelOperation)
            .help(failure ?? "Downloads the pack the " + variant.modelName + " needs to make music on this Mac")
            .accessibilityHint("Downloads " + size)
            if let failure, !compact {
                Label(failure, systemImage: "exclamationmark.triangle")
                    .font(.callout)
                    .foregroundStyle(StudioPalette.pink)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var progress: some View {
        let checking = engine.packStage == .checking
        let percent = engine.downloadProgress.formatted(.percent.precision(.fractionLength(0)))
        let title = checking ? "Checking the Core AI pack…"
            : engine.packStage == nil ? "Downloading the " + variant.modelName : "Downloading the Core AI pack"
        return HStack(spacing: 8) {
            ProgressView(value: checking ? nil : engine.downloadProgress)
                .progressViewStyle(.linear)
                .frame(width: compact ? 60 : 90)
            Text(checking ? title : title + " · " + percent)
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(1)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityValue(checking ? "" : percent)
    }
}

/// Custom checkpoints have no hosted pack. This adds one the musician built for that checkpoint.
struct CoreAIPackFolderButton: View {
    let replacing: Bool
    /// Adds the one-line reason beneath the button where there's room.
    var explains = true
    @Environment(NativeInferenceEngine.self) private var engine
    @State private var choosingPack = false
    @State private var errorMessage: String?

    static let explanation = "Custom models have no pack to download, so choose one you built for this model."

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button {
                choosingPack = true
            } label: {
                if engine.modelWork == .installation {
                    Label("Checking the pack…", systemImage: "hourglass")
                } else {
                    Label(replacing ? "Choose another pack folder…" : "Choose a pack folder…", systemImage: "folder")
                }
            }
            .labelStyle(.titleAndIcon)
            .disabled(engine.isTraining || engine.isGenerating || engine.modelState.isLoading)
            .help(Self.explanation)
            if explains {
                Text(Self.explanation)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .fileImporter(isPresented: $choosingPack, allowedContentTypes: [.folder]) { result in
            guard case .success(let url) = result else { return }
            Task {
                do { try await engine.installCoreAIPack(from: url) }
                catch { errorMessage = error.localizedDescription }
            }
        }
        .alert("Couldn’t add this pack", isPresented: Binding(
            get: { errorMessage != nil }, set: { if !$0 { errorMessage = nil } }
        )) {
            Button("OK") { errorMessage = nil }
        } message: { Text(errorMessage ?? "") }
    }
}
