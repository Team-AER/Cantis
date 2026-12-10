import SwiftUI
import UniformTypeIdentifiers

struct ModelSettingsView: View {
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(SettingsViewModel.self) private var settings

    @State private var downloadSheetVariant: DiTVariant? = nil
    @State private var pendingDelete: DiTVariant? = nil
    @State private var pendingRedownload: DiTVariant? = nil
    @State private var showAddCustomSheet = false
    @State private var customDownloadModel: CustomModel?
    @State private var pendingCustomDelete: CustomModel? = nil
    @State private var pendingCustomRedownload: CustomModel? = nil
    @State private var sharing = MobileModelSharing()

    var body: some View {
        contentWithSheets
            .modifier(CustomModelDialogs(
                pendingDelete: $pendingCustomDelete,
                pendingRedownload: $pendingCustomRedownload,
                engine: engine,
                deleteMessage: customDeleteMessage(for:)
            ))
            .modifier(VariantModelDialogs(
                pendingDelete: $pendingDelete,
                pendingRedownload: $pendingRedownload,
                engine: engine,
                deleteMessage: deleteMessage(for:),
                redownloadMessage: redownloadMessage(for:)
            ))
    }

    private var contentWithSheets: some View {
        VStack(alignment: .leading, spacing: 16) {
            variantList
            if !engine.customModels.models.isEmpty {
                customList
            }
            pathFooter
        }
        .sheet(isPresented: $showAddCustomSheet) {
            AddCustomModelSheet()
                .environment(engine)
                .environment(settings)
        }
        .sheet(item: $customDownloadModel) { model in
            ModelDownloadSheet(variant: model.baseVariant, customModel: model, presentedInSettings: true)
        }
        .sheet(item: $downloadSheetVariant) { variant in
            ModelDownloadSheet(variant: variant, presentedInSettings: true)
                .environment(engine)
        }
    }

    // MARK: - Variant list

    private var variantList: some View {
        VStack(spacing: 0) {
            let variants = DiTVariant.studioChoices
            ForEach(variants) { variant in
                variantRow(variant)
                if variant.id != variants.last?.id {
                    Divider()
                }
            }
        }
        .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 8))
    }

    private var customList: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Custom models")
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.secondary)
            VStack(spacing: 0) {
                let models = engine.customModels.models
                ForEach(models) { model in
                    customRow(model)
                    if model.id != models.last?.id {
                        Divider()
                    }
                }
            }
            .background(.quaternary.opacity(0.3), in: RoundedRectangle(cornerRadius: 8))
        }
    }

    @ViewBuilder
    private func variantRow(_ variant: DiTVariant) -> some View {
        let downloaded = engine.isDownloaded(variant)
        let isDownloading = engine.activeDownloadVariant == variant
        let isActive = settings.activeCustomModelID == nil
            && settings.ditVariant == variant

        HStack(spacing: 12) {
            // Status dot
            Circle()
                .fill(rowDotColor(downloaded: downloaded, downloading: isDownloading))
                .frame(width: 7, height: 7)

            // Name + description
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(variant.plainName)
                        .font(.body.weight(.medium))
                    if isActive { selectedMark }
                }
                Text(variant.summary + " " + rowSubtitle(variant: variant, downloaded: downloaded, downloading: isDownloading))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Spacer()

            // Size + action button
            if isDownloading {
                downloadingIndicator(variant: variant)
            } else if downloaded {
                downloadedActions(variant: variant)
            } else {
                downloadButton(variant: variant)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .contentShape(Rectangle())
    }

    /// The model new takes use, marked as a menu marks its choice.
    private var selectedMark: some View {
        Image(systemName: "checkmark")
            .font(.caption.weight(.semibold))
            .foregroundStyle(StudioPalette.ink)
            .accessibilityLabel("Selected")
    }

    private func rowDotColor(downloaded: Bool, downloading: Bool) -> Color {
        if downloading  { return StudioPalette.cobalt }
        if downloaded   { return StudioPalette.ink.opacity(0.7) }
        return .gray.opacity(0.4)
    }

    private func rowSubtitle(variant: DiTVariant, downloaded: Bool, downloading: Bool) -> String {
        if downloading {
            let subject = engine.packStage == nil ? "Downloading" : engine.packStage == .checking ? "Checking the Core AI pack" : "Downloading the Core AI pack"
            return subject + " \(Int(engine.downloadProgress * 100))%…"
        }
        if let preparing = sharing.preparing, preparing.variant == variant {
            return "Preparing for iPhone or iPad \(Int(preparing.fraction * 100))%…"
        }
        if downloaded, let failure = sharing.failures[variant] {
            return "Couldn’t share it to iPhone or iPad. " + failure
        }
        if downloaded {
            switch engine.packOffer(for: variant) {
            case .download: return "Downloaded. Core AI pack not downloaded yet."
            case .update: return "Downloaded. A newer Core AI pack is available."
            case .unavailable: return "Downloaded. Its Core AI pack isn’t available to download yet."
            case .repair, .none: return "Downloaded."
            }
        }
        let request = ModelDownloadRequest(variant: variant, customModel: nil, engine: engine)
        return request.remainingBytes == 0 ? "Files ready to connect." : "\(request.downloadSize) to download."
    }

    @ViewBuilder
    private func downloadingIndicator(variant: DiTVariant) -> some View {
        HStack(spacing: 6) {
            ProgressView().controlSize(.mini)
            Text("\(Int(engine.downloadProgress * 100))%")
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private func downloadedActions(variant: DiTVariant) -> some View {
        HStack(spacing: 8) {
            Menu {
                if settings.activeCustomModelID != nil || settings.ditVariant != variant {
                    Button("Use this model") { _ = settings.selectModel(variant, engine: engine) }
                }
                if let title = CoreAIPackDownloadButton.title(for: engine.packOffer(for: variant)) {
                    Button {
                        Task { await engine.downloadCoreAIPack(for: variant) }
                    } label: {
                        Label(title, systemImage: "arrow.down.circle")
                    }
                    .disabled(!engine.canBeginModelOperation)
                }
                if let item = sharing.item(for: variant, engine: engine) {
                    // AirDrop, Messages and the other share destinations; the iPhone or iPad opens it in Cantis.
                    ShareLink(item: item, preview: SharePreview(variant.modelName, image: Image(systemName: "iphone"))) {
                        Label("Share to iPhone or iPad", systemImage: "iphone.and.arrow.forward")
                    }
                    .disabled(sharing.preparing != nil)
                }
                Button {
                    pendingRedownload = variant
                } label: {
                    Label("Redownload", systemImage: "arrow.clockwise")
                }
                Button(role: .destructive) {
                    pendingDelete = variant
                } label: {
                    Label("Delete", systemImage: "trash")
                }
            } label: {
                Image(systemName: "ellipsis.circle")
                    .font(.body)
                    .foregroundStyle(.secondary)
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .help("Manage the \(variant.modelName)")
            .disabled(!engine.canBeginModelOperation)
        }
    }

    @ViewBuilder
    private func downloadButton(variant: DiTVariant) -> some View {
        let request = ModelDownloadRequest(variant: variant, customModel: nil, engine: engine)
        let action = request.remainingBytes == 0 ? "Finish setup" : "Download"
        Button(action + "…") {
            downloadSheetVariant = variant
        }
        .controlSize(.small)
        .disabled(!engine.canBeginModelOperation)
        .accessibilityLabel(action + " the " + variant.modelName)
    }

    // MARK: - Custom row

    @ViewBuilder
    private func customRow(_ model: CustomModel) -> some View {
        let downloaded = engine.isDownloaded(model)
        let isDownloading = engine.activeDownloadCustomID == model.id
        let isActive = settings.activeCustomModelID == model.id

        HStack(spacing: 12) {
            Circle()
                .fill(rowDotColor(downloaded: downloaded, downloading: isDownloading))
                .frame(width: 7, height: 7)

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(model.displayName)
                        .font(.body.weight(.medium))
                    if isActive { selectedMark }
                }
                Text(customRowSubtitle(model: model, downloaded: downloaded, downloading: isDownloading))
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }

            Spacer()

            if isDownloading {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.mini)
                    Text("\(Int(engine.downloadProgress * 100))%")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            } else if downloaded {
                customDownloadedActions(model)
            } else {
                Button {
                    customDownloadModel = model
                } label: {
                    Image(systemName: "arrow.down.circle")
                        .font(.body)
                }
                .buttonStyle(.plain)
                .foregroundStyle(.tint)
                .help(model.isHFManaged ? "Download \(model.displayName)" : "Check model folder")
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 10)
        .contentShape(Rectangle())
    }

    private func customRowSubtitle(model: CustomModel, downloaded: Bool, downloading: Bool) -> String {
        let base = "Based on " + model.baseVariant.plainName
        if downloading {
            return "Downloading \(Int(engine.downloadProgress * 100))%…"
        }
        if downloaded {
            return "\(base) · \(model.sourceDescription)"
        }
        if case .localFolder = model.source {
            return "Folder is missing files · \(model.sourceDescription)"
        }
        return "\(base) · Not downloaded · \(model.sourceDescription)"
    }

    @ViewBuilder
    private func customDownloadedActions(_ model: CustomModel) -> some View {
        Menu {
            if settings.activeCustomModelID != model.id {
                Button("Use this model") {
                    _ = settings.selectModel(model.baseVariant, customModelID: model.id, engine: engine)
                }
            }
            if case .huggingFace = model.source {
                Button {
                    pendingCustomRedownload = model
                } label: {
                    Label("Redownload", systemImage: "arrow.clockwise")
                }
            }
            Button(role: .destructive) {
                pendingCustomDelete = model
            } label: {
                Label(model.isHFManaged ? "Delete" : "Remove", systemImage: "trash")
            }
        } label: {
            Image(systemName: "ellipsis.circle")
                .font(.body)
                .foregroundStyle(.secondary)
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("Manage \(model.displayName)")
        .disabled(!engine.canBeginModelOperation)
    }

    private func customDeleteMessage(for model: CustomModel) -> String {
        switch model.source {
        case .huggingFace:
            return "Removes \(model.displayName) weights from disk and unregisters it."
        case .localFolder:
            return "Unregisters \(model.displayName). The original folder is left untouched."
        }
    }

    // MARK: - Footer

    @ViewBuilder
    private var pathFooter: some View {
        HStack {
            Text("~/Library/Application Support/Cantis/Models/")
                .font(.caption2)
                .foregroundStyle(.tertiary)
                .textSelection(.enabled)
            Spacer()
            Button {
                showAddCustomSheet = true
            } label: {
                Label("Add Model", systemImage: "plus")
                    .font(.callout)
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(!engine.canBeginModelOperation)
        }
    }

    // MARK: - Helpers

    private func deleteMessage(for variant: DiTVariant) -> String {
        "Removes the " + variant.modelName + " from this Mac. Files shared with other installed models stay available."
    }

    private func redownloadMessage(for variant: DiTVariant) -> String {
        "Removes the " + variant.modelName + " and downloads it again. Files shared with other installed models stay available."
    }
}

private struct CustomModelDialogs: ViewModifier {
    @Binding var pendingDelete: CustomModel?
    @Binding var pendingRedownload: CustomModel?
    let engine: NativeInferenceEngine
    let deleteMessage: (CustomModel) -> String

    func body(content: Content) -> some View {
        content
            .confirmationDialog(
                pendingDelete.map { "Delete \($0.displayName)?" } ?? "",
                isPresented: Binding(
                    get: { pendingDelete != nil },
                    set: { if !$0 { pendingDelete = nil } }
                ),
                presenting: pendingDelete
            ) { model in
                Button("Delete", role: .destructive) {
                    Task { await engine.deleteCustom(model) }
                }
                Button("Cancel", role: .cancel) { }
            } message: { model in
                Text(deleteMessage(model))
            }
            .confirmationDialog(
                pendingRedownload.map { "Redownload \($0.displayName)?" } ?? "",
                isPresented: Binding(
                    get: { pendingRedownload != nil },
                    set: { if !$0 { pendingRedownload = nil } }
                ),
                presenting: pendingRedownload
            ) { model in
                Button("Redownload") {
                    Task { await engine.redownloadCustom(model) }
                }
                Button("Cancel", role: .cancel) { }
            } message: { model in
                Text("Deletes and redownloads \(model.displayName).")
            }
    }
}

private struct VariantModelDialogs: ViewModifier {
    @Binding var pendingDelete: DiTVariant?
    @Binding var pendingRedownload: DiTVariant?
    let engine: NativeInferenceEngine
    let deleteMessage: (DiTVariant) -> String
    let redownloadMessage: (DiTVariant) -> String

    func body(content: Content) -> some View {
        content
            .confirmationDialog(
                pendingDelete.map { "Delete the \($0.modelName)?" } ?? "",
                isPresented: Binding(
                    get: { pendingDelete != nil },
                    set: { if !$0 { pendingDelete = nil } }
                ),
                presenting: pendingDelete
            ) { variant in
                Button("Delete", role: .destructive) {
                    Task { await engine.delete(variant) }
                }
                Button("Cancel", role: .cancel) { }
            } message: { variant in
                Text(deleteMessage(variant))
            }
            .confirmationDialog(
                pendingRedownload.map { "Redownload the \($0.modelName)?" } ?? "",
                isPresented: Binding(
                    get: { pendingRedownload != nil },
                    set: { if !$0 { pendingRedownload = nil } }
                ),
                presenting: pendingRedownload
            ) { variant in
                Button("Redownload") {
                    Task { await engine.redownload(variant) }
                }
                Button("Cancel", role: .cancel) { }
            } message: { variant in
                Text(redownloadMessage(variant))
            }
    }
}
