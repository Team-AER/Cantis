import Foundation

/// Forecasts the same files the downloader will fetch, including shared encoders.
@MainActor
struct ModelDownloadRequest {
    let variant: DiTVariant
    let customModel: CustomModel?
    let engine: NativeInferenceEngine

    var base: DiTVariant { customModel?.baseVariant ?? variant }
    var name: String { customModel?.displayName ?? variant.modelName }
    /// The name inside a sentence: "the Detailed model", or a custom model's own name.
    var theName: String { customModel?.displayName ?? "the " + variant.modelName }
    var local: Bool { customModel?.isHFManaged == false }
    var targetID: ModelID { customModel.map { .custom($0.id) } ?? .builtin(variant) }
    var installed: Bool {
        engine.activeDownloadID != targetID && (customModel.map(engine.isDownloaded) ?? engine.isDownloaded(variant))
    }
    // Built-in SFT and Base fetch their own generator and just the shared encoders.
    // Custom sources still use the complete Turbo installation as a prerequisite.
    var needsTurbo: Bool {
        (customModel != nil || !base.canDownloadInApp) && base.requiresTurboBase && !installed && !engine.isDownloaded(.turbo)
    }
    var canDownloadTarget: Bool { !local && base.canDownloadInApp }
    var packages: [DiTVariant] {
        (needsTurbo ? [.turbo] : []) + (canDownloadTarget && !installed ? [base] : [])
    }
    var downloadingName: String? {
        if engine.activeDownloadID == targetID { return engine.packStage == nil ? name : "the Core AI pack" }
        if (customModel != nil || !base.canDownloadInApp), base.requiresTurboBase, engine.activeDownloadVariant == .turbo { return "shared files and the Fast model" }
        return nil
    }
    private func remainingEntries(for package: DiTVariant) -> [ModelDownloader.ManifestEntry] {
        if let customModel, package == base, case .huggingFace(let repoID) = customModel.source {
            return ModelDownloader.manifest(for: base).compactMap { entry in
                let destination = customModel.localDirectory.appendingPathComponent(entry.path)
                guard !FileManager.default.fileExists(atPath: destination.path) else { return nil }
                return .init(path: entry.path, repoID: repoID, bytes: entry.bytes)
            }
        }
        let files = ModelDownloader.installationEntries(
            for: package, in: engine.mlxModelDirectory(for: package), turboDirectory: engine.mlxModelDirectory(for: .turbo)
        )
        return files.compactMap { file in
            if package == .flash {
                return (try? ModelDownloader.fileSize(file.destination)) == file.entry.bytes ? nil : file.entry
            }
            return FileManager.default.fileExists(atPath: file.destination.path) ? nil : file.entry
        }
    }
    var remainingFiles: [ModelDownloader.ManifestEntry] { packages.flatMap { remainingEntries(for: $0) } }
    var includesSharedFiles: Bool {
        customModel == nil && base.requiresTurboBase && remainingFiles.contains { !$0.path.hasPrefix("dit/") }
    }
    /// The hosted Core AI pack downloads with a built-in model, and on its own once the model is here.
    /// Custom checkpoints have no hosted pack.
    var packBytes: Int64 {
        customModel == nil && base.canDownloadInApp ? engine.packDownloadBytes(for: variant) : 0
    }
    var remainingBytes: Int64 {
        if base == .flash { return FlashCheckpoint.remainingBytes(in: engine.mlxModelDirectory(for: base)) }
        return remainingFiles.reduce(0) { $0 + $1.bytes } + packBytes
    }
    /// What the shared progress bar is doing for this model right now.
    var progressTitle: String? {
        guard let name = downloadingName else { return nil }
        if engine.activeDownloadID == targetID, engine.packStage == .checking { return "Checking the Core AI pack" }
        return "Downloading " + name
    }
    var downloadSize: String {
        ByteCountFormatter.string(fromByteCount: remainingBytes, countStyle: .decimal)
    }

    func download() async throws {
        guard engine.activeDownloadID == nil else { return }
        if needsTurbo {
            await engine.download(.turbo, includePack: false)
            guard engine.isDownloaded(.turbo) else {
                throw SetupError(message: "The shared files and the Fast model couldn’t finish downloading. Check your connection and available storage, then try again.")
            }
        }
        guard canDownloadTarget else {
            if installed, engine.activeCustomModel?.id == customModel?.id { engine.unloadModels() }
            return
        }
        if let customModel { await engine.downloadCustom(customModel) }
        else { await engine.download(variant) }
        guard installed else {
            if case .error(let message) = engine.modelState { throw SetupError(message: message) }
            throw SetupError(message: "The download didn’t finish. Try again to resume.")
        }
    }

    private struct SetupError: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }
}
