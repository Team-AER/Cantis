import Foundation
import Observation

// MARK: - Model State

enum ModelState: Equatable {
    case notDownloaded
    case downloaded         // weights on disk, not yet loaded into memory
    case downloading(progress: Double)
    case loading
    case ready
    case error(String)

    var isReady: Bool {
        switch self {
        case .ready, .downloaded: return true
        default: return false
        }
    }

    var isLoading: Bool {
        switch self {
        case .loading, .downloading: return true
        default: return false
        }
    }
}

// MARK: - Errors

enum CustomModelImportError: LocalizedError {
    case folderNotFound
    case sharedFilesRequired
    case missingFile(String)

    var errorDescription: String? {
        switch self {
        case .folderNotFound:
            return "Selected folder does not exist."
        case .sharedFilesRequired:
            return "Include the audio and text files in this folder, or download a built-in model to share its files."
        case .missingFile(let path):
            return "Folder is missing required file: \(path)"
        }
    }
}

// MARK: - Engine

@MainActor
@Observable
final class NativeInferenceEngine {

    private(set) var modelState: ModelState = .notDownloaded
    private(set) var isGenerating: Bool = false
    enum ModelWork { case training, comparison, installation, soundDeletion, stemSeparation }
    private(set) var modelWork: ModelWork?
    var isTraining: Bool { modelWork != nil }
    var busyHint: String? {
        switch modelWork {
        case .training: "Finish or pause training before generating."
        case .comparison: "Finish the listening comparison before generating."
        case .installation: "Wait for the model pack to finish installing."
        case .soundDeletion: "Wait for the sound to finish deleting."
        case .stemSeparation: "Finish separating the instrument before generating."
        case nil: nil
        }
    }
    private var activeRenderCount = 0
    private var activeLoadCount = 0
    /// A personal sound in the draft, with every version's file, so a later training run never changes what a draft
    /// uses and each model renders with the version made for it.
    typealias DraftSound = SoundSelection
    private(set) var draftSound: DraftSound?

    /// The version file the next render on the current model binds, when the draft's sound is tuned for it.
    var draftAdapter: SoundAdapterChoice? {
        guard let draftSound, currentCustomModelID == nil else { return nil }
        return try? draftSound.adapter(for: currentVariant)
    }

    /// Why the draft's sound can't be used with the current model, for the studio to show. Generating with the draft
    /// throws the same error rather than rendering without the sound or switching models.
    var draftSoundIssue: SoundAdapterError? {
        guard let draftSound else { return nil }
        if currentCustomModelID != nil || currentVariant == .flash { return .customModel(sound: draftSound.name) }
        if draftSound.version(for: currentVariant) == nil { return .notTuned(sound: draftSound.name, model: currentVariant) }
        return nil
    }

    /// Whether `sound` can be used with the current model, and why not.
    func soundIssue(_ sound: SoundSelection, on model: DiTVariant? = nil) -> SoundAdapterError? {
        if model == nil, currentCustomModelID != nil { return .customModel(sound: sound.name) }
        let model = model ?? currentVariant
        if model == .flash { return .customModel(sound: sound.name) }
        return sound.version(for: model) == nil ? .notTuned(sound: sound.name, model: model) : nil
    }
    /// The adapter the loaded renderer is bound to, so a changed draft or model never renders with a stale one.
    private var rendererAdapter: SoundAdapterChoice?
    /// Why the last load couldn't bind the draft's version: its file is missing, damaged or made on another copy.
    private(set) var lastSoundError: SoundAdapterError?

    var canBeginModelOperation: Bool {
        !isTraining && !isGenerating && activeRenderCount == 0 && activeLoadCount == 0 && !modelState.isLoading && activeDownloadID == nil
    }

    func beginTraining(_ work: ModelWork = .training) -> Bool {
        guard canBeginModelOperation else { return false }
        modelWork = work
        releaseModels()
        return true
    }

    func endTraining() { modelWork = nil }

    /// Reserve the model until the private files are gone, then release the renderer
    /// only if it was bound to the deleted adapter. A failed deletion keeps the draft.
    /// With a version, only that version's files go and only a draft using it is released.
    func retireSound(_ id: UUID, version: UUID? = nil, after removal: () async throws -> Void) async throws {
        guard canBeginModelOperation else {
            throw NativeEngineError.generationFailed("Finish the current model operation before deleting a sound.")
        }
        modelWork = .soundDeletion
        defer { modelWork = nil }
        try await removal()
        if draftSound?.id == id, version == nil || draftSound?.versionID == version {
            draftSound = nil
            unloadModels()
        }
    }

    func selectSound(_ sound: DraftSound?) throws {
        guard canBeginModelOperation else {
            throw NativeEngineError.generationFailed("Finish the current model operation first.")
        }
        // A sound joins the draft whatever the model. When it isn't tuned for the current one, `draftSoundIssue` says
        // so and generating refuses, rather than rendering without it. Version files are checked at render time,
        // since a synced version's file may not have arrived yet.
        if let sound, sound.versions.isEmpty {
            throw NativeEngineError.generationFailed("Train this sound before using it in a draft.")
        }
        draftSound = sound
        // A load error belongs to the selection it was raised for; the next load checks the new one afresh.
        lastSoundError = nil
        unloadModels()
    }
    var isOnboarding: Bool = false

    /// Which model is currently being downloaded (nil = none).
    private(set) var activeDownloadID: ModelID? = nil
    /// Overall download progress for `activeDownloadID` in [0, 1], model files and Core AI pack together.
    private(set) var downloadProgress: Double = 0

    /// What the active download is doing once the model files are in place.
    enum PackStage: Equatable { case downloading, checking }
    private(set) var packStage: PackStage?
    /// Built-in models whose hosted pack answered 404 this session.
    private(set) var unpublishedPacks: Set<DiTVariant> = []
    /// The last pack download failure for each model, cleared when it is tried again.
    private(set) var packFailures: [DiTVariant: String] = [:]
    /// Built-in models whose installed pack failed to load or verify, so a fresh copy is offered.
    private(set) var packLoadFailures: Set<DiTVariant> = []

    /// Built-in shorthand: currently-downloading built-in variant, if any.
    var activeDownloadVariant: DiTVariant? {
        if case .builtin(let v) = activeDownloadID { return v }
        return nil
    }
    /// Currently-downloading custom model id, if any.
    var activeDownloadCustomID: String? {
        if case .custom(let id) = activeDownloadID { return id }
        return nil
    }

    /// User-added custom models. Engine owns the registry so the UI can observe
    /// it via the same `@Environment(NativeInferenceEngine.self)` binding.
    let customModels: CustomModelRegistry

    private var coreRenderer: MusicRenderer?
    private var modelLoadRevision: UInt = 0
    private var generationTask: Task<Void, Never>?
    private var heavyGenerationTask: Task<Void, Never>?
    private var generationID: Int = 0
    private var activeContinuation: AsyncThrowingStream<GenerationProgress, Error>.Continuation?
    private let log = AppLogger.shared

    /// A listening preview engine renders one built-in model from one folder, whatever Settings choose.
    struct Preview: Sendable {
        let model: DiTVariant
        let directory: URL
    }
    private let preview: Preview?

    let settings: SettingsViewModel
    private let modelDirectory: URL
    private let supportOverride: URL?
    private let downloader: ModelDownloader
    let packCatalog: CoreAIPackCatalog
    /// Checks a staged pack against the model it belongs to before it becomes active.
    typealias PackVerifier = @Sendable (_ pack: URL, _ weights: URL, _ variant: DiTVariant) async throws -> Void
    private let verifyPack: PackVerifier

    /// Installed packs and resumable pack downloads live here. Tests supply a temporary folder.
    private var supportDirectory: URL { supportOverride ?? FileUtilities.appSupportDirectory }

    init(settings: SettingsViewModel = SettingsViewModel(), customModels: CustomModelRegistry = CustomModelRegistry(),
         modelDirectory: URL = FileUtilities.modelDirectory, preview: Preview? = nil,
         supportDirectory: URL? = nil, downloader: ModelDownloader = .shared,
         packCatalog: CoreAIPackCatalog = .bundled,
         verifyPack: @escaping PackVerifier = { try await MusicRenderer.validate(pack: $0, weights: $1, variant: $2) }) {
        self.settings = settings
        self.modelDirectory = modelDirectory
        self.customModels = customModels
        self.preview = preview
        self.supportOverride = supportDirectory
        self.downloader = downloader
        self.packCatalog = packCatalog
        self.verifyPack = verifyPack
    }

    /// A preview engine for the Fast model in `turboPreviewDirectory`.
    convenience init(settings: SettingsViewModel = SettingsViewModel(), turboPreviewDirectory: URL) {
        self.init(settings: settings, preview: Preview(model: .turbo, directory: turboPreviewDirectory))
    }

    // MARK: - Paths

    var currentVariant: DiTVariant {
        if let preview { return preview.model }
        return activeCustomModel?.baseVariant ?? settings.ditVariant
    }

    /// Currently-active custom model id (nil = use built-in `currentVariant`).
    private var currentCustomModelID: String? {
        if preview != nil { return nil }
        return settings.activeCustomModelID
    }

    /// The custom model currently selected for inference, if any.
    var activeCustomModel: CustomModel? {
        guard let id = currentCustomModelID else { return nil }
        return customModels.model(id: id)
    }

    var selectedCustomModelMissing: Bool {
        currentCustomModelID != nil && activeCustomModel == nil
    }

    func mlxModelDirectory(for variant: DiTVariant) -> URL {
        if let preview, variant == preview.model { return preview.directory }
        return modelDirectory.appendingPathComponent(variant.mlxDirectoryName, isDirectory: true)
    }

    /// Directory the engine should load weights from — either the active
    /// custom model's directory or the built-in variant's.
    var activeModelDirectory: URL {
        if let cm = activeCustomModel {
            return cm.localDirectory
        }
        return mlxModelDirectory(for: currentVariant)
    }

    func isDownloaded(_ variant: DiTVariant) -> Bool {
        let directory = mlxModelDirectory(for: variant)
        if variant == .flash { return FlashCheckpoint.isInstalled(in: directory) }
        return ModelDownloader.weightsPresent(in: directory)
    }

    func isDownloaded(_ custom: CustomModel) -> Bool {
        ModelDownloader.weightsPresent(in: custom.localDirectory)
    }

    var weightsExist: Bool {
        if currentCustomModelID != nil { return activeCustomModel.map(isDownloaded) ?? false }
        return isDownloaded(currentVariant)
    }

    // MARK: - App Lifecycle

    func checkStatus() async {
        if selectedCustomModelMissing {
            modelState = .error(NativeEngineError.customModelUnavailable.localizedDescription)
            return
        }
        if weightsExist {
            guard case .notDownloaded = modelState else { return }
            modelState = .downloaded
        } else {
            modelState = .notDownloaded
        }
    }

    func shutdown() {
        cancelGeneration()
        releaseModels()
    }

    // MARK: - Model Download + Load

    /// Downloads a built-in model and, on Core AI systems, its hosted Core AI pack, under one progress bar.
    /// With the model already here, only the pack downloads. Non-app-downloadable variants (XL) require
    /// conversion. SFT and Base reuse shared audio and text components.
    func download(_ variant: DiTVariant, includePack: Bool = true) async {
        guard activeDownloadID == nil else { return }
        let needsModel = !isDownloaded(variant)
        let pack = includePack ? packToDownload(for: variant) : nil
        // Never swap the pack under a render that is using it.
        if !needsModel, pack != nil, isGenerating, isActiveBuiltin(variant) { return }
        guard needsModel || pack != nil else {
            if isActiveBuiltin(variant), case .notDownloaded = modelState {
                modelState = .downloaded
            }
            return
        }
        guard !needsModel || variant.canDownloadInApp else {
            if isActiveBuiltin(variant) {
                modelState = .error(
                    "Run `python tools/convert_weights.py --variant \(variant.rawValue)` " +
                    "to convert this model (turbo must be converted first)."
                )
            }
            return
        }

        let variantDir = mlxModelDirectory(for: variant)
        let turboDir   = mlxModelDirectory(for: .turbo)
        let support = supportDirectory
        let staging = pack.map { CoreAIPackStore.downloadStaging(for: variant, pack: $0, under: support) }
        // One bar covers both parts, weighted by the bytes each still needs.
        let modelBytes = needsModel ? remainingModelBytes(for: variant) : 0
        let packBytes: Int64 = if let pack, let staging { ModelDownloader.remainingBytes(of: pack, in: staging) } else { 0 }
        let totalBytes = Double(max(1, modelBytes + packBytes))

        activeDownloadID = .builtin(variant)
        downloadProgress = 0
        packFailures[variant] = nil
        if isActiveBuiltin(variant) { modelState = .downloading(progress: 0) }

        if needsModel {
            log.info("Downloading \(variant.rawValue) weights from HuggingFace", category: .inference)
            do {
                try await downloader.download(variant: variant, to: variantDir, turboDirectory: turboDir) { [weak self] progress in
                    Task { @MainActor [weak self] in
                        self?.reportDownload(variant, Double(modelBytes) * progress / totalBytes)
                    }
                }
                log.info("Download complete for \(variant.rawValue)", category: .inference)
            } catch {
                log.error("Download failed for \(variant.rawValue): \(error)", category: .inference)
                if isActiveBuiltin(variant) {
                    modelState = .error(error.localizedDescription)
                }
                activeDownloadID = nil
                return
            }
        }

        if let pack, let staging {
            await installHostedPack(pack, for: variant, staging: staging, weights: variantDir) { [weak self] progress in
                Task { @MainActor [weak self] in
                    self?.reportDownload(variant, (Double(modelBytes) + Double(packBytes) * progress) / totalBytes)
                }
            }
        }

        activeDownloadID = nil
        if isActiveBuiltin(variant) {
            // Discard any models from a previously loaded variant and mark ready to load on demand.
            releaseModels()
            modelState = .downloaded
        }
    }

    private func reportDownload(_ variant: DiTVariant, _ progress: Double) {
        guard activeDownloadID == .builtin(variant), packStage != .checking else { return }
        downloadProgress = min(1, max(downloadProgress, progress))
        if isActiveBuiltin(variant) { modelState = .downloading(progress: downloadProgress) }
    }

    private func remainingModelBytes(for variant: DiTVariant) -> Int64 {
        if variant == .flash { return FlashCheckpoint.remainingBytes(in: mlxModelDirectory(for: variant)) }
        return ModelDownloader.installationEntries(for: variant, in: mlxModelDirectory(for: variant),
                                            turboDirectory: mlxModelDirectory(for: .turbo))
            .filter { !FileManager.default.fileExists(atPath: $0.destination.path) }
            .reduce(0) { $0 + $1.entry.bytes }
    }

    /// Fetches the pack into its resumable staging folder, then installs it through the store's
    /// verified, atomic path. Failures leave the model installed and are reported on the pack button.
    private func installHostedPack(_ pack: CoreAIPackCatalog.Pack, for variant: DiTVariant, staging: URL, weights: URL,
                                   onProgress: @escaping @Sendable (Double) -> Void) async {
        let support = supportDirectory
        let verify = verifyPack
        packStage = .downloading
        defer { packStage = nil }
        log.info("Downloading the \(variant.rawValue) Core AI pack from \(pack.repo)", category: .inference)
        do {
            CoreAIPackStore.removeDownloads(for: variant, keeping: staging, under: support)
            try await downloader.downloadPack(pack, variant: variant, into: staging, onProgress: onProgress)
            packStage = .checking
            try await CoreAIPackStore.installDownload(from: staging, weights: weights, under: support,
                                                      revision: pack.revision) { staged in
                try await verify(staged, weights, variant)
            }
            packLoadFailures.remove(variant)
            log.info("Installed the \(variant.rawValue) Core AI pack", category: .inference)
        } catch CoreAIPackDownloadError.notPublished {
            log.info("No Core AI pack is published for \(variant.rawValue) yet", category: .inference)
            unpublishedPacks.insert(variant)
        } catch {
            log.error("Core AI pack failed for \(variant.rawValue): \(error.localizedDescription)", category: .inference)
            packFailures[variant] = error.localizedDescription
        }
    }

    /// True iff `variant` is the currently-active built-in (no custom model selected).
    private func isActiveBuiltin(_ variant: DiTVariant) -> Bool {
        currentCustomModelID == nil && variant == currentVariant
    }

    private func isActiveCustom(_ id: String) -> Bool {
        currentCustomModelID == id
    }

    // MARK: - Custom Model Lifecycle

    /// Downloads a custom HF-managed model. Local-folder models don't go
    /// through this path (no remote files to fetch).
    func downloadCustom(_ model: CustomModel) async {
        guard case .huggingFace(let repoID) = model.source else { return }
        guard activeDownloadID == nil else { return }
        guard !isDownloaded(model) else {
            if isActiveCustom(model.id), case .notDownloaded = modelState {
                modelState = .downloaded
            }
            return
        }
        if model.baseVariant.requiresTurboBase, !isDownloaded(.turbo) {
            if isActiveCustom(model.id) {
                modelState = .error("This model needs the Fast model’s shared files. Download the Fast model first.")
            }
            return
        }

        activeDownloadID = .custom(model.id)
        downloadProgress = 0
        if isActiveCustom(model.id) { modelState = .downloading(progress: 0) }
        log.info("Downloading custom model \(model.displayName) from \(repoID)", category: .inference)

        do {
            try await downloader.downloadCustom(
                repoID:        repoID,
                baseVariant:   model.baseVariant,
                to:            model.localDirectory,
                turboDirectory: mlxModelDirectory(for: .turbo)
            ) { [weak self] progress in
                Task { @MainActor [weak self] in
                    guard let self, self.activeDownloadID == .custom(model.id) else { return }
                    self.downloadProgress = progress
                    if self.isActiveCustom(model.id) { self.modelState = .downloading(progress: progress) }
                }
            }
            log.info("Download complete for custom \(model.id)", category: .inference)
        } catch {
            log.error("Custom download failed for \(model.id): \(error)", category: .inference)
            if isActiveCustom(model.id) {
                modelState = .error(error.localizedDescription)
            }
            activeDownloadID = nil
            return
        }

        activeDownloadID = nil
        if isActiveCustom(model.id) {
            releaseModels()
            modelState = .downloaded
        }
    }

    /// Removes a custom model. HF-managed models also wipe their on-disk
    /// directory; local-folder models are only unregistered.
    func deleteCustom(_ model: CustomModel) async {
        guard canBeginModelOperation else { return }
        let touchesActive = isActiveCustom(model.id)
        if touchesActive {
            releaseModels()
        }
        if case .huggingFace = model.source {
            let dir = model.localDirectory
            do {
                if FileManager.default.fileExists(atPath: dir.path) {
                    try FileManager.default.removeItem(at: dir)
                }
            } catch {
                log.error("Failed to delete custom model \(model.id): \(error.localizedDescription)", category: .inference)
                if touchesActive { modelState = .error(error.localizedDescription) }
                return
            }
        }
        customModels.remove(id: model.id)
        do { try CoreAIPackStore.remove(for: model.localDirectory, under: supportDirectory) }
        catch { log.error("Couldn’t remove the Core AI pack for \(model.id): \(error.localizedDescription)", category: .inference) }
        do { try removeUnusedSharedFiles() }
        catch { log.error("Couldn’t clean up shared model files: \(error.localizedDescription)", category: .inference) }
        if touchesActive {
            settings.activeCustomModelID = nil
            unloadModels()
        }
    }

    func redownloadCustom(_ model: CustomModel) async {
        guard canBeginModelOperation else { return }
        guard case .huggingFace = model.source else { return }
        let touchesActive = isActiveCustom(model.id)
        if touchesActive { releaseModels() }
        let dir = model.localDirectory
        if FileManager.default.fileExists(atPath: dir.path) {
            try? FileManager.default.removeItem(at: dir)
        }
        if touchesActive { modelState = .notDownloaded }
        await downloadCustom(model)
    }

    /// Imports a local folder as a custom model. Validates that required
    /// files exist. Non-distilled imports may supply their own audio and text files
    /// or borrow the shared components installed by a built-in model.
    func importLocalCustomModel(
        displayName: String,
        folder: URL,
        baseVariant: DiTVariant
    ) throws -> CustomModel {
        let fm = FileManager.default
        guard fm.fileExists(atPath: folder.path) else {
            throw CustomModelImportError.folderNotFound
        }

        if baseVariant.requiresTurboBase {
            let missing = ModelDownloader.sharedEntries.filter { !fm.fileExists(atPath: folder.appending(path: $0.path).path) }
            if !missing.isEmpty {
                let sharedRoot = mlxModelDirectory(for: .turbo)
                guard missing.allSatisfy({ fm.fileExists(atPath: sharedRoot.appending(path: $0.path).path) }) else {
                    throw CustomModelImportError.sharedFilesRequired
                }
                try ModelDownloader.shared.createCustomSymlinks(in: folder, linkedTo: sharedRoot)
            }
        }

        // Validate file layout.
        for path in ModelDownloader.requiredWeightPaths {
            let p = folder.appendingPathComponent(path).path
            if !fm.fileExists(atPath: p) {
                throw CustomModelImportError.missingFile(path)
            }
        }

        let model = CustomModel(
            id: UUID().uuidString,
            displayName: displayName.isEmpty ? folder.lastPathComponent : displayName,
            source: .localFolder(absolutePath: folder.path),
            baseVariant: baseVariant,
            addedAt: Date()
        )
        customModels.add(model)
        return model
    }

    /// Only the selected checkpoint is removed. Keep shared files while another model references them.
    func delete(_ variant: DiTVariant) async {
        guard canBeginModelOperation else { return }
        let directory = mlxModelDirectory(for: variant)
        let fm = FileManager.default
        let active = isActiveBuiltin(variant)
        if active { releaseModels() }
        do {
            if fm.fileExists(atPath: directory.path) {
                if variant == .turbo, sharedFilesReferenced {
                    guard (try? fm.destinationOfSymbolicLink(atPath: directory.path)) == nil else {
                        throw NativeEngineError.generationFailed("This linked model folder supplies files to another model. Remove its dependents first.")
                    }
                    for item in try fm.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
                        where item.lastPathComponent != "text" && item.lastPathComponent != "vae" {
                        try fm.removeItem(at: item)
                    }
                } else {
                    try fm.removeItem(at: directory)
                }
            }
            if variant.requiresTurboBase { try removeUnusedSharedFiles() }
            // The pack is bound to the deleted checkpoint. A redownload fetches a fresh one.
            try CoreAIPackStore.remove(for: directory, under: supportDirectory)
            CoreAIPackStore.removeDownloads(for: variant, under: supportDirectory)
            unpublishedPacks.remove(variant)
            packFailures[variant] = nil
            packLoadFailures.remove(variant)
            if active { modelState = .notDownloaded }
            log.info("Deleted \(variant.rawValue) weights at \(directory.path)", category: .inference)
        } catch {
            log.error("Failed to delete \(variant.rawValue): \(error.localizedDescription)", category: .inference)
            if active { modelState = .error(error.localizedDescription) }
        }
    }

    private var sharedFilesReferenced: Bool {
        let sharedRoot = mlxModelDirectory(for: .turbo)
        let otherBuiltins = DiTVariant.allCases.filter(\.requiresTurboBase).map { mlxModelDirectory(for: $0) }
        let folders = otherBuiltins + customModels.models.map(\.localDirectory)
        return folders.contains { folder in
            ModelDownloader.sharedEntries.contains { entry in
                let file = folder.appending(path: entry.path)
                return FileManager.default.fileExists(atPath: file.path)
                    && file.resolvingSymlinksInPath().path == sharedRoot.appending(path: entry.path).resolvingSymlinksInPath().path
            }
        }
    }

    private func removeUnusedSharedFiles() throws {
        let root = mlxModelDirectory(for: .turbo)
        let fm = FileManager.default
        let hasTurboCheckpoint = ModelDownloader.manifest(for: .turbo).contains {
            $0.path.hasPrefix("dit/") && fm.fileExists(atPath: root.appending(path: $0.path).path)
        }
        guard !hasTurboCheckpoint, !sharedFilesReferenced,
              (try? fm.destinationOfSymbolicLink(atPath: root.path)) == nil else { return }
        let files = ModelDownloader.sharedEntries.map { root.appending(path: $0.path) }
        for (folder, entries) in Dictionary(grouping: files, by: { $0.deletingLastPathComponent() }) {
            // Converted layouts can link into someone else's checkpoint. Unlink the directory
            // itself and never remove files in its external target.
            if (try? fm.destinationOfSymbolicLink(atPath: folder.path)) != nil {
                try fm.removeItem(at: folder)
                continue
            }
            for file in entries where fm.fileExists(atPath: file.path) { try fm.removeItem(at: file) }
            if fm.fileExists(atPath: folder.path), try fm.contentsOfDirectory(atPath: folder.path).isEmpty {
                try fm.removeItem(at: folder)
            }
        }
        if fm.fileExists(atPath: root.path), try fm.contentsOfDirectory(atPath: root.path).isEmpty {
            try fm.removeItem(at: root)
        }
    }

    /// Deletes the variant's weights and immediately re-downloads them.
    func redownload(_ variant: DiTVariant) async {
        guard canBeginModelOperation else { return }
        await delete(variant)
        await download(variant)
    }

    /// Prepare the selected checkpoint and its shared files for on-demand loading.
    func downloadAndLoad() async throws {
        guard canBeginModelOperation else { return }
        guard !selectedCustomModelMissing else { throw NativeEngineError.customModelUnavailable }
        try await ModelDownloadRequest(variant: currentVariant, customModel: activeCustomModel, engine: self).download()
    }

    /// Whether a version made for `model` can be heard on this Mac: the model and its Core AI pack are installed.
    func canRenderSound(on model: DiTVariant) -> Bool {
        SoundAdapter.canTune(model) && MusicRenderer.isAvailable && isDownloaded(model) && hasCoreAIPack(for: model)
    }

    var needsCoreAIPack: Bool { currentVariant != .flash && !hasCoreAIPack }

    var hasCoreAIPack: Bool {
        !selectedCustomModelMissing && MusicRenderer.packageRoot(for: activeModelDirectory, variant: currentVariant,
                                                                 builtin: currentCustomModelID == nil, support: supportDirectory) != nil
    }

    func hasCoreAIPack(for variant: DiTVariant) -> Bool {
        coreAIPackRoot(for: variant) != nil
    }

    /// The folder holding a built-in model's Core AI pack: installed, in the model folder or bundled with the app.
    func coreAIPackRoot(for variant: DiTVariant) -> URL? {
        MusicRenderer.packageRoot(for: mlxModelDirectory(for: variant), variant: variant, builtin: true, support: supportDirectory)
    }

    func hasCoreAIPack(for custom: CustomModel) -> Bool {
        MusicRenderer.packageRoot(for: custom.localDirectory, variant: custom.baseVariant, builtin: false, support: supportDirectory) != nil
    }

    /// What a built-in model can fetch from Hugging Face for its pack.
    enum CoreAIPackOffer: Equatable {
        /// Installed and current, or this system can't run Core AI.
        case none
        case download(bytes: Int64)
        /// A newer pack is published than the one installed.
        case update(bytes: Int64)
        /// The installed pack failed to load or verify. A fresh copy replaces it.
        case repair(bytes: Int64)
        /// No pack has been published for this model yet.
        case unavailable

        /// Bytes left to fetch, for any offer that downloads.
        var bytes: Int64? {
            switch self {
            case .download(let bytes), .update(let bytes), .repair(let bytes): bytes
            case .none, .unavailable: nil
            }
        }
    }

    func packOffer(for variant: DiTVariant) -> CoreAIPackOffer {
        guard variant != .flash, MusicRenderer.isAvailable, variant.canDownloadInApp else { return .none }
        let installed = hasCoreAIPack(for: variant)
        guard let pack = packCatalog.pack(for: variant), !unpublishedPacks.contains(variant) else {
            return installed ? .none : .unavailable
        }
        let support = supportDirectory
        let bytes = ModelDownloader.remainingBytes(of: pack, in: CoreAIPackStore.downloadStaging(for: variant, pack: pack, under: support))
        guard installed else { return .download(bytes: bytes) }
        if packLoadFailures.contains(variant) { return .repair(bytes: bytes) }
        // Only a downloaded or folder-installed pack can be replaced. One bundled with the app stays.
        let weights = mlxModelDirectory(for: variant)
        if CoreAIPackStore.active(for: weights, under: support) != nil,
           CoreAIPackStore.installedRevision(for: weights, under: support) != pack.revision {
            return .update(bytes: bytes)
        }
        return .none
    }

    /// Pack bytes a download of `variant` would add. Reads no files unless a pack is published.
    func packDownloadBytes(for variant: DiTVariant) -> Int64 {
        guard packCatalog.pack(for: variant) != nil, case .download(let bytes) = packOffer(for: variant) else { return 0 }
        return bytes
    }

    private func packToDownload(for variant: DiTVariant) -> CoreAIPackCatalog.Pack? {
        guard packCatalog.pack(for: variant) != nil, packOffer(for: variant).bytes != nil else { return nil }
        return packCatalog.pack(for: variant)
    }

    /// Downloads only the pack for a model whose files are already here.
    func downloadCoreAIPack(for variant: DiTVariant) async {
        await download(variant)
    }

    /// Custom checkpoints have no hosted pack, so their packs come from a folder the musician built.
    func installCoreAIPack(from source: URL) async throws {
        guard let custom = activeCustomModel else { throw NativeEngineError.customModelUnavailable }
        guard beginTraining(.installation) else {
            throw NativeEngineError.generationFailed("Finish the current model operation before adding a pack.")
        }
        defer { endTraining() }
        let weights = custom.localDirectory
        let variant = custom.baseVariant
        try await CoreAIPackStore.install(source: source, weights: weights, under: supportDirectory) { staged in
            try await MusicRenderer.validate(pack: staged, weights: weights, variant: variant)
        }
        unloadModels()
    }

    /// The plain next step when the selected model can't generate for want of its pack.
    var missingPackMessage: String {
        if let custom = activeCustomModel {
            return "Choose a Core AI pack folder for " + custom.displayName + " in Settings to generate with it."
        }
        let variant = currentVariant
        switch packOffer(for: variant) {
        case .unavailable: return CoreAIPackDownloadError.notPublished(variant).localizedDescription
        default: return "Download the Core AI pack for the " + variant.modelName + " to generate with it."
        }
    }

    // MARK: - Model Loading

    func loadModels() async {
        guard !isTraining else { return }
        guard !selectedCustomModelMissing else {
            modelState = .error(NativeEngineError.customModelUnavailable.localizedDescription)
            return
        }
        switch modelState {
        case .downloaded, .error: break
        default: return
        }
        modelState = .loading
        activeLoadCount += 1
        defer { activeLoadCount -= 1 }

        let variant = currentVariant
        guard variant != .flash || !settings.needsFlashAgreement else {
            modelState = .error("Review the Flash license and acceptable use policy in Settings before generating.")
            return
        }
        let baseDir = activeModelDirectory
        // The renderer binds the draft sound's version for this model. With none, it loads without one and
        // `generate` refuses while the draft keeps the sound.
        let requestedSound = draftAdapter
        let builtin = currentCustomModelID == nil
        let loadingRevision = modelLoadRevision
        do {
            guard MusicRenderer.isAvailable else {
                throw NativeEngineError.generationFailed("Generating music requires macOS 27 or later and a build with Core AI.")
            }
            guard let renderer = try await MusicRenderer.load(from: baseDir, variant: variant, builtin: builtin,
                                                              adapter: requestedSound, lowMemory: settings.lowMemoryMode,
                                                              support: supportDirectory) else {
                throw NativeEngineError.missingPack(missingPackMessage)
            }
            guard loadingRevision == modelLoadRevision else { return }
            coreRenderer = renderer
            rendererAdapter = requestedSound
            modelState = .ready
            if builtin { packLoadFailures.remove(variant) }
        } catch let error as SoundAdapterError {
            // A version that can't be used is the sound's problem, not the model's: the model stays usable.
            guard loadingRevision == modelLoadRevision else { return }
            lastSoundError = error
            modelState = .downloaded
        } catch {
            guard loadingRevision == modelLoadRevision else { return }
            modelState = .error(error.localizedDescription)
            // An installed pack that won't load gets a fresh download offered beside Retry loading.
            if builtin, hasCoreAIPack(for: variant), !(error is CancellationError) {
                if case NativeEngineError.missingPack = error {} else { packLoadFailures.insert(variant) }
            }
        }
    }

    // MARK: - Generation

    /// Renders `request` into `outputDirectory` (the Generated folder by default) as a take in `format` (the
    /// musician's Storage choice by default).
    func generate(request: GenerationParameters, outputDirectory: URL? = nil,
                  format: TakeAudioFormat = StoragePreferences.current.takes) -> AsyncThrowingStream<GenerationProgress, Error> {
        let (stream, continuation) = AsyncThrowingStream<GenerationProgress, Error>.makeStream()
        let isInstrumentLayer = request.mode == .instrumentLayer

        guard !isTraining else {
            continuation.finish(throwing: NativeEngineError.generationFailed("Finish or cancel sound training before generating."))
            return stream
        }
        if isInstrumentLayer {
            guard canBeginModelOperation, request.instrumentLayer != nil else {
                continuation.finish(throwing: NativeEngineError.generationFailed("Choose an instrument when the model is ready."))
                return stream
            }
            guard isDownloaded(.base), hasCoreAIPack(for: .base) else {
                continuation.finish(throwing: NativeEngineError.generationFailed("Set up the Exploratory model to generate an instrument layer."))
                return stream
            }
        } else {
            if draftSound != nil, let issue = draftSoundIssue {
                continuation.finish(throwing: issue)
                return stream
            }
            // A renderer loaded for another sound or none is replaced before this render.
            if modelState == .ready, rendererAdapter != draftAdapter { releaseModels() }
            switch modelState {
            case .notDownloaded:
                continuation.finish(throwing: NativeEngineError.modelsNotLoaded)
                return stream
            case .downloading:
                continuation.finish(throwing: NativeEngineError.generationFailed("A download is in progress. Please wait."))
                return stream
            case .loading:
                continuation.finish(throwing: NativeEngineError.generationFailed("Models are being loaded. Please wait."))
                return stream
            case .error(let msg):
                continuation.finish(throwing: NativeEngineError.generationFailed(msg))
                return stream
            case .downloaded, .ready:
                break
            }
        }

        generationTask?.cancel()
        heavyGenerationTask?.cancel()
        activeContinuation?.finish(throwing: CancellationError())
        activeContinuation = continuation
        isGenerating = true
        generationID += 1
        let capturedID = generationID

        let generatedDir = outputDirectory ?? FileUtilities.generatedAudioDirectory

        // Coordination task: loads models if needed, then launches heavy work.
        generationTask = Task { @MainActor [weak self] in
            guard let self else { return }

            // Instrument layering uses Base for this request and leaves the studio model selection intact.
            let renderer: MusicRenderer?
            if isInstrumentLayer {
                continuation.yield(.preparing(message: "Loading the Exploratory model for the instrument layer…"))
                self.releaseModels()
                self.activeLoadCount += 1
                defer { self.activeLoadCount -= 1 }
                do {
                    renderer = try await MusicRenderer.load(from: self.mlxModelDirectory(for: .base),
                                                            variant: .base, builtin: true, adapter: nil,
                                                            lowMemory: self.settings.lowMemoryMode,
                                                            support: self.supportDirectory)
                } catch {
                    continuation.finish(throwing: error)
                    return
                }
            } else {
                if case .downloaded = self.modelState {
                    continuation.yield(.preparing(message: "Loading models..."))
                    self.lastSoundError = nil
                    await self.loadModels()
                    guard !Task.isCancelled else { return }
                    if let soundError = self.lastSoundError {
                        continuation.finish(throwing: soundError)
                        return
                    }
                    if case .error(let msg) = self.modelState {
                        continuation.finish(
                            throwing: NativeEngineError.generationFailed("Failed to load models: \(msg)")
                        )
                        return
                    }
                }
                renderer = self.modelState.isReady ? self.coreRenderer : nil
            }

            guard !Task.isCancelled else { return }
            guard let renderer else {
                continuation.finish(throwing: NativeEngineError.modelsNotLoaded)
                return
            }
            self.activeRenderCount += 1
            self.heavyGenerationTask = Task.detached(priority: .userInitiated) {
                do {
                    let url = try await renderer.render(request, generatedDir, format) { continuation.yield($0) }
                    if Task.isCancelled {
                        try? FileManager.default.removeItem(at: url)
                        throw CancellationError()
                    }
                    continuation.yield(.completed(audioURL: url))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
                await self.didFinishRender()
            }
        }

        continuation.onTermination = { @Sendable [weak self, capturedID] _ in
            Task { @MainActor [weak self, capturedID] in
                guard let self, self.generationID == capturedID else { return }
                self.isGenerating = false
                self.activeContinuation = nil
                self.heavyGenerationTask = nil
                let lowMemory = self.settings.lowMemoryMode
                if self.coreRenderer == nil || lowMemory || self.preview != nil { self.releaseModels() }
            }
        }

        return stream
    }

    private func didFinishRender() { activeRenderCount -= 1 }

    /// A stopped Metal operation may finish after its progress stream closes.
    func drainPreview() async {
        while activeRenderCount > 0 || activeLoadCount > 0 || isGenerating {
            try? await Task.detached { try await Task.sleep(for: .milliseconds(25)) }.value
        }
    }

    func cancelGeneration() {
        generationTask?.cancel()
        heavyGenerationTask?.cancel()
        generationTask = nil
        heavyGenerationTask = nil
        activeContinuation?.finish(throwing: CancellationError())
        activeContinuation = nil
        isGenerating = false
    }

    private func releaseModels() {
        modelLoadRevision &+= 1
        coreRenderer = nil
        rendererAdapter = nil
        if modelState == .ready || modelState == .loading { modelState = .downloaded }
    }

    /// Drop the currently-loaded weights so the next generation picks up the
    /// variant the user just chose. We deliberately don't
    /// eagerly reload — model loading is expensive (multi-GB safetensors +
    /// model allocations) and shouldn't run until the user actually asks to
    /// generate.
    func unloadModels() {
        // An in-flight generation already releases on termination; don't tear
        // down weights it is still using.
        guard !isGenerating else { return }
        releaseModels()
        let selected = currentCustomModelID.map(ModelID.custom) ?? .builtin(currentVariant)
        if selectedCustomModelMissing {
            modelState = .error(NativeEngineError.customModelUnavailable.localizedDescription)
        } else if activeDownloadID == selected {
            modelState = .downloading(progress: downloadProgress)
        } else {
            modelState = weightsExist ? .downloaded : .notDownloaded
        }
    }

    nonisolated static func formatLyrics(lyrics: String, language: String) -> String {
        MusicRenderIO.formatLyrics(lyrics: lyrics, language: language)
    }

    nonisolated static func formatTextPrompt(prompt: String, tags: [String], duration: TimeInterval) -> String {
        MusicRenderIO.formatTextPrompt(prompt: prompt, tags: tags, duration: duration)
    }

    nonisolated static func clampTokenLength(_ ids: [Int], max: Int) -> [Int] {
        MusicRenderIO.clampTokenLength(ids, max: max)
    }

    nonisolated static func writeTake(pcm: [Float], channels: Int, to url: URL, sampleRate: Int,
                                      format: TakeAudioFormat) throws {
        try MusicRenderIO.writeTake(pcm: pcm, channels: channels, to: url, sampleRate: sampleRate, format: format)
    }
}
