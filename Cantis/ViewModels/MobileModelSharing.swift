import CoreTransferable
import Foundation
import Observation

/// Shares an installed Detailed or Fast model with an iPhone or iPad through the share menu (AirDrop, mostly).
/// The package is assembled when a destination asks for it, in a `TemporaryWork` folder swept at quit and the next
/// launch, and reused while its model's files are unchanged so a second device gets it at once.
@MainActor @Observable
final class MobileModelSharing {
    /// The model being prepared, with the fraction of its files checked.
    private(set) var preparing: (variant: DiTVariant, fraction: Double)?
    /// Why the last attempt to prepare a model failed, by model, until it is shared again.
    private(set) var failures: [DiTVariant: String] = [:]

    @ObservationIgnored private let digests: MobileModelDigests
    @ObservationIgnored private var built: [DiTVariant: (fingerprint: String, package: URL)] = [:]
    @ObservationIgnored private var running: [DiTVariant: Task<URL, any Error>] = [:]

    init(digests: MobileModelDigests = .standard) {
        self.digests = digests
    }

    /// What the share menu hands over for `variant`, or nil when the model or its Core AI pack isn't installed.
    func item(for variant: DiTVariant, engine: NativeInferenceEngine) -> Item? {
        guard engine.isDownloaded(variant),
              let source = MobileModelExport.source(for: variant, weights: engine.mlxModelDirectory(for: variant),
                                                    pack: engine.coreAIPackRoot(for: variant)) else { return nil }
        return Item(source: source, sharing: self)
    }

    func package(for source: MobileModelExport.Source) async throws -> URL {
        let variant = source.kind.variant
        let fingerprint = source.fingerprint
        if let previous = built[variant], previous.fingerprint == fingerprint,
           FileManager.default.fileExists(atPath: previous.package.appending(path: MobileModelPackage.infoFileName).path) {
            return previous.package
        }
        if let task = running[variant] { return try await task.value }
        failures[variant] = nil
        preparing = (variant, 0)
        let digests = digests
        let task = Task { () throws -> URL in
            let folder = try TemporaryWork.folder("mobile-model")
            do {
                return try await MobileModelExport.build(source, in: folder, digests: digests) { fraction in
                    Task { @MainActor [weak self] in
                        if self?.preparing?.variant == variant { self?.preparing = (variant, fraction) }
                    }
                }
            } catch {
                try? FileManager.default.removeItem(at: folder)
                throw error
            }
        }
        running[variant] = task
        defer {
            running[variant] = nil
            if preparing?.variant == variant { preparing = nil }
        }
        do {
            let package = try await task.value
            if let previous = built[variant]?.package.deletingLastPathComponent() {
                try? FileManager.default.removeItem(at: previous)
            }
            built[variant] = (fingerprint, package)
            AppLogger.shared.info("Prepared the \(variant.modelName) for iPhone and iPad", category: .app)
            return package
        } catch {
            if !(error is CancellationError) {
                failures[variant] = error.localizedDescription
                AppLogger.shared.error("Couldn’t prepare the \(variant.modelName) for iPhone and iPad: \(error.localizedDescription)",
                                       category: .app)
            }
            throw error
        }
    }

    /// A model as the share menu sees it: a `.cantismodel` package, made when a destination asks for it.
    struct Item: Transferable {
        let source: MobileModelExport.Source
        let sharing: MobileModelSharing

        static var transferRepresentation: some TransferRepresentation {
            FileRepresentation(exportedContentType: MobileModelPackage.contentType) { item in
                // The package is ours and never changes, so the destination may read it where it is.
                SentTransferredFile(try await item.sharing.package(for: item.source), allowAccessingOriginalFile: true)
            }
        }
    }
}
