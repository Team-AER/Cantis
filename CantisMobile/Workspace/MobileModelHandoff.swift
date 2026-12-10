import Foundation
import Observation
import OSLog

/// A Detailed or Fast model shared from Cantis on a Mac: a `.cantismodel` package that arrives through AirDrop, Files
/// or the share sheet and opens Cantis. It installs through `MobilePackInstaller` like a prepared folder, and the
/// staged copy is checked against the package's `Info.json` before it is published.
@MainActor @Observable
final class MobileModelHandoff {
    enum Stage: Equatable {
        case importing
        case installed
        /// The model was already on this device; nothing was copied.
        case alreadyInstalled
        case failed(String)
    }

    private(set) var pack: MobilePack?
    private(set) var stage: Stage?
    @ObservationIgnored private var dismissal: Task<Void, Never>?
    private let documents: URL

    init(documents: URL = .documentsDirectory) {
        self.documents = documents
        #if DEBUG
        showDemoStage()
        #endif
    }

    #if DEBUG
    /// Debug only: `--ui-model-handoff <importing|installed|failed>` shows the banner in that state for UI tests and
    /// screenshots. It never copies anything.
    private func showDemoStage() {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--ui-model-handoff"), arguments.indices.contains(index + 1) else { return }
        pack = .sft
        switch arguments[index + 1] {
        case "importing": stage = .importing
        case "installed": stage = .installed
        case "failed": stage = .failed("A file changed on the way from your Mac (text_merges.txt). Share the model again.")
        default: break
        }
    }
    #endif

    nonisolated static func accepts(_ url: URL) -> Bool { MobileModelPackage.isPackage(url) }

    func receive(_ url: URL, installer: MobilePackInstaller, studio: MobileStudio) {
        guard Self.accepts(url) else { return }
        dismissal?.cancel()
        guard !installer.isInstalling else {
            show(.failed("Cantis is already adding a model. Open this one again from Files when it finishes."))
            return
        }
        let documents = documents
        Task {
            let info: MobileModelPackage.Info
            do {
                info = try await Self.readInfo(url)
            } catch {
                pack = nil
                show(.failed(error.localizedDescription))
                return
            }
            let pack: MobilePack = info.pack == .sft ? .sft : .turbo
            self.pack = pack
            if pack.isPresent(in: documents) {
                Self.discard(url, documents: documents)
                show(.alreadyInstalled)
                return
            }
            if pack == .turbo && !MobilePack.sft.isPresent(in: documents) {
                show(.failed("Add the Detailed model first. Share it from your Mac, then open the Fast model again."))
                return
            }
            show(.importing)
            installer.install(pack, from: url, verify: { staged in
                try MobileModelPackage.verify(staged, against: info)
            }, finished: { [weak self, weak installer] in
                studio.refreshModel()
                guard let self, let installer else { return }
                switch installer.outcome {
                case .installed?:
                    Self.discard(url, documents: documents)
                    self.show(.installed)
                case .cancelled?:
                    // The received copy stays, so it can be opened again from Files.
                    self.stage = nil
                case .failed?, nil:
                    Self.discard(url, documents: documents)
                    self.show(.failed(installer.message ?? "The model couldn’t be added."))
                }
            })
        }
    }

    func dismiss() {
        dismissal?.cancel()
        stage = nil
    }

    private func show(_ next: Stage) {
        stage = next
        dismissal?.cancel()
        guard next == .installed || next == .alreadyInstalled else { return }
        dismissal = Task { [weak self] in
            try? await Task.sleep(for: .seconds(6))
            guard !Task.isCancelled else { return }
            self?.stage = nil
        }
    }

    @concurrent private static func readInfo(_ url: URL) async throws -> MobileModelPackage.Info {
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        return try MobileModelPackage.readInfo(at: url)
    }

    /// Removes a package the system copied into Cantis for it (Documents/Inbox or the temporary folder), which would
    /// otherwise keep 9.5 GB. One opened in place from elsewhere in Files is the musician's and stays.
    nonisolated static func discard(_ url: URL, documents: URL, temporary: URL = .temporaryDirectory) {
        let path = url.resolvingSymlinksInPath().standardizedFileURL.path
        let owned = [documents.appending(path: "Inbox"), temporary].map {
            $0.resolvingSymlinksInPath().standardizedFileURL.path + "/"
        }
        guard owned.contains(where: path.hasPrefix) else { return }
        do { try FileManager.default.removeItem(at: url) } catch {
            Logger(subsystem: "app.aer.cantis", category: "MobileModelHandoff")
                .error("Couldn’t remove a received model package: \(error.localizedDescription, privacy: .public)")
        }
    }
}
