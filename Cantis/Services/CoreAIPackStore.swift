import CryptoKit
import Foundation

enum CoreAIPackStore {
    private static func directory(for weights: URL, under support: URL) -> URL {
        let key = SHA256.hash(data: Data(weights.standardizedFileURL.path.utf8)).map { String(format: "%02x", $0) }.joined()
        return support.appendingPathComponent("CoreAIPacks").appendingPathComponent(key)
    }

    static func active(for weights: URL, under support: URL = FileUtilities.appSupportDirectory) -> URL? {
        let parent = directory(for: weights, under: support)
        guard let data = try? Data(contentsOf: parent.appendingPathComponent("active.json")),
              let id = try? JSONDecoder().decode(UUID.self, from: data) else { return nil }
        return parent.appendingPathComponent(id.uuidString)
    }

    /// The catalog revision of a downloaded pack. Folder installs have none.
    static func installedRevision(for weights: URL, under support: URL = FileUtilities.appSupportDirectory) -> String? {
        guard active(for: weights, under: support) != nil,
              let data = try? Data(contentsOf: directory(for: weights, under: support).appendingPathComponent("revision.json")) else { return nil }
        return try? JSONDecoder().decode(String.self, from: data)
    }

    /// Removes every installed pack for a weights directory, for when its model is deleted.
    static func remove(for weights: URL, under support: URL = FileUtilities.appSupportDirectory) throws {
        let folder = directory(for: weights, under: support)
        if FileManager.default.fileExists(atPath: folder.path) { try FileManager.default.removeItem(at: folder) }
    }

    /// `revision` records which hosted upload this is, so a newer one can be offered as an update.
    static func install(source: URL, weights: URL, under support: URL = FileUtilities.appSupportDirectory,
                        revision: String? = nil, verify: @Sendable (URL) async throws -> Void) async throws {
        let fm = FileManager.default
        let scoped = source.startAccessingSecurityScopedResource()
        defer { if scoped { source.stopAccessingSecurityScopedResource() } }
        let root = directory(for: weights, under: support)
        let previous = active(for: weights, under: support)
        let id = UUID()
        let staging = root.appendingPathComponent(id.uuidString)
        try fm.createDirectory(at: staging, withIntermediateDirectories: true)
        var published = false
        defer { if !published { try? fm.removeItem(at: staging) } }
        for part in MusicRenderer.packages {
            try Task.checkCancellation()
            let from = source.appendingPathComponent(part)
            guard fm.fileExists(atPath: from.appendingPathComponent("manifest.json").path) else {
                throw NativeEngineError.generationFailed("This folder is missing the model component “" + from.lastPathComponent + "”. Choose the folder containing dit, text and vae.")
            }
            let target = staging.appendingPathComponent(part)
            try fm.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: from, to: target)
            // All installed components must remain usable after the source disk is unplugged.
            let keys: Set<URLResourceKey> = [.isSymbolicLinkKey]
            if try target.resourceValues(forKeys: keys).isSymbolicLink == true { throw PackError.link }
            guard let files = fm.enumerator(at: target, includingPropertiesForKeys: Array(keys)) else { throw PackError.unreadable }
            while let url = files.nextObject() as? URL {
                if try url.resourceValues(forKeys: keys).isSymbolicLink == true { throw PackError.link }
            }
        }
        try await verify(staging)
        try Task.checkCancellation()
        try JSONEncoder().encode(id).write(to: root.appendingPathComponent("active.json"), options: .atomic)
        published = true
        // Written after activation: a crash in between only makes the pack look out of date.
        let revisionFile = root.appendingPathComponent("revision.json")
        if let revision { try? JSONEncoder().encode(revision).write(to: revisionFile, options: .atomic) }
        else { try? fm.removeItem(at: revisionFile) }
        if let previous { try? fm.removeItem(at: previous) }
    }

    // MARK: - Downloaded packs

    /// Where a hosted pack collects while it downloads, kept between launches so the download resumes.
    /// The folder is named for the pinned revision, so files from an older upload are never mixed in.
    static func downloadStaging(for variant: DiTVariant, pack: CoreAIPackCatalog.Pack,
                                under support: URL = FileUtilities.appSupportDirectory) -> URL {
        downloadsRoot(under: support).appendingPathComponent(variant.rawValue + "-" + pack.revision.prefix(12), isDirectory: true)
    }

    private static func downloadsRoot(under support: URL) -> URL {
        support.appendingPathComponent("CoreAIPackDownloads", isDirectory: true)
    }

    /// Removes partial downloads of `variant`, except the one in `staging`.
    static func removeDownloads(for variant: DiTVariant, keeping staging: URL? = nil,
                                under support: URL = FileUtilities.appSupportDirectory) {
        let fm = FileManager.default
        let root = downloadsRoot(under: support)
        guard let folders = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else { return }
        for folder in folders where folder.lastPathComponent.hasPrefix(variant.rawValue + "-")
            && folder.lastPathComponent != staging?.lastPathComponent {
            try? fm.removeItem(at: folder)
        }
    }

    /// Installs a fully downloaded pack through the same verified, atomic path as a chosen folder,
    /// then frees the download. A pack that fails verification is discarded, since downloading the
    /// same files again can't fix it. Anything else keeps the files so a retry needs no download.
    @concurrent
    static func installDownload(from staging: URL, weights: URL, under support: URL = FileUtilities.appSupportDirectory,
                                revision: String, verify: @escaping @Sendable (URL) async throws -> Void) async throws {
        do {
            try await install(source: staging, weights: weights, under: support, revision: revision) { staged in
                do { try await verify(staged) }
                catch is CancellationError { throw CancellationError() }
                catch { throw VerificationFailure(underlying: error) }
            }
        } catch let failure as VerificationFailure {
            try? FileManager.default.removeItem(at: staging)
            throw failure.underlying
        }
        try? FileManager.default.removeItem(at: staging)
    }

    private struct VerificationFailure: Error {
        let underlying: any Error
    }

    private enum PackError: LocalizedError {
        case link, unreadable
        var errorDescription: String? {
            switch self {
            case .link: "Choose a self-contained pack with all its model files."
            case .unreadable: "Cantis could not read the files in this pack."
            }
        }
    }
}
