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

    static func install(source: URL, weights: URL, under support: URL = FileUtilities.appSupportDirectory,
                        verify: @Sendable (URL) async throws -> Void) async throws {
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
        if let previous { try? fm.removeItem(at: previous) }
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
