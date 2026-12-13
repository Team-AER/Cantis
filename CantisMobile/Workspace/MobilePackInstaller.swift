import CryptoKit
import Foundation
import Observation

/// The layout emitted by prepare_mobile_model.py. Import only runtime inputs from the selected folder.
enum MobilePack: String, CaseIterable, Identifiable, Sendable {
    case sft = "SFT", turbo = "Turbo", flash = "Flash"

    static var available: [Self] { MobileRenderProfile.supportsFlash ? [.flash, .sft, .turbo] : [.sft, .turbo] }
    var variant: DiTVariant {
        switch self {
        case .flash: .flash
        case .sft: .sft
        case .turbo: .turbo
        }
    }
    var id: Self { self }

    /// Approximate size of a prepared folder, as documented in tools/coreai/README.md.
    var approximateBytes: Int64 {
        switch self {
        case .flash: FlashCheckpoint.pack.files.reduce(0) { $0 + $1.bytes }
        case .sft: 9_500_000_000
        case .turbo: 6_400_000_000
        }
    }

    struct Stage {
        let directory: String
        let program: String
        let weights: String
        var paths: [String] {
            [weights, directory + "/manifest.json"] +
                ["main.mlirb", "main.hash", "metadata.json"].map { directory + "/" + program + "/" + $0 }
        }
    }

    var stages: [Stage] {
        if self == .flash { return [] }
        let conditioner = Stage(directory: "CoreAI/dit/CoreAIConditioner", program: "Conditioner.aimodel", weights: "dit/dit_weights.safetensors")
        guard self == .sft else { return [conditioner] }
        return [conditioner,
                Stage(directory: "CoreAI/text/CoreAITextEncoder", program: "Conditioning.aimodel", weights: "text/text_weights.safetensors"),
                Stage(directory: "CoreAI/vae/CoreAIAudioVAE", program: "Codec.aimodel", weights: "vae/vae_weights.safetensors")]
    }

    var requiredPaths: [String] {
        if self == .flash { return FlashCheckpoint.pack.files.map(\.path) }
        return stages.flatMap(\.paths) + ["CoreAI/dit/CoreAIConditioner/null.f32", "dit/silence_latent.safetensors"] +
            (self == .sft ? ["text/text_vocab.json", "text/text_merges.txt"] : [])
    }

    func isPresent(in documents: URL = .documentsDirectory) -> Bool {
        let root = documents.appending(path: rawValue)
        if self == .flash {
            return FlashCheckpoint.pack.files.allSatisfy {
                (try? MobileModelCheck.size(of: root.appending(path: $0.path))) == $0.bytes
            }
        }
        return requiredPaths.allSatisfy {
            let values = try? root.appending(path: $0).resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            return values?.isRegularFile == true && (values?.fileSize ?? 0) > 0
        }
    }
}

@MainActor @Observable
final class MobilePackInstaller {
    enum Outcome: Equatable {
        case installed, cancelled, failed
    }

    private(set) var pack: MobilePack?
    private(set) var phase: String?
    private(set) var message: String?
    /// How the most recent import ended. Cleared when another import starts.
    private(set) var outcome: Outcome?
    var isInstalling: Bool { task != nil }
    private var task: Task<Void, Never>?

    /// `verify` checks the staged copy before it is published, after the installer's own checks: a model shared from a
    /// Mac checks it against the package's `Info.json`.
    func install(_ pack: MobilePack, from source: URL, verify: (@Sendable (URL) async throws -> Void)? = nil,
                 finished: @escaping @MainActor () -> Void) {
        guard task == nil else { return }
        self.pack = pack
        phase = "Reading folder"
        message = nil
        outcome = nil
        task = Task {
            defer {
                phase = nil
                task = nil
                finished()
            }
            do {
                try await Self.copy(pack, from: source, documents: .documentsDirectory, verify: verify) { text in
                    await MainActor.run { self.phase = text }
                }
                message = "\(pack.rawValue) is installed."
                outcome = .installed
            } catch is CancellationError {
                message = "Installation cancelled."
                outcome = .cancelled
            } catch {
                message = error.localizedDescription
                outcome = .failed
            }
        }
    }

    func cancel() { task?.cancel() }

    struct InstallError: LocalizedError {
        let reason: String
        var errorDescription: String? { reason }
    }

    @concurrent static func copy(_ pack: MobilePack, from source: URL, documents: URL,
                                 verify: (@Sendable (URL) async throws -> Void)? = nil,
                                 progress: @Sendable (String) async -> Void) async throws {
        let files = FileManager.default
        let destination = documents.appending(path: pack.rawValue, directoryHint: .isDirectory)
        if pack.isPresent(in: documents) { return }
        guard !files.fileExists(atPath: destination.path) else {
            throw InstallError(reason: "The existing \(pack.rawValue) folder is incomplete. Finish copying it in Files, or move it out of Cantis before importing a prepared folder.")
        }
        let scoped = source.startAccessingSecurityScopedResource()
        defer { if scoped { source.stopAccessingSecurityScopedResource() } }
        // A `.cantismodel` package from a Mac holds the same layout as the prepared folder.
        guard source.lastPathComponent.caseInsensitiveCompare(pack.rawValue) == .orderedSame
                || MobileModelPackage.isPackage(source) else {
            throw InstallError(reason: "Choose the prepared folder named \(pack.rawValue).")
        }

        let temporary = try files.url(for: .itemReplacementDirectory, in: .userDomainMask, appropriateFor: destination, create: true)
        defer { try? files.removeItem(at: temporary) }
        var staged = temporary.appending(path: pack.rawValue, directoryHint: .isDirectory)
        try files.createDirectory(at: staged, withIntermediateDirectories: true)
        var values = URLResourceValues()
        values.isExcludedFromBackup = true
        try staged.setResourceValues(values)

        var paths = pack.requiredPaths
        let tokens = "text/text_added_tokens.json"
        if pack == .sft && files.fileExists(atPath: source.appending(path: tokens).path) { paths.append(tokens) }
        for path in paths {
            try Task.checkCancellation()
            let file = source.appending(path: path)
            let output = staged.appending(path: path)
            await progress("Copying " + file.lastPathComponent)
            try files.createDirectory(at: output.deletingLastPathComponent(), withIntermediateDirectories: true)
            var coordinationError: NSError?
            var copyError: (any Error)?
            NSFileCoordinator().coordinate(readingItemAt: file, options: [], error: &coordinationError) { coordinated in
                do {
                    let attributes = try coordinated.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey, .isSymbolicLinkKey])
                    guard attributes.isRegularFile == true, attributes.isSymbolicLink != true, (attributes.fileSize ?? 0) > 0 else {
                        throw InstallError(reason: "Missing or invalid model file: \(path)")
                    }
                    let size = attributes.fileSize ?? 0
                    if (path.hasSuffix("/main.hash") && size != SHA256.Digest.byteCount)
                        || (path.hasSuffix("/null.f32") && size != 2048 * MemoryLayout<Float>.size)
                        || (path.hasSuffix("/manifest.json") && size > 1024 * 1024) {
                        throw InstallError(reason: "Invalid size for model file: \(path)")
                    }
                    try files.copyItem(at: coordinated, to: output)
                } catch { copyError = error }
            }
            if let error = copyError ?? coordinationError { throw error }
        }
        if pack == .flash {
            await progress("Verifying Flash")
            try FlashCheckpoint.validate(in: staged)
        }
        for stage in pack.stages {
            try Task.checkCancellation()
            await progress("Verifying " + stage.weights)
            struct Manifest: Decodable { let formatVersion: Int, weightsSHA256: String }
            let folder = staged.appending(path: stage.directory)
            let manifest = try JSONDecoder().decode(Manifest.self, from: Data(contentsOf: folder.appending(path: "manifest.json")))
            let graph = folder.appending(path: stage.program)
            let expected = try Data(contentsOf: graph.appending(path: "main.hash"))
            guard manifest.formatVersion == 1,
                  try digest(graph.appending(path: "main.mlirb")) == expected,
                  try digest(staged.appending(path: stage.weights)).map({ String(format: "%02x", $0) }).joined() == manifest.weightsSHA256
            else { throw InstallError(reason: "The compiled program or weights for \(stage.directory) failed verification.") }
        }
        if let verify { try await verify(staged) }
        try Task.checkCancellation()
        try files.moveItem(at: staged, to: destination)
    }

    private nonisolated static func digest(_ url: URL) throws -> Data {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var digest = SHA256()
        while true {
            try Task.checkCancellation()
            guard try autoreleasepool(invoking: {
                guard let data = try handle.read(upToCount: 4 * 1024 * 1024), !data.isEmpty else { return false }
                digest.update(data: data)
                return true
            }) else { break }
        }
        return Data(digest.finalize())
    }
}
