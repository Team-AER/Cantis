import CryptoKit
import Foundation
import UniformTypeIdentifiers

/// The Detailed or Fast model a Mac hands to an iPhone or iPad: one `.cantismodel` package, a folder the system moves
/// whole through AirDrop, Files and the share sheet. Inside is the layout `tools/coreai/prepare_mobile_model.py` makes
/// (the SFT installation or the Turbo add-on), plus `Info.json`, which lists every file with its size and SHA-256 so
/// the receiving device checks what arrived before it installs anything. Shared by the Mac and the mobile app.
enum MobileModelPackage {
    static let typeIdentifier = "app.aer.cantis.mobile-model"
    static let fileExtension = "cantismodel"
    static let infoFileName = "Info.json"
    static let formatVersion = 1

    /// Declared in both apps' Info.plist, as a package so the system treats the folder as one document.
    static var contentType: UTType { UTType(exportedAs: typeIdentifier, conformingTo: .package) }

    /// Whether `url` names a model package, by its extension. Its contents are checked on import.
    static func isPackage(_ url: URL) -> Bool {
        url.isFileURL && url.pathExtension.caseInsensitiveCompare(fileExtension) == .orderedSame
    }

    /// Which model the package holds: the Detailed installation or the Fast add-on that reuses its text and audio files.
    enum Kind: String, Codable, CaseIterable, Sendable {
        case sft, turbo

        init?(_ variant: DiTVariant) {
            switch variant {
            case .sft: self = .sft
            case .turbo: self = .turbo
            default: return nil
            }
        }

        var variant: DiTVariant { self == .sft ? .sft : .turbo }

        /// The package's name, which AirDrop and Files show: "Cantis Detailed model".
        var packageName: String { "Cantis " + variant.modelName }
    }

    struct Entry: Codable, Sendable, Equatable {
        /// Relative to the package, e.g. `dit/dit_weights.safetensors`.
        let path: String
        let bytes: Int64
        let sha256: String
    }

    struct Info: Codable, Sendable, Equatable {
        let formatVersion: Int
        let pack: Kind
        let files: [Entry]
    }

    /// One Core AI stage the device loads itself, as `pack_files.STAGES` names it. The decoder ships in the app.
    struct Stage: Sendable, Equatable {
        /// Inside the Core AI pack, e.g. `dit/CoreAIConditioner`. The package keeps it under `CoreAI/`.
        let folder: String
        let program: String
        /// The checkpoint the stage was compiled against, relative to the model folder.
        let weights: String
        let conditioning: Bool

        var packFiles: [String] {
            ["manifest.json"] + ["main.hash", "main.mlirb", "metadata.json"].map { program + "/" + $0 }
                + (conditioning ? ["null.f32"] : [])
        }
    }

    static func stages(for kind: Kind) -> [Stage] {
        let conditioner = Stage(folder: "dit/CoreAIConditioner", program: "Conditioner.aimodel",
                                weights: "dit/dit_weights.safetensors", conditioning: true)
        guard kind == .sft else { return [conditioner] }
        return [conditioner,
                Stage(folder: "text/CoreAITextEncoder", program: "Conditioning.aimodel",
                      weights: "text/text_weights.safetensors", conditioning: false),
                Stage(folder: "vae/CoreAIAudioVAE", program: "Codec.aimodel",
                      weights: "vae/vae_weights.safetensors", conditioning: false)]
    }

    static let addedTokens = "text/text_added_tokens.json"

    /// Model files copied as they are, beside the stages' checkpoints.
    static func modelFiles(for kind: Kind) -> [String] {
        ["dit/silence_latent.safetensors"] + (kind == .sft ? ["text/text_vocab.json", "text/text_merges.txt"] : [])
    }

    /// Every file in the package but `Info.json`. Only Detailed carries the optional added-tokens list.
    static func paths(for kind: Kind, addedTokens: Bool = false) -> [String] {
        let stages = stages(for: kind)
        let programs = stages.flatMap { stage in stage.packFiles.map { "CoreAI/" + stage.folder + "/" + $0 } }
        return programs + Array(Set(stages.map(\.weights))).sorted() + modelFiles(for: kind)
            + (kind == .sft && addedTokens ? [Self.addedTokens] : [])
    }

    /// The large files the importer checks against digests inside the package: each stage's checkpoint against its
    /// `manifest.json`, and each compiled program against its `main.hash`. Those small files are checked against
    /// `Info.json`, so every byte is covered without reading the 9.5 GB twice.
    static func chainedPaths(for kind: Kind) -> Set<String> {
        Set(stages(for: kind).flatMap { [$0.weights, "CoreAI/" + $0.folder + "/" + $0.program + "/main.mlirb"] })
    }

    // MARK: Reading and checking

    enum PackageError: LocalizedError, Equatable {
        case unreadable
        case unsupportedFormat(Int)
        case invalid(String)
        case mismatch(String)

        var errorDescription: String? {
            switch self {
            case .unreadable:
                "This isn’t a model shared from Cantis on a Mac. Share it again from Cantis › Settings › Models."
            case .unsupportedFormat:
                "This model was shared from a newer version of Cantis. Update Cantis on this device and open it again."
            case .invalid:
                "This model package is incomplete. Share it again from your Mac."
            case .mismatch(let path):
                "A file changed on the way from your Mac (\((path as NSString).lastPathComponent)). Share the model again."
            }
        }
    }

    static func readInfo(at package: URL) throws -> Info {
        let file = package.appending(path: infoFileName)
        guard let size = try? file.resourceValues(forKeys: [.fileSizeKey]).fileSize, size < 1024 * 1024,
              let data = try? Data(contentsOf: file) else { throw PackageError.unreadable }
        struct Version: Decodable { let formatVersion: Int }
        guard let version = try? JSONDecoder().decode(Version.self, from: data) else { throw PackageError.unreadable }
        guard version.formatVersion == formatVersion else { throw PackageError.unsupportedFormat(version.formatVersion) }
        guard let info = try? JSONDecoder().decode(Info.self, from: data) else { throw PackageError.unreadable }
        try validate(info)
        return info
    }

    /// The listing must name exactly the layout for its model, each file once, with a size and a digest.
    static func validate(_ info: Info) throws {
        let listed = info.files.map(\.path)
        guard Set(listed).count == listed.count else { throw PackageError.invalid("a file is listed twice") }
        let expected = Set(paths(for: info.pack, addedTokens: listed.contains(addedTokens)))
        guard Set(listed) == expected else { throw PackageError.invalid("unexpected files") }
        for entry in info.files where entry.bytes <= 0 || !isDigest(entry.sha256) {
            throw PackageError.invalid(entry.path)
        }
    }

    /// Checks a copy of the package's files in `folder` against `info`: every listed file is a regular file of its
    /// listed size, nothing unlisted came with it, and each file outside `chainedPaths` has its listed digest.
    static func verify(_ folder: URL, against info: Info) throws {
        let tokens = folder.appending(path: addedTokens)
        if FileManager.default.fileExists(atPath: tokens.path), !info.files.contains(where: { $0.path == addedTokens }) {
            throw PackageError.invalid(addedTokens)
        }
        let chained = chainedPaths(for: info.pack)
        for entry in info.files {
            try Task.checkCancellation()
            let file = folder.appending(path: entry.path)
            let values = try? file.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
            guard values?.isRegularFile == true, values?.isSymbolicLink != true,
                  Int64(values?.fileSize ?? -1) == entry.bytes else { throw PackageError.mismatch(entry.path) }
            if !chained.contains(entry.path), try sha256(of: file) != entry.sha256 {
                throw PackageError.mismatch(entry.path)
            }
        }
    }

    static func sha256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var digest = SHA256()
        while true {
            try Task.checkCancellation()
            guard try autoreleasepool(invoking: {
                guard let data = try handle.read(upToCount: 8 * 1024 * 1024), !data.isEmpty else { return false }
                digest.update(data: data)
                return true
            }) else { break }
        }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func isDigest(_ text: String) -> Bool {
        text.utf8.count == 64 && text.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
    }
}
