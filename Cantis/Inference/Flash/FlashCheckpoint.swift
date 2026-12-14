import Foundation

/// Immutable upstream checkpoint layout. Only the target LM is needed for non-speculative sampling.
/// The LM and DiT share the Qwen byte vocabulary and merge ranks.
enum FlashCheckpoint {
    static let website = URL(string: "https://acemusic.ai")!
    static let licenseURL = URL(string: "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/\(pack.revision)/LICENSE")!
    #if os(iOS)
    typealias Pack = MobileModelCatalog.Pack
    #else
    typealias Pack = CoreAIPackCatalog.Pack
    #endif
    static let pack = Pack(
        repo: "ACE-Music/ACE-Music-V1-Flash",
        revision: "24af681c6be59f85cca8213a898de2e0b854ea04",
        files: [
            .init(path: "LICENSE", bytes: 14_145,
                  sha256: "a1a67b8bb86ac2b13a203a5029acf119c79b72f6e7c8715d848d5fe1316a4f16"),
            .init(path: "decoder/weights.safetensors", bytes: 724_341_928,
                  sha256: "e36eb8810b8eb80ab82de01996c911a3633eeb4b7ddb0c54c7ca469219790d77"),
            .init(path: "dit/tokenizer/merges.txt", bytes: 3_353_259,
                  sha256: "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d"),
            .init(path: "dit/tokenizer/vocab.json", bytes: 6_722_759,
                  sha256: "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003"),
            .init(path: "dit/weights.safetensors", bytes: 5_875_962_576,
                  sha256: "338b34787ac0dd4b35310de62f6025bd0a1fd4a33e89daf0aa602cc2f1252db9"),
            .init(path: "lm-mlx-4bit/loop/weights.safetensors", bytes: 8_397_032,
                  sha256: "c89242cc2f040dc5c845f7c200cc2eb699a5158362968727b1d09ee0beb42c75"),
            .init(path: "lm-mlx-4bit/model.safetensors", bytes: 1_096_873_622,
                  sha256: "c5386ed0a8bc4a2d5dc6861d1d1088c7c350e69e58c2ae2fc2b191955b683208")
        ])

    #if os(iOS)
    static func validate(in root: URL) throws {
        for file in pack.files {
            try Task.checkCancellation()
            let url = root.appending(path: file.path)
            guard try MobileModelCheck.size(of: url) == file.bytes,
                  try MobileModelCheck.sha256(of: url) == file.sha256 else {
                throw NativeEngineError.generationFailed("Flash failed verification. Check the Flash folder in Files.")
            }
        }
    }
    #else
    static func url(for file: CoreAIPackCatalog.File) -> URL {
        URL(string: "https://huggingface.co")!.appending(path: pack.repo)
            .appending(path: "resolve").appending(path: pack.revision).appending(path: file.path)
    }

    static func isInstalled(in root: URL) -> Bool {
        pack.files.allSatisfy { (try? ModelDownloader.fileSize(root.appending(path: $0.path))) == $0.bytes }
    }

    static func remainingBytes(in root: URL) -> Int64 {
        ModelDownloader.remainingBytes(of: pack, in: root)
    }

    // Validate before passing any arrays to Metal. Every kernel assumes this exact checkpoint.
    static func validate(in root: URL) throws {
        for file in pack.files {
            let url = root.appending(path: file.path)
            guard try ModelDownloader.fileSize(url) == file.bytes,
                  try ModelDownloader.sha256(of: url) == file.sha256 else {
                throw NativeEngineError.generationFailed("Flash failed verification. Download the model again in Settings.")
            }
        }
    }
    #endif
}
