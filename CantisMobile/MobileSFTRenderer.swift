import Foundation

enum MobilePreset: Int, CaseIterable, Identifiable, Codable, Sendable {
    case short = 15
    case long = 30
    var id: Int { rawValue }
    var frames: Int { rawValue * 25 }
}

enum MobileRenderProfile: String, Identifiable, Codable, Sendable {
    case sft, sft32, turbo
    static let selectable: [Self] = [.sft, .turbo]
    var id: Self { self }
    var variant: DiTVariant { self == .turbo ? .turbo : .sft }
    var steps: Int { self == .sft32 ? 32 : variant.defaultNumSteps }
    var label: String { "\(variant.shortName) · \(steps) steps" }
}

enum MobileDecoderCompute: String, CaseIterable, Identifiable, Codable, Sendable {
    case cpu, gpu
    var id: Self { self }
    var label: String { self == .gpu ? "Prefer GPU" : "CPU" }
}

struct MobileModelFiles: Sendable {
    let shared: URL
    let model: URL

    init(profile: MobileRenderProfile, documents: URL = .documentsDirectory) {
        shared = documents.appending(path: "SFT", directoryHint: .isDirectory)
        model = profile.variant == .turbo ? documents.appending(path: "Turbo", directoryHint: .isDirectory) : shared
    }

    var isInstalled: Bool {
        let sharedFiles = ["text/text_weights.safetensors", "text/text_vocab.json", "text/text_merges.txt",
                           "vae/vae_weights.safetensors", "CoreAI/text/CoreAITextEncoder/Conditioning.aimodel/main.mlirb",
                           "CoreAI/vae/CoreAIAudioVAE/Codec.aimodel/main.mlirb"]
        let ditFiles = ["dit/dit_weights.safetensors", "dit/silence_latent.safetensors",
                        "CoreAI/dit/CoreAIConditioner/Conditioner.aimodel/main.mlirb", "CoreAI/dit/CoreAIConditioner/null.f32"]
        return sharedFiles.allSatisfy { FileManager.default.isReadableFile(atPath: shared.appending(path: $0).path) }
            && ditFiles.allSatisfy { FileManager.default.isReadableFile(atPath: model.appending(path: $0).path) }
    }
}

#if canImport(CoreAI)
/// Each helper owns its Core AI functions so the next stage can reuse their memory.
struct MobileSFTRenderer: Sendable {
    let files: MobileModelFiles
    let profile: MobileRenderProfile
    let compute: MobileDecoderCompute
    let decoders: URL

    func render(preset: MobilePreset, prompt: String, lyrics: String, seed: Int, to wav: URL,
                onSpecialization: (@Sendable (DecoderSpecialization) async -> Void)? = nil,
                progress: @escaping @Sendable (GenerationProgress) async -> Void) async throws {
        let request = GenerationParameters(prompt: prompt, lyrics: lyrics, tags: [], duration: Double(preset.rawValue),
                                           variance: 0.5, seed: seed, mode: .text2music, numSteps: profile.steps,
                                           cfgScale: profile.variant.defaultCfgScale)
        await progress(.preparing(message: "Encoding prompt"))
        let reader = try SafetensorsReader(url: files.model.appending(path: "dit/silence_latent.safetensors"))
        let key = reader.keys.contains("silence_latent") ? "silence_latent" : "silenceLatent"
        let shape = try reader.shape(of: key)
        guard shape.count == 3, shape[0] == 1, shape[1] > 0, shape[2] == 64 else {
            throw NativeEngineError.generationFailed("Invalid silence latent.")
        }
        let silence = try reader.floats(key)
        let source = (0..<(preset.frames * 64)).map { silence[$0 % silence.count] }
        let timbre = (0..<(750 * 64)).map { silence[$0 % silence.count] }
        var context: [Float] = []
        context.reserveCapacity(preset.frames * 128)
        let mask = Array(repeating: Float(1), count: 64)
        for start in stride(from: 0, to: source.count, by: 64) {
            context.append(contentsOf: source[start..<(start + 64)])
            context.append(contentsOf: mask)
        }
        let encoded = try await encode(request)
        try Task.checkCancellation()
        await progress(.preparing(message: "Conditioning"))
        let conditioning = try await condition(encoded, timbre: timbre)
        try Task.checkCancellation()
        await progress(.preparing(message: "Loading denoiser"))
        let latents = try await denoise(request, preset: preset, source: source, context: context,
                                        conditioning: conditioning, onSpecialization: onSpecialization, progress: progress)
        try Task.checkCancellation()
        await progress(.preparing(message: "Decoding audio"))
        let audio = try await decode(latents)
        try Task.checkCancellation()
        await progress(.saving)
        try MusicRenderIO.writeWAV(pcm: audio, channels: 2, to: wav, sampleRate: 48_000)
    }

    private func encode(_ request: GenerationParameters) async throws -> ([Float], [Float16]) {
        let tokenizer = try Qwen3Tokenizer.textEncoder(baseDir: files.shared)
        let text = try await CoreAITextEncoder(packageURL: files.shared.appending(path: "CoreAI/text/CoreAITextEncoder"),
                                                weightsURL: files.shared.appending(path: "text/text_weights.safetensors"))
        return try await CoreAIRenderSteps.encode(request, tokenizer: tokenizer, text: text)
    }

    private func condition(_ encoded: ([Float], [Float16]), timbre: [Float]) async throws -> ([Float], [Float]?) {
        let model = try await CoreAIConditioner(packageURL: files.model.appending(path: "CoreAI/dit/CoreAIConditioner"),
                                                weightsURL: files.model.appending(path: "dit/dit_weights.safetensors"))
        return try await CoreAIRenderSteps.condition(variant: profile.variant, text: encoded, timbre: timbre, conditioner: model)
    }

    private func denoise(_ request: GenerationParameters, preset: MobilePreset, source: [Float], context: [Float],
                         conditioning: ([Float], [Float]?), onSpecialization: (@Sendable (DecoderSpecialization) async -> Void)?,
                         progress: @escaping @Sendable (GenerationProgress) async -> Void) async throws -> [Float] {
        let decoder = try await CoreAIDecoder(packageURL: decoders.appending(path: "\(preset.rawValue)s"),
                                             weightsURL: files.model.appending(path: "dit/dit_weights.safetensors"),
                                             baseIdentity: "", blockExecution: compute == .gpu ? .mappedGPU : .mappedCPU,
                                             pairedGuidance: profile.variant.respectsCFG,
                                             onSpecialization: onSpecialization)
        return try await CoreAIRenderSteps.sample(request, variant: profile.variant, decoder: decoder, source: source, context: context,
                                                  conditioning: conditioning, progress: progress)
    }

    private func decode(_ latents: [Float]) async throws -> [Float] {
        let vae = try await CoreAIAudioVAE(packageURL: files.shared.appending(path: "CoreAI/vae/CoreAIAudioVAE"),
                                           weightsURL: files.shared.appending(path: "vae/vae_weights.safetensors"), chunkFrames: 25)
        return try await vae.decode(latents)
    }
}
#endif
