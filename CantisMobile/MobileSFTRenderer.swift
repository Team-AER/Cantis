import Foundation
import Metal

enum MobilePreset: Int, CaseIterable, Identifiable, Codable, Sendable {
    case short = 15
    case long = 30
    var id: Int { rawValue }
    var frames: Int { rawValue * 25 }
}

enum MobileRenderProfile: String, Identifiable, Codable, Sendable {
    case sft, sft32, turbo, flash

    // The 8 GB class reports less than 8 GB of usable physical RAM. Require the
    // Metal family shared by M1 and newer Apple Intelligence devices as well.
    static func supportsFlash(memory: UInt64, apple7: Bool) -> Bool {
        memory >= 7_000_000_000 && apple7
    }

    static let supportsFlash: Bool = {
        #if targetEnvironment(simulator)
        #if DEBUG
        return ProcessInfo.processInfo.arguments.contains("--ui-show-flash")
        #else
        return false
        #endif
        #else
        return supportsFlash(memory: ProcessInfo.processInfo.physicalMemory,
                             apple7: MTLCreateSystemDefaultDevice()?.supportsFamily(.apple7) == true)
        #endif
    }()

    static let clipModels: [Self] = [.sft, .turbo]
    static let selectable: [Self] = supportsFlash ? [.flash] + clipModels : clipModels
    static let preferred: Self = DiTVariant.defaultGenerationVariant == .flash ? .flash : .sft
    var clipProfile: Self { self == .flash ? .sft : self }
    var id: Self { self }
    var variant: DiTVariant {
        switch self {
        case .flash: .flash
        case .turbo: .turbo
        case .sft, .sft32: .sft
        }
    }
    var steps: Int { self == .sft32 ? 32 : variant.defaultNumSteps }
    var label: String { variant.plainName }
}

enum MobileDecoderCompute: String, CaseIterable, Identifiable, Codable, Sendable {
    case cpu, gpu
    var id: Self { self }
    var label: String { self == .gpu ? "GPU when available" : "CPU only" }
}

struct MobileModelFiles: Sendable {
    private let pack: MobilePack
    let shared: URL
    let model: URL

    init(profile: MobileRenderProfile, documents: URL = .documentsDirectory) {
        pack = profile == .flash ? .flash : (profile == .turbo ? .turbo : .sft)
        if profile == .flash {
            shared = documents.appending(path: MobilePack.flash.rawValue, directoryHint: .isDirectory)
            model = shared
            return
        }
        shared = documents.appending(path: "SFT", directoryHint: .isDirectory)
        model = profile.variant == .turbo ? documents.appending(path: "Turbo", directoryHint: .isDirectory) : shared
    }

    var isInstalled: Bool {
        let documents = shared.deletingLastPathComponent()
        if pack == .flash { return MobilePack.flash.isPresent(in: documents) }
        return MobilePack.sft.isPresent(in: documents) && (model == shared || MobilePack.turbo.isPresent(in: documents))
    }
}

#if canImport(CoreAI)
/// Each helper owns its Core AI functions so the next stage can reuse their memory.
struct MobileSFTRenderer: Sendable {
    private struct AudioConditioning {
        var source: [Float]?
        /// The source's own length, before silence fills the rest of the decoder's slot.
        var sourceFrames: Int?
        var sourceSamples: Int?
        var reference: [Float]?
    }

    /// The encoded brief. A cover that follows its clip only part of the way also carries its caption under the
    /// text-to-music task line, encoded while the text encoder is loaded.
    private struct Brief {
        var caption: [Float]
        var lyrics: [Float16]
        var releaseCaption: [Float]?
    }

    let files: MobileModelFiles
    let profile: MobileRenderProfile
    let compute: MobileDecoderCompute
    let decoders: URL
    /// A personal sound version made on the Mac for this profile's model. Its factors stay resident beside the
    /// memory-mapped checkpoint. Guidance then runs a second unpaired pass, as the paired block has no adapter inputs.
    var adapter: SoundAdapterChoice? = nil

    init(files: MobileModelFiles, profile: MobileRenderProfile, compute: MobileDecoderCompute, decoders: URL,
         adapter: SoundAdapterChoice? = nil) {
        self.files = files
        self.profile = profile
        self.compute = compute
        self.decoders = decoders
        self.adapter = adapter
    }

    /// The checkpoint a version must have been made on.
    var checkpoint: URL { files.model.appending(path: "dit/dit_weights.safetensors") }

    /// Whether guidance uses the paired block, which can't apply a personal sound.
    static func usesPairedGuidance(profile: MobileRenderProfile, adapter: SoundAdapterChoice?) -> Bool {
        profile.variant.respectsCFG && adapter == nil
    }

    /// The installed checkpoint's identity when a version is used, after checking the version against it. The digest
    /// is read once per checkpoint file and remembered by its size and date.
    private func checkAdapter() async throws -> String {
        guard let adapter else { return "" }
        guard adapter.model == profile.variant else {
            throw SoundAdapterError.wrongModel(sound: adapter.soundName, version: adapter.versionName,
                                               madeFor: adapter.model, render: profile.variant)
        }
        guard FileManager.default.fileExists(atPath: adapter.url.path) else {
            throw SoundAdapterError.unavailable(sound: adapter.soundName, version: adapter.versionName)
        }
        let identity = try await ModelIdentity.identity(of: checkpoint)
        try adapter.check(baseIdentity: identity)
        return identity
    }

    func render(_ request: GenerationParameters, preset: MobilePreset, to destination: URL, format: TakeAudioFormat,
                onSpecialization: (@Sendable (DecoderSpecialization) async -> Void)? = nil,
                progress: @escaping @Sendable (GenerationProgress) async -> Void) async throws {
        try Task.checkCancellation()
        if adapter != nil { await progress(.preparing(message: "Checking your sound")) }
        let identity = try await checkAdapter()
        await progress(.preparing(message: "Encoding prompt"))
        try Task.checkCancellation()
        let encoded = try await encode(request)
        try Task.checkCancellation()
        let silence = try silenceLatent()
        let audio = try await prepareAudio(request, preset: preset, progress: progress)
        await progress(.preparing(message: "Conditioning"))
        try Task.checkCancellation()
        let (source, conditioning, releaseConditioning) = try await condition(encoded, audio: audio, silence: silence,
                                                                              mode: request.mode, preset: preset)
        let context = try MobileAudioGeometry.context(source: source, preset: preset)
        // Upstream's non-cover branch reads the silence latent as its source: the same latents text-to-music uses.
        let release = try releaseConditioning.map {
            CoreAIRenderSteps.CoverRelease(
                context: try MobileAudioGeometry.context(source: MobileAudioGeometry.tiledLatent(silence, frames: preset.frames),
                                                         preset: preset),
                conditioning: $0)
        }
        try Task.checkCancellation()
        await progress(.preparing(message: "Loading denoiser"))
        try Task.checkCancellation()
        var latents = try await denoise(request, preset: preset, source: source, context: context,
                                        conditioning: conditioning, release: release, identity: identity,
                                        onSpecialization: onSpecialization, progress: progress)
        // A take from a clip is as long as the clip: the silence that filled the slot isn't decoded.
        if let frames = audio.sourceFrames { latents = Array(latents.prefix(frames * MobileAudioGeometry.latentWidth)) }
        try Task.checkCancellation()
        await progress(.preparing(message: "Preparing audio decoder"))
        try Task.checkCancellation()
        let vae = try await makeCodec()
        var pcm = try await vae.decode(latents) { ready, total in
            await progress(.renderingAudio(frames: ready, totalFrames: total))
        }
        if let samples = audio.sourceSamples { pcm = Array(pcm.prefix(samples * 2)) }
        try Task.checkCancellation()
        await progress(.saving)
        try Task.checkCancellation()
        try MusicRenderIO.writeTake(pcm: pcm, channels: 2, to: destination, sampleRate: MobileAudioGeometry.sampleRate,
                                    format: format)
    }

    private func silenceLatent() throws -> [Float] {
        let reader = try SafetensorsReader(url: files.model.appending(path: "dit/silence_latent.safetensors"))
        let key = reader.keys.contains("silence_latent") ? "silence_latent" : "silenceLatent"
        let shape = try reader.shape(of: key)
        guard shape.count == 3, shape[0] == 1, shape[1] > 0, shape[2] == MobileAudioGeometry.latentWidth else {
            throw NativeEngineError.generationFailed("Invalid silence latent.")
        }
        return try reader.floats(key)
    }

    private func prepareAudio(_ request: GenerationParameters, preset: MobilePreset,
                              progress: @Sendable (GenerationProgress) async -> Void) async throws -> AudioConditioning {
        guard GenerationMode.studioModes.contains(request.mode) else {
            throw NativeEngineError.generationFailed("The selected task is unavailable on iPhone and iPad.")
        }
        if request.mode == .text2music { return AudioConditioning() }
        var audio = AudioConditioning()
        await progress(.preparing(message: "Preparing the audio encoder"))
        try Task.checkCancellation()
        let vae = try await makeCodec()
        if request.mode.requiresSourceAudio {
            guard let url = request.sourceAudioURL else {
                throw NativeEngineError.generationFailed("Choose a source recording for this task.")
            }
            await progress(.preparing(message: "Reading the source recording"))
            let clip = try MobileAudioGeometry.decode(url, preset: preset, padToPreset: false)
            if request.mode == .cover, clip.duration + 1 / Double(MobileAudioGeometry.sampleRate) < MobileAudioGeometry.coverMinimumSeconds {
                throw NativeEngineError.generationFailed("Choose a source with at least 0.2 seconds of audio.")
            }
            if request.mode == .repaint {
                // Allow up to one sample for a fractional source rate conversion.
                let end = clip.duration + 1 / Double(MobileAudioGeometry.sampleRate)
                guard let range = request.repaintMaskRanges.first, range.end <= end else {
                    throw NativeEngineError.generationFailed("The repaint range extends past the decoded recording.")
                }
            }
            await progress(.preparing(message: "Encoding the source recording"))
            audio.source = try await encode(clip, using: vae)
            audio.sourceFrames = clip.latentFrames
            audio.sourceSamples = clip.decodedSamples
        }
        if let url = request.referAudioURL {
            await progress(.preparing(message: "Reading the reference recording"))
            let clip = try MobileAudioGeometry.decode(url, preset: preset, padToPreset: false)
            await progress(.preparing(message: "Encoding the reference recording"))
            audio.reference = try await encode(clip, using: vae)
        } else if request.mode.requiresReferAudio {
            throw NativeEngineError.generationFailed("Choose a reference recording for this task.")
        }
        return audio
    }

    private func encode(_ clip: MobileAudioGeometry.Clip, using vae: CoreAIAudioVAE) async throws -> [Float] {
        try Task.checkCancellation()
        let encoded = try await vae.encode(clip.pcm)
        guard encoded.count == clip.latentFrames * MobileAudioGeometry.latentWidth else {
            throw MobileAudioError.invalidLatent
        }
        return encoded
    }

    private func encode(_ request: GenerationParameters) async throws -> Brief {
        let tokenizer = try Qwen3Tokenizer.textEncoder(baseDir: files.shared)
        let text = try await CoreAITextEncoder(packageURL: files.shared.appending(path: "CoreAI/text/CoreAITextEncoder"),
                                                weightsURL: files.shared.appending(path: "text/text_weights.safetensors"))
        let (caption, lyrics) = try await CoreAIRenderSteps.encode(request, tokenizer: tokenizer, text: text)
        var brief = Brief(caption: caption, lyrics: lyrics)
        if CoreAIRenderSteps.releasesCover(request) {
            brief.releaseCaption = try await CoreAIRenderSteps.encodeCaption(
                request, instruction: MusicRenderIO.textToMusicInstruction, tokenizer: tokenizer, text: text)
        }
        return brief
    }

    private func condition(_ brief: Brief, audio: AudioConditioning, silence: [Float], mode: GenerationMode,
                           preset: MobilePreset) async throws -> ([Float], ([Float], [Float]?), ([Float], [Float]?)?) {
        let model = try await CoreAIConditioner(packageURL: files.model.appending(path: "CoreAI/dit/CoreAIConditioner"),
                                                weightsURL: files.model.appending(path: "dit/dit_weights.safetensors"))
        let source: [Float]
        switch mode {
        case .cover:
            guard let sourceAudio = audio.source else { throw MobileAudioError.invalidLatent }
            // The slot past the clip holds the model's silence, as upstream pads its tokenizer, never encoded zeros.
            let filled = try MobileAudioGeometry.filled(sourceAudio, with: silence, frames: preset.frames)
            source = try await model.coverHints(source: filled, silence: silence)
        case .repaint:
            guard let sourceAudio = audio.source else { throw MobileAudioError.invalidLatent }
            source = try MobileAudioGeometry.filled(sourceAudio, with: silence, frames: preset.frames)
        default:
            source = try MobileAudioGeometry.tiledLatent(silence, frames: preset.frames)
        }
        let timbre = try MobileAudioGeometry.tiledLatent(audio.reference ?? silence, frames: MobileAudioGeometry.referenceFrames)
        let conditioning = try await CoreAIRenderSteps.condition(variant: profile.variant, text: (brief.caption, brief.lyrics),
                                                                 timbre: timbre, conditioner: model)
        // Upstream's non-cover branch: the text-to-music caption with the same lyrics and reference timbre.
        var release: ([Float], [Float]?)?
        if let caption = brief.releaseCaption {
            release = try await CoreAIRenderSteps.condition(variant: profile.variant, text: (caption, brief.lyrics),
                                                            timbre: timbre, conditioner: model)
        }
        return (source, conditioning, release)
    }

    private func denoise(_ request: GenerationParameters, preset: MobilePreset, source: [Float], context: [Float],
                         conditioning: ([Float], [Float]?), release: CoreAIRenderSteps.CoverRelease?, identity: String,
                         onSpecialization: (@Sendable (DecoderSpecialization) async -> Void)?,
                         progress: @escaping @Sendable (GenerationProgress) async -> Void) async throws -> [Float] {
        let load = {
            try await CoreAIDecoder(packageURL: decoders.appending(path: "\(preset.rawValue)s"),
                                    weightsURL: checkpoint, adapterURL: adapter?.url, adapterModel: profile.variant,
                                    baseIdentity: identity, blockExecution: compute == .gpu ? .mappedGPU : .mappedCPU,
                                    pairedGuidance: Self.usesPairedGuidance(profile: profile, adapter: adapter),
                                    onSpecialization: onSpecialization)
        }
        // A version the decoder can't use is reported as the sound's problem, with its names.
        let decoder: CoreAIDecoder
        if let adapter { decoder = try await adapter.binding(load) } else { decoder = try await load() }
        return try await CoreAIRenderSteps.sample(request, variant: profile.variant, decoder: decoder, source: source, context: context,
                                                  conditioning: conditioning, release: release, progress: progress)
    }

    private func makeCodec() async throws -> CoreAIAudioVAE {
        try await CoreAIAudioVAE(packageURL: files.shared.appending(path: "CoreAI/vae/CoreAIAudioVAE"),
                                 weightsURL: files.shared.appending(path: "vae/vae_weights.safetensors"), chunkFrames: 25)
    }
}
#endif
