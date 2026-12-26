import Foundation

/// Keeps the generation coordinator buildable on the macOS 26 SDK.
struct MusicRenderer: Sendable {
    let render: @Sendable (GenerationParameters, URL, TakeAudioFormat, @Sendable (GenerationProgress) -> Void) async throws -> URL

    static var isAvailable: Bool {
        #if canImport(CoreAI)
        if #available(macOS 27.0, *) { return true }
        #endif
        return false
    }

    static let packages = ["text/CoreAITextEncoder", "dit/CoreAIConditioner", "dit/CoreAIDecoder", "vae/CoreAIAudioVAE"]

    static func packageRoot(for weights: URL, variant: DiTVariant, builtin: Bool,
                            support: URL = FileUtilities.appSupportDirectory) -> URL? {
        let fm = FileManager.default
        let roots = [CoreAIPackStore.active(for: weights, under: support)].compactMap { $0 } + [weights, weights.appendingPathComponent("CoreAI")] +
            (builtin ? [Bundle.main.resourceURL?.appendingPathComponent("CoreAI/" + variant.rawValue)].compactMap { $0 } : [])
        return roots.first { root in packages.allSatisfy { fm.fileExists(atPath: root.appendingPathComponent($0 + "/manifest.json").path) } }
    }

    static func validate(pack: URL, weights: URL, variant: DiTVariant) async throws {
        #if canImport(CoreAI)
        if #available(macOS 27.0, *) {
            _ = try await CoreAIMusicRenderer(weights: weights, root: pack, variant: variant, adapter: nil)
            return
        }
        #endif
        throw NativeEngineError.generationFailed("Core AI requires macOS 27 or later.")
    }

    /// `lowMemory` ("Use less memory") keeps only what each step needs: see `CoreAIMusicRenderer`. `adapter` is the
    /// personal sound version to render with; it must have been made for `variant` on these exact weights, or loading
    /// throws a `SoundAdapterError`.
    static func load(from weights: URL, variant: DiTVariant, builtin: Bool, adapter: SoundAdapterChoice?, lowMemory: Bool = false,
                     support: URL = FileUtilities.appSupportDirectory) async throws -> Self? {
        if variant == .flash {
            guard builtin, adapter == nil else {
                throw NativeEngineError.generationFailed("Flash requires its original weights and does not support personal sounds.")
            }
            let runtime = try await FlashRenderer.load(weights, lowMemory: lowMemory)
            return Self { request, directory, format, progress in
                try await runtime.render(request, directory: directory, format: format, progress: progress)
            }
        }
        #if canImport(CoreAI)
        if #available(macOS 27.0, *),
           let root = packageRoot(for: weights, variant: variant, builtin: builtin, support: support) {
            let runtime = try await CoreAIMusicRenderer(weights: weights, root: root, variant: variant, adapter: adapter,
                                                        lowMemory: lowMemory)
            return Self { request, directory, format, progress in
                try await runtime.render(request, directory: directory, format: format, progress: progress)
            }
        }
        #endif
        return nil
    }
}

#if canImport(CoreAI)
/// The four Core AI parts behind one render.
///
/// Normally every part stays loaded between takes. With `lowMemory` the text encoder and conditioner (about 2.6 GB)
/// load for the encoding step of each render and are released before sampling, and the decoder runs its blocks on the
/// CPU straight from the memory-mapped checkpoint. A Fast take then peaks near 5.6 GB rather than 9.6 GB, about 4 s
/// slower; mapping the blocks for the GPU saves nothing, as they are copied into GPU memory. A personal sound's small
/// adapter factors stay resident beside the mapped blocks, so "Use less memory" works with a sound too.
@available(macOS 27.0, *)
private actor CoreAIMusicRenderer {
    private var text: CoreAITextEncoder?
    private var conditioner: CoreAIConditioner?
    private let textPackage: URL
    private let textWeights: URL
    private let conditionerPackage: URL
    private let ditWeights: URL
    private let lowMemory: Bool
    let decoder: CoreAIDecoder
    let vae: CoreAIAudioVAE
    let tokenizer: Qwen3Tokenizer
    let silence: [Float]
    let variant: DiTVariant

    init(weights: URL, root: URL, variant: DiTVariant, adapter: SoundAdapterChoice?, lowMemory: Bool = false) async throws {
        self.variant = variant
        self.lowMemory = lowMemory
        let ditURL = weights.appendingPathComponent("dit/dit_weights.safetensors")
        // A render with a personal sound checks the version first, before any model part loads: its file is here, it
        // was made for this model, and on this checkpoint, whose identity is hashed off this actor once and remembered.
        var identity = ""
        if let adapter {
            guard adapter.model == variant else {
                throw SoundAdapterError.wrongModel(sound: adapter.soundName, version: adapter.versionName,
                                                   madeFor: adapter.model, render: variant)
            }
            guard FileManager.default.fileExists(atPath: adapter.url.path) else {
                throw SoundAdapterError.unavailable(sound: adapter.soundName, version: adapter.versionName)
            }
            identity = try await ModelIdentity.identity(of: ditURL)
            try adapter.check(baseIdentity: identity)
        }
        textPackage = root.appendingPathComponent("text/CoreAITextEncoder")
        textWeights = weights.appendingPathComponent("text/text_weights.safetensors")
        conditionerPackage = root.appendingPathComponent("dit/CoreAIConditioner")
        ditWeights = ditURL
        // Loading every part once checks the whole pack. Under "Use less memory" each is checked and let go in turn,
        // so the two are never in memory together.
        if lowMemory {
            try await Self.check(textPackage: textPackage, textWeights: textWeights)
            try await Self.check(conditionerPackage: conditionerPackage, weights: ditURL)
        } else {
            text = try await CoreAITextEncoder(packageURL: textPackage, weightsURL: textWeights)
            conditioner = try await CoreAIConditioner(packageURL: conditionerPackage, weightsURL: ditURL)
        }
        let decoderPackage = root.appendingPathComponent("dit/CoreAIDecoder")
        let execution: CoreAIDecoder.BlockExecution = lowMemory ? .mappedCPU : .resident
        if let adapter {
            // A version that can't be used fails as the sound's problem, never the pack's.
            decoder = try await adapter.binding {
                try await CoreAIDecoder(packageURL: decoderPackage, weightsURL: ditURL, adapterURL: adapter.url,
                                        adapterModel: variant, baseIdentity: identity, blockExecution: execution)
            }
        } else {
            decoder = try await CoreAIDecoder(packageURL: decoderPackage, weightsURL: ditURL, baseIdentity: "",
                                              blockExecution: execution)
        }
        vae = try await CoreAIAudioVAE(packageURL: root.appendingPathComponent("vae/CoreAIAudioVAE"),
                                        weightsURL: weights.appendingPathComponent("vae/vae_weights.safetensors"))
        tokenizer = try Qwen3Tokenizer.textEncoder(baseDir: weights)
        let reader = try SafetensorsReader(url: weights.appendingPathComponent("dit/silence_latent.safetensors"))
        let key = reader.keys.contains("silence_latent") ? "silence_latent" : "silenceLatent"
        let shape = try reader.shape(of: key)
        guard shape.count == 3, shape[0] == 1, shape[1] > 0, shape[2] == 64 else {
            throw NativeEngineError.generationFailed("The selected model’s silence latent must contain 64-channel frames.")
        }
        silence = try reader.floats(key)
    }

    private static func check(textPackage: URL, textWeights: URL) async throws {
        _ = try await CoreAITextEncoder(packageURL: textPackage, weightsURL: textWeights)
    }

    private static func check(conditionerPackage: URL, weights: URL) async throws {
        _ = try await CoreAIConditioner(packageURL: conditionerPackage, weightsURL: weights)
    }

    /// The text encoder and conditioner, loading them for this render if "Use less memory" released them.
    private func front() async throws -> (CoreAITextEncoder, CoreAIConditioner) {
        if text == nil { text = try await CoreAITextEncoder(packageURL: textPackage, weightsURL: textWeights) }
        if conditioner == nil { conditioner = try await CoreAIConditioner(packageURL: conditionerPackage, weightsURL: ditWeights) }
        guard let text, let conditioner else { throw NativeEngineError.generationFailed("The model didn’t load.") }
        return (text, conditioner)
    }

    /// Lets the text encoder and conditioner go once the brief is encoded, under "Use less memory".
    private func releaseFront() {
        guard lowMemory else { return }
        text = nil
        conditioner = nil
    }

    private func encodeSource(_ url: URL?) async throws -> [Float] {
        guard let url else { throw NativeEngineError.generationFailed("Choose an audio recording for this task.") }
        return try await vae.encode(AudioFileLoader.loadPCM(url: url))
    }

    private func tiled(_ source: [Float], frames: Int) -> [Float] {
        let count = frames * 64
        if source.count >= count { return Array(source.prefix(count)) }
        var output: [Float] = []
        output.reserveCapacity(count)
        while output.count < count { output.append(contentsOf: source.prefix(count - output.count)) }
        return output
    }

    /// The source latents, their context and the encoded brief: the steps that need the text encoder and conditioner.
    /// A cover that follows its clip only part of the way also gets its text-to-music conditioning here, while the
    /// two are loaded, so "Use less memory" never loads them twice.
    private func prepare(_ request: GenerationParameters, progress: @Sendable (GenerationProgress) -> Void) async throws
        -> (source: [Float], context: [Float], conditioning: ([Float], [Float]?), release: CoreAIRenderSteps.CoverRelease?) {
        // The parts are only referenced in here, so they really go when releaseFront lets them.
        defer { releaseFront() }
        let (text, conditioner) = try await front()
        var timbre = tiled(silence, frames: 750)
        let source: [Float]
        switch request.mode {
        case .text2music, .extract:
            source = tiled(silence, frames: max(1, Int(request.duration * 25)))
            if request.mode == .extract { timbre = try await tiled(encodeSource(request.referAudioURL), frames: 750) }
        case .cover:
            let encoded = try await encodeSource(request.sourceAudioURL)
            guard encoded.count >= 64 * 5 else { throw NativeEngineError.generationFailed("Choose at least 0.2 seconds of audio for a cover.") }
            source = try await conditioner.coverHints(source: encoded, silence: silence)
            if let reference = request.referAudioURL { timbre = try await tiled(encodeSource(reference), frames: 750) }
        case .repaint:
            source = try await encodeSource(request.sourceAudioURL)
        case .instrumentLayer:
            guard variant == .base, request.instrumentLayer != nil else {
                throw NativeEngineError.generationFailed("Choose an instrument and set up the Exploratory model to add a layer.")
            }
            source = try await encodeSource(request.sourceAudioURL)
        case .text2musicLM:
            throw NativeEngineError.generationFailed("Generation with LM hints is unavailable.")
        }

        let frames = source.count / 64
        guard frames > 0, frames <= 15_000, source.count == frames * 64 else {
            throw NativeEngineError.generationFailed("Choose a clip up to ten minutes long.")
        }
        let context = CoreAIRenderSteps.context(for: source)

        progress(.preparing(message: "Encoding the prompt and lyrics…"))
        let encoded = try await CoreAIRenderSteps.encode(request, tokenizer: tokenizer, text: text)
        let conditioning = try await CoreAIRenderSteps.condition(variant: variant, text: encoded, timbre: timbre,
                                                                 conditioner: conditioner)
        var release: CoreAIRenderSteps.CoverRelease?
        if CoreAIRenderSteps.releasesCover(request) {
            // Upstream builds the non-cover context from the silence latent, cut to the clip's length.
            release = try await CoreAIRenderSteps.coverRelease(request, variant: variant, tokenizer: tokenizer, text: text,
                                                               lyricEmbeddings: encoded.1, timbre: timbre,
                                                               conditioner: conditioner,
                                                               context: CoreAIRenderSteps.context(for: tiled(silence, frames: frames)))
        }
        return (source, context, conditioning, release)
    }

    func render(_ request: GenerationParameters, directory: URL, format: TakeAudioFormat,
                progress: @Sendable (GenerationProgress) -> Void) async throws -> URL {
        try Task.checkCancellation()
        progress(.preparing(message: "Preparing audio…"))
        guard request.duration.isFinite, request.duration > 0, request.duration <= 600 else {
            throw NativeEngineError.generationFailed("Choose a length or source clip of up to ten minutes.")
        }
        let (source, context, conditioning, release) = try await prepare(request, progress: progress)
        let state = try await CoreAIRenderSteps.sample(request, variant: variant, decoder: decoder, source: source,
                                                       context: context, conditioning: conditioning, release: release,
                                                       progress: progress)
        try Task.checkCancellation()
        let audio = try await vae.decode(state) { ready, total in
            progress(.renderingAudio(frames: ready, totalFrames: total))
        }
        try Task.checkCancellation()
        if request.mode == .instrumentLayer, let instrument = request.instrumentLayer,
           !MusicRenderIO.hasAudibleInstrument(audio, channels: 2, sampleRate: 48_000) {
            throw NativeEngineError.generationFailed("Redraw didn’t generate audible \(instrument.rawValue). Try a different description or seed.")
        }
        #if os(macOS)
        let finished = try TrebleRestoration.finish(audio, progress: progress)
        try Task.checkCancellation()
        #else
        let finished = audio
        #endif
        progress(.saving)
        let url = directory.appendingPathComponent("generated-" + UUID().uuidString + "." + format.fileExtension)
        try NativeInferenceEngine.writeTake(pcm: finished, channels: 2, to: url, sampleRate: 48_000, format: format)
        return url
    }
}
#endif
