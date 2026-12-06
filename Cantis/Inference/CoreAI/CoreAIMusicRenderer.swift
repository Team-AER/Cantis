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

    static func load(from weights: URL, variant: DiTVariant, builtin: Bool, adapter: URL?,
                     support: URL = FileUtilities.appSupportDirectory) async throws -> Self? {
        #if canImport(CoreAI)
        if #available(macOS 27.0, *),
           let root = packageRoot(for: weights, variant: variant, builtin: builtin, support: support) {
            let runtime = try await CoreAIMusicRenderer(weights: weights, root: root, variant: variant, adapter: adapter)
            return Self { request, directory, format, progress in
                try await runtime.render(request, directory: directory, format: format, progress: progress)
            }
        }
        #endif
        return nil
    }
}

#if canImport(CoreAI)
@available(macOS 27.0, *)
private actor CoreAIMusicRenderer {
    let text: CoreAITextEncoder
    let conditioner: CoreAIConditioner
    let decoder: CoreAIDecoder
    let vae: CoreAIAudioVAE
    let tokenizer: Qwen3Tokenizer
    let silence: [Float]
    let variant: DiTVariant

    init(weights: URL, root: URL, variant: DiTVariant, adapter: URL?) async throws {
        self.variant = variant
        let ditURL = weights.appendingPathComponent("dit/dit_weights.safetensors")
        text = try await CoreAITextEncoder(packageURL: root.appendingPathComponent("text/CoreAITextEncoder"),
                                            weightsURL: weights.appendingPathComponent("text/text_weights.safetensors"))
        conditioner = try await CoreAIConditioner(packageURL: root.appendingPathComponent("dit/CoreAIConditioner"), weightsURL: ditURL)
        decoder = try await CoreAIDecoder(packageURL: root.appendingPathComponent("dit/CoreAIDecoder"), weightsURL: ditURL,
                                          adapterURL: adapter, baseIdentity: SoundTrainingRun.baseIdentity(weights))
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

    func render(_ request: GenerationParameters, directory: URL, format: TakeAudioFormat,
                progress: @Sendable (GenerationProgress) -> Void) async throws -> URL {
        try Task.checkCancellation()
        progress(.preparing(message: "Preparing audio…"))
        guard request.duration.isFinite, request.duration > 0, request.duration <= 600 else {
            throw NativeEngineError.generationFailed("Choose a length or source clip of up to ten minutes.")
        }
        var timbre = tiled(silence, frames: 750)
        let source: [Float]
        switch request.mode {
        case .text2music, .extract:
            source = tiled(silence, frames: max(1, Int(request.duration * 25)))
            if request.mode == .extract { timbre = try await tiled(encodeSource(request.referAudioURL), frames: 750) }
        case .cover:
            let encoded = try await encodeSource(request.sourceAudioURL)
            let aligned = (encoded.count / (64 * 5)) * (64 * 5)
            guard aligned > 0 else { throw NativeEngineError.generationFailed("Choose at least 0.2 seconds of audio for a cover.") }
            source = try await conditioner.coverHints(source: Array(encoded.prefix(aligned)))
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
        var context = [Float]()
        context.reserveCapacity(frames * 128)
        let maskChannels = [Float](repeating: 1, count: 64)
        for start in stride(from: 0, to: source.count, by: 64) {
            context.append(contentsOf: source[start..<(start + 64)])
            context.append(contentsOf: maskChannels)
        }

        progress(.preparing(message: "Encoding the prompt and lyrics…"))
        let encoded = try await CoreAIRenderSteps.encode(request, tokenizer: tokenizer, text: text)
        let conditioning = try await CoreAIRenderSteps.condition(variant: variant, text: encoded, timbre: timbre,
                                                                 conditioner: conditioner)
        let state = try await CoreAIRenderSteps.sample(request, variant: variant, decoder: decoder, source: source,
                                                       context: context, conditioning: conditioning, progress: progress)
        try Task.checkCancellation()
        let audio = try await vae.decode(state) { ready, total in
            progress(.renderingAudio(frames: ready, totalFrames: total))
        }
        try Task.checkCancellation()
        if request.mode == .instrumentLayer, let instrument = request.instrumentLayer,
           !MusicRenderIO.hasAudibleInstrument(audio, channels: 2, sampleRate: 48_000) {
            throw NativeEngineError.generationFailed("Redraw didn’t generate audible \(instrument.rawValue). Try a different description or seed.")
        }
        progress(.saving)
        let url = directory.appendingPathComponent("generated-" + UUID().uuidString + "." + format.fileExtension)
        try NativeInferenceEngine.writeTake(pcm: audio, channels: 2, to: url, sampleRate: 48_000, format: format)
        return url
    }
}
#endif
