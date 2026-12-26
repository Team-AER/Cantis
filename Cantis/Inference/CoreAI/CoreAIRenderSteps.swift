import Foundation

#if canImport(CoreAI)
@available(macOS 27.0, iOS 27.0, *)
enum CoreAIRenderSteps {
    /// What a cover switches to once it stops following its clip (upstream's "non-cover" branch): the conditioning
    /// built from the brief with the text-to-music task line, and context latents made from the silence latent.
    struct CoverRelease: Sendable {
        let context: [Float]
        let conditioning: ([Float], [Float]?)
    }

    static func encode(_ request: GenerationParameters, tokenizer: Qwen3Tokenizer,
                       text: CoreAITextEncoder) async throws -> ([Float], [Float16]) {
        let instruction = request.mode == .instrumentLayer ? request.instrumentLayer?.instruction : nil
        let captionHidden = try await encodeCaption(request, instruction: instruction ?? request.mode.taskInstruction,
                                                    tokenizer: tokenizer, text: text)
        let words = request.lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let instrumental = request.mode == .instrumentLayer && request.instrumentLayer != .vocals
        let defaultLyrics = instrumental ? "[Instrumental]" : "[verse]\n\n[chorus]"
        let lyrics = MusicRenderIO.formatLyrics(lyrics: words.isEmpty ? defaultLyrics : words, language: request.language)
        let lyricIDs = MusicRenderIO.clampTokenLength(tokenizer.encode(lyrics), max: 2048)
        let lyricEmbeddings = try await text.embed(lyricIDs)
        return (captionHidden, lyricEmbeddings)
    }

    /// The brief's caption, metas and the given task line through the text encoder.
    static func encodeCaption(_ request: GenerationParameters, instruction: String, tokenizer: Qwen3Tokenizer,
                              text: CoreAITextEncoder) async throws -> [Float] {
        let caption = MusicRenderIO.formatTextPrompt(prompt: request.prompt, tags: request.tags, duration: request.duration,
                                                     instruction: instruction)
        let captionIDs = MusicRenderIO.clampTokenLength(tokenizer.encode(caption), max: 256)
        return try await text.encode(captionIDs)
    }

    /// True when a cover stops following its clip before the last step, so the render needs a `CoverRelease`.
    static func releasesCover(_ request: GenerationParameters) -> Bool {
        request.mode == .cover && request.coverStrength.isFinite && request.coverStrength < 1
    }

    /// Upstream `non_cover_text_hidden_states`: the same caption and metas under the text-to-music task line
    /// (`conditioning_text.py`, `DEFAULT_DIT_INSTRUCTION`), with the brief's lyrics and the same reference timbre.
    /// Call it while the text encoder and conditioner are loaded.
    static func coverRelease(_ request: GenerationParameters, variant: DiTVariant, tokenizer: Qwen3Tokenizer,
                             text: CoreAITextEncoder, lyricEmbeddings: [Float16], timbre: [Float],
                             conditioner: CoreAIConditioner, context: [Float]) async throws -> CoverRelease {
        let caption = try await encodeCaption(request, instruction: MusicRenderIO.textToMusicInstruction,
                                              tokenizer: tokenizer, text: text)
        let conditioning = try await condition(variant: variant, text: (caption, lyricEmbeddings), timbre: timbre,
                                               conditioner: conditioner)
        return CoverRelease(context: context, conditioning: conditioning)
    }

    /// The decoder's context: each latent frame followed by a mask of ones, as upstream `prepare_condition` builds it
    /// for text-to-music and covers.
    static func context(for source: [Float]) -> [Float] {
        var context = [Float]()
        context.reserveCapacity(source.count * 2)
        let maskChannels = [Float](repeating: 1, count: 64)
        for start in stride(from: 0, to: source.count - source.count % 64, by: 64) {
            context.append(contentsOf: source[start..<(start + 64)])
            context.append(contentsOf: maskChannels)
        }
        return context
    }

    static func condition(variant: DiTVariant, text: ([Float], [Float16]),
                          timbre: [Float], conditioner: CoreAIConditioner) async throws -> ([Float], [Float]?) {
        let hidden = try await conditioner.condition(text: text.0, lyricEmbeddings: text.1, timbre: timbre)
        var unconditioned: [Float] = []
        if variant.respectsCFG {
            let null = try await conditioner.condition(text: [], lyricEmbeddings: [], timbre: [])
            unconditioned.reserveCapacity(hidden.count)
            for _ in 0..<(hidden.count / null.count) { unconditioned.append(contentsOf: null) }
        }
        return (hidden, variant.respectsCFG ? unconditioned : nil)
    }

    #if os(macOS)
    /// ACE-Step's double-band Haar DCW on the temporal axis of [frames, 64].
    /// After Euler, x_next - x_clean = next * velocity. Transform just that difference,
    /// folding the two 1/sqrt(2) factors into the gains, without another latent buffer.
    static func correctWaveletDrift(_ state: inout [Float], velocity: [Float], t: Float, next: Float,
                                    variant: DiTVariant) {
        guard variant.usesCFGDistillation, next > 0 else { return }
        let channels = 64
        let lowGain = 0.5 * next * t * 0.05
        let highGain = 0.5 * next * (1 - t) * 0.02
        for start in stride(from: 0, to: state.count, by: 2 * channels) {
            let paired = start + channels < state.count
            for i in start..<(start + channels) {
                let even = velocity[i]
                let odd = paired ? velocity[i + channels] : 0 // Right zero padding for odd frame counts.
                let low = (even + odd) * lowGain
                let high = (even - odd) * highGain
                state[i] += low + high
                if paired { state[i + channels] += low - high }
            }
        }
    }
    #endif

    static func sample(_ request: GenerationParameters, variant: DiTVariant, decoder: CoreAIDecoder,
                       source: [Float], context: [Float], conditioning: ([Float], [Float]?), release: CoverRelease? = nil,
                       progress: @Sendable (GenerationProgress) async -> Void) async throws -> [Float] {
        let frames = source.count / 64
        var (hidden, unconditioned) = conditioning
        var context = context
        // The conditioner supplies the same learned null token at every unconditional position.
        let nullToken = decoder.usesPairedGuidance ? unconditioned.map { Array($0.prefix(2048)) } : nil
        let schedule = try buildFlowSchedule(numSteps: request.numSteps, maxSteps: variant.maxNumSteps, shift: request.scheduleShift)
        var guidance = AdaptivePromptGuidance()
        let noise = DiffusionNoise.samples(count: frames * 64, seed: request.seed)
        var state = noise
        let repaint = request.mode == .repaint
        let mask = repaint ? RepaintEnvelope(ranges: request.repaintMaskRanges, frames: frames, fade: request.repaintCrossfadeFrames) : nil
        let cutoff = Int((Double(schedule.count) * request.repaintInjectionRatio).rounded())
        // Upstream follows the clip for the first `cover_steps` steps, then switches once to the non-cover branch.
        let coverSteps = release == nil ? schedule.count
            : MusicRenderIO.coverSteps(total: schedule.count, strength: request.coverStrength)
        if let release, release.context.count != context.count || (release.conditioning.1 == nil) != (unconditioned == nil) {
            throw NativeEngineError.generationFailed("The cover’s text-to-music conditioning doesn’t match the clip’s.")
        }
        for (index, t) in schedule.enumerated() {
            try Task.checkCancellation()
            if let release, index == coverSteps {
                (hidden, unconditioned) = release.conditioning
                context = release.context
            }
            let prediction = try await decoder.predictions(latent: state, context: context, conditioning: hidden,
                nullToken: nullToken, timestep: t, frames: frames, conditionTokens: hidden.count / 2048)
            var velocity = prediction.conditional
            guard velocity.count == state.count else { throw NativeEngineError.generationFailed("The decoder returned an incompatible latent.") }
            if let unconditioned {
                let alternate: [Float]
                if let joint = prediction.unconditional { alternate = joint }
                else {
                    alternate = try await decoder.predict(latent: state, context: context, conditioning: unconditioned,
                        timestep: t, frames: frames, conditionTokens: unconditioned.count / 2048)
                }
                guard alternate.count == velocity.count else { throw NativeEngineError.generationFailed("The CFG decoder returned a mismatched latent.") }
                velocity = guidance.apply(conditional: velocity, unconditional: alternate, scale: Float(request.cfgScale))
            }
            let next = index + 1 == schedule.count ? 0 : schedule[index + 1]
            for i in state.indices { state[i] -= velocity[i] * (t - next) }
            #if os(macOS)
            correctWaveletDrift(&state, velocity: velocity, t: t, next: next, variant: variant)
            #endif
            if let mask, index < cutoff {
                for i in state.indices where !mask.hard[i / 64] { state[i] = next * noise[i] + (1 - next) * source[i] }
            }
            await progress(.step(current: index + 1, total: schedule.count))
        }
        if let mask, request.repaintCrossfadeFrames > 0 {
            for i in state.indices {
                let amount = mask.soft[i / 64]
                state[i] = amount * state[i] + (1 - amount) * source[i]
            }
        }
        return state
    }

}
#endif
