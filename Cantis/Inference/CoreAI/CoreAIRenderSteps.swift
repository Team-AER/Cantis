import Foundation

#if canImport(CoreAI)
@available(macOS 27.0, iOS 27.0, *)
enum CoreAIRenderSteps {
    static func encode(_ request: GenerationParameters, tokenizer: Qwen3Tokenizer,
                       text: CoreAITextEncoder) async throws -> ([Float], [Float16]) {
        let caption: String
        if request.mode == .instrumentLayer, let layer = request.instrumentLayer {
            caption = MusicRenderIO.formatTextPrompt(prompt: request.prompt, tags: request.tags,
                                                    duration: request.duration, instruction: layer.instruction)
        } else {
            caption = MusicRenderIO.formatTextPrompt(prompt: request.prompt, tags: request.tags, duration: request.duration)
        }
        let words = request.lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let instrumental = request.mode == .instrumentLayer && request.instrumentLayer != .vocals
        let defaultLyrics = instrumental ? "[Instrumental]" : "[verse]\n\n[chorus]"
        let lyrics = MusicRenderIO.formatLyrics(lyrics: words.isEmpty ? defaultLyrics : words, language: request.language)
        let captionIDs = MusicRenderIO.clampTokenLength(tokenizer.encode(caption), max: 256)
        let lyricIDs = MusicRenderIO.clampTokenLength(tokenizer.encode(lyrics), max: 2048)
        let captionHidden = try await text.encode(captionIDs)
        let lyricEmbeddings = try await text.embed(lyricIDs)
        return (captionHidden, lyricEmbeddings)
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

    static func sample(_ request: GenerationParameters, variant: DiTVariant, decoder: CoreAIDecoder,
                       source: [Float], context: [Float], conditioning: ([Float], [Float]?),
                       progress: @Sendable (GenerationProgress) async -> Void) async throws -> [Float] {
        let frames = source.count / 64
        let (hidden, unconditioned) = conditioning
        // The conditioner supplies the same learned null token at every unconditional position.
        let nullToken = decoder.usesPairedGuidance ? unconditioned.map { Array($0.prefix(2048)) } : nil
        let schedule = try buildFlowSchedule(numSteps: request.numSteps, maxSteps: variant.maxNumSteps, shift: request.scheduleShift)
        var guidance = AdaptivePromptGuidance()
        let noise = DiffusionNoise.samples(count: frames * 64, seed: request.seed)
        var state = noise
        let repaint = request.mode == .repaint
        let mask = repaint ? RepaintEnvelope(ranges: request.repaintMaskRanges, frames: frames, fade: request.repaintCrossfadeFrames) : nil
        let cutoff = Int((Double(schedule.count) * request.repaintInjectionRatio).rounded())
        for (index, t) in schedule.enumerated() {
            try Task.checkCancellation()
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
