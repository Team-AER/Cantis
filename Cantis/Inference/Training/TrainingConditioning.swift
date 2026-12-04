import Foundation
import MLX
import MLXNN

/// Frozen ACE-Step conditioning used to prepare local training examples.
enum TrainingConditioning {
    static func encode(
        request: GenerationParameters,
        dit: ACEStepDiT,
        textEncoder: Qwen3EncoderModel,
        textTokenizer: Qwen3Tokenizer,
        timbreLatent: MLXArray
    ) -> (hidden: MLXArray, mask: MLXArray) {
        // ── Text branch (caption + tags) ─────────────────────────────────────
        let textPrompt = NativeInferenceEngine.formatTextPrompt(
            prompt: request.prompt, tags: request.tags, duration: request.duration
        )
        let textTokens = NativeInferenceEngine.clampTokenLength(textTokenizer.encode(textPrompt), max: 256)
        var textBranch: (hidden: MLXArray, mask: MLXArray)? = nil
        if !textTokens.isEmpty {
            let textHidden = textEncoder.encode(MLXArray(textTokens.map(Int32.init), [1, textTokens.count]))               // [1, S_text, 1024]
            let textProjected = dit.textProjector(textHidden)          // [1, S_text, 2048]
            let textMask = MLXArray.ones([1, textTokens.count]).asType(.int32)
            textBranch = (textProjected, textMask)
        }

        // ── Lyric branch ──────────────────────────────────────────────────────
        // Always emit a lyric branch — empty lyrics produce garbled audio because
        // the model expects structural section markers. Fall back to "[verse]\n\n[chorus]"
        // when the user clears the lyrics field, matching upstream behavior.
        let lyricsTrimmed = request.lyrics.trimmingCharacters(in: .whitespacesAndNewlines)
        let lyricsForModel = lyricsTrimmed.isEmpty ? "[verse]\n\n[chorus]" : lyricsTrimmed
        let lyricPrompt = NativeInferenceEngine.formatLyrics(lyrics: lyricsForModel, language: request.language)
        let lyricTokens = NativeInferenceEngine.clampTokenLength(textTokenizer.encode(lyricPrompt), max: 2048)
        var lyricBranch: (hidden: MLXArray, mask: MLXArray)? = nil
        if !lyricTokens.isEmpty {
            let lyricEmbeds = textEncoder.embed(MLXArray(lyricTokens.map(Int32.init), [1, lyricTokens.count]))         // [1, S_lyric, 1024]
            let lyricEncoded = dit.lyricEncoder(lyricEmbeds)      // [1, S_lyric, 2048]
            let lyricMask = MLXArray.ones([1, lyricTokens.count]).asType(.int32)
            lyricBranch = (lyricEncoded, lyricMask)
        }

        // ── Timbre branch ────────────────────────────────────────────────────
        // Upstream `conditioning_batch.py:66-67` injects 30s of silence audio when
        // no reference audio is supplied; `conditioning_embed.py:46-49` substitutes
        // `silence_latent[:, :750, :]`. For Extract / Cover we instead pass in the
        // VAE-encoded reference audio's first 750 frames (i.e. `timbreLatent` from
        // `prepareModeInputs`).
        let timbrePooled = dit.timbreEncoder(timbreLatent)             // [1, encoderHiddenSize]
        let timbreHidden = timbrePooled.reshaped([1, 1, dit.config.encoderHiddenSize])
        let timbreMask   = MLXArray.ones([1, 1]).asType(.int32)

        // ── Pack — exactly the upstream order in AceStepConditionEncoder.forward
        // (modeling_acestep_v15_turbo.py:1556-1557): pack(lyric, timbre), then
        // pack(result, text). For text-only or lyric-only requests we still include
        // timbre — that is what upstream does for plain text2music.
        // We retain the packed key-padding mask for the DiT cross-attention
        // (modeling_acestep_v15_turbo.py:516).
        switch (lyricBranch, textBranch) {
        case let (.some(l), .some(t)):
            let (lt, ltMask)  = PackSequences.pack(l.hidden, timbreHidden, l.mask, timbreMask)
            let (packed, mk)  = PackSequences.pack(lt, t.hidden, ltMask, t.mask)
            return (packed, mk)
        case let (.some(l), .none):
            let (packed, mk)  = PackSequences.pack(l.hidden, timbreHidden, l.mask, timbreMask)
            return (packed, mk)
        case let (.none, .some(t)):
            let (packed, mk)  = PackSequences.pack(timbreHidden, t.hidden, timbreMask, t.mask)
            return (packed, mk)
        case (.none, .none):
            // null_condition_emb is `[1, 1, hiddenSize]` — single valid position.
            let mk = MLXArray.ones([1, dit.nullConditionEmb.shape[1]]).asType(.int32)
            return (dit.nullConditionEmb, mk)
        }
    }
}
