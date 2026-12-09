import Accelerate
import Foundation

/// Prompt formatting and PCM export shared by both Cantis front ends.
enum MusicRenderIO {
    /// Mirrors upstream `_format_lyrics` (prompt_utils.py:27-29).
    static func formatLyrics(lyrics: String, language: String) -> String {
        let lang = language.isEmpty ? "unknown" : language
        return "# Languages\n\(lang)\n\n# Lyric\n\(lyrics)<|endoftext|>"
    }

    /// Upstream `TASK_INSTRUCTIONS["text2music"]`. Other modes use `GenerationMode.taskInstruction`.
    static let textToMusicInstruction = "Fill the audio semantic mask based on the given conditions:"

    /// Builds the `SFT_GEN_PROMPT` text input exactly as upstream
    /// (`acestep/constants.py:101-109` + `acestep/handler.py:_dict_to_meta_string` 920-944).
    ///
    /// Upstream `# Metas` is a structured key-value block, NOT a tag list:
    /// ```
    /// - bpm: <bpm or N/A>
    /// - timesignature: <ts or N/A>
    /// - keyscale: <ks or N/A>
    /// - duration: <int> seconds
    /// ```
    /// The model was SFT-trained on this exact form. We currently don't carry
    /// bpm/timesignature/keyscale through `GenerationParameters`, so they default to
    /// "N/A" (matching `_create_default_meta`). Tags are stylistic descriptors and
    /// belong with the caption — append them there rather than the metas block.
    static func formatTextPrompt(
        prompt: String,
        tags: [String],
        duration: TimeInterval,
        instruction: String = textToMusicInstruction
    ) -> String {
        var caption = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let tagsJoined = tags
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: ", ")
        if !tagsJoined.isEmpty {
            caption = caption.isEmpty ? tagsJoined : "\(caption), \(tagsJoined)"
        }
        if caption.isEmpty { return "" }   // caller falls back to nullConditionEmb

        let durStr = "\(Int(duration)) seconds"
        return """
        # Instruction
        \(instruction)

        # Caption
        \(caption)

        # Metas
        - bpm: N/A
        - timesignature: N/A
        - keyscale: N/A
        - duration: \(durStr)<|endoftext|>
        """
    }

    /// How many of `total` denoising steps a cover follows its source before switching to text-to-music
    /// conditioning: upstream `cover_steps = int(num_steps * audio_cover_strength)`, rounded down
    /// (`acestep/models/turbo/modeling_acestep_v15_turbo.py` `generate_audio`, and the base, SFT and MLX samplers).
    /// A strength outside 0...1 is held to it; one that isn't a number follows the source throughout.
    static func coverSteps(total: Int, strength: Double) -> Int {
        guard total > 0 else { return 0 }
        guard strength.isFinite else { return total }
        return Int(Double(total) * min(max(strength, 0), 1))
    }

    static func clampTokenLength(_ ids: [Int], max: Int) -> [Int] {
        ids.count > max ? Array(ids.prefix(max)) : ids
    }

    /// Reject silence, separation-level residue, and isolated clicks while allowing rests in a part.
    static func hasAudibleInstrument(_ audio: [Float], channels: Int, sampleRate: Int) -> Bool {
        guard channels > 0, sampleRate >= 20, audio.count >= channels, audio.allSatisfy(\.isFinite) else { return false }
        let window = (sampleRate / 20) * channels
        return audio.withUnsafeBufferPointer { samples in
            guard let start = samples.baseAddress else { return false }
            var peak: Float = 0
            vDSP_maxmgv(start, 1, &peak, vDSP_Length(samples.count))
            guard peak >= 0.018 else { return false }
            var activeWindows = 0
            for offset in stride(from: 0, to: samples.count - window / 2, by: window) {
                let count = min(window, samples.count - offset)
                var mean: Float = 0
                var power: Float = 0
                vDSP_meanv(start + offset, 1, &mean, vDSP_Length(count))
                vDSP_measqv(start + offset, 1, &power, vDSP_Length(count))
                if power - mean * mean >= 0.004 * 0.004 { activeWindows += 1 }
                if activeWindows >= 2 { return true }
            }
            return false
        }
    }

    // MARK: - Saving takes

    /// Saves a rendered take in `format` at `url`, whose extension must be `format.fileExtension`.
    static func writeTake(pcm floats: [Float], channels: Int, to url: URL, sampleRate: Int,
                          format: TakeAudioFormat) throws {
        guard floats.count <= Int(UInt32.max) else { throw AudioStorageError.invalidAudio }
        do {
            try AudioStorageEncoder.writeTake(pcm: floats, channels: channels, sampleRate: sampleRate, format: format, to: url)
        } catch AudioStorageError.invalidAudio {
            throw NativeEngineError.generationFailed("The generated audio has an invalid sample value or length.")
        }
    }
}
