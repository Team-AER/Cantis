import Accelerate
import Foundation

/// Prompt formatting and PCM export shared by both Cantis front ends.
enum MusicRenderIO {
    /// Mirrors upstream `_format_lyrics` (prompt_utils.py:27-29).
    static func formatLyrics(lyrics: String, language: String) -> String {
        let lang = language.isEmpty ? "unknown" : language
        return "# Languages\n\(lang)\n\n# Lyric\n\(lyrics)<|endoftext|>"
    }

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
        instruction: String = "Fill the audio semantic mask based on the given conditions:"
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

    // MARK: - WAV Export

    static func writeWAV(pcm floats: [Float], channels: Int, to url: URL, sampleRate: Int) throws {
        guard !floats.isEmpty, floats.count <= (Int(UInt32.max) - 36) / 2,
              floats.allSatisfy(\.isFinite), channels > 0, floats.count % channels == 0 else {
            throw NativeEngineError.generationFailed("The generated audio has an invalid sample value or length.")
        }
        let dataSize = UInt32(floats.count * 2)

        var data = Data()

        func le32(_ v: UInt32) {
            var x = v.littleEndian
            withUnsafeBytes(of: &x) { data.append(contentsOf: $0) }
        }
        func le16(_ v: UInt16) {
            var x = v.littleEndian
            withUnsafeBytes(of: &x) { data.append(contentsOf: $0) }
        }

        data.append(contentsOf: "RIFF".utf8)
        le32(36 + dataSize)
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        le32(16); le16(1); le16(UInt16(channels))     // chunkSize, PCM, channels
        le32(UInt32(sampleRate))
        le32(UInt32(sampleRate * channels * 2))       // byteRate
        le16(UInt16(channels * 2)); le16(16)          // blockAlign, bitsPerSample
        data.append(contentsOf: "data".utf8)
        le32(dataSize)

        let peak = floats.reduce(0.0 as Float) { max($0, abs($1)) }
        let scale: Float = peak > 1.0 ? 1.0 / peak : 1.0
        for s in floats {
            let normalized = max(-1.0, min(1.0, s * scale))
            le16(UInt16(bitPattern: Int16(normalized * 32767)))
        }

        try data.write(to: url, options: .atomic)
    }
}
