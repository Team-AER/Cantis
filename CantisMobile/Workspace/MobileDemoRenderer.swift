#if DEBUG
import Foundation

/// A stand-in for the music model, for simulators and UI tests. Launched with `--ui-demo-render`, the studio
/// behaves as if a model is installed and Generate runs this renderer through the same state machine, progress
/// reporting and take storage as `MobileSFTRenderer`: 60 denoising steps, then a decode phase, then a real WAV
/// of a short chord sequence written where a real take's audio goes. `--ui-demo-render-seconds N` changes how
/// long it takes (8 seconds by default), and `--ui-demo-render-saving N` holds the save for N more seconds, as a
/// slow disk would. The file is compiled only in Debug builds, so Release cannot reach it.
struct MobileDemoRenderer: Sendable {
    static let flag = "--ui-demo-render"
    static let secondsFlag = "--ui-demo-render-seconds"
    static let savingFlag = "--ui-demo-render-saving"
    static let steps = 60

    /// The time the render takes, excluding synthesis and the WAV write.
    let seconds: Double
    /// Extra time spent saving the take.
    var savingSeconds = 0.0

    /// The demo renderer named by the launch arguments, if any.
    static func fromLaunchArguments(_ arguments: [String] = ProcessInfo.processInfo.arguments) -> Self? {
        guard arguments.contains(flag) else { return nil }
        var seconds = 8.0
        if let index = arguments.firstIndex(of: secondsFlag), arguments.indices.contains(index + 1),
           let value = Double(arguments[index + 1]), value.isFinite, value >= 0 {
            seconds = min(value, 600)
        }
        var saving = 0.0
        if let index = arguments.firstIndex(of: savingFlag), arguments.indices.contains(index + 1),
           let value = Double(arguments[index + 1]), value.isFinite, value >= 0 {
            saving = min(value, 60)
        }
        return Self(seconds: seconds, savingSeconds: saving)
    }

    static var isEnabled: Bool { fromLaunchArguments() != nil }

    func render(_ request: GenerationParameters, preset: MobilePreset, to destination: URL, format: TakeAudioFormat,
                progress: @escaping @Sendable (GenerationProgress) async -> Void) async throws {
        // The same phases, in the same order, as the real renderer reports them.
        for message in ["Encoding prompt", "Conditioning", "Loading denoiser"] {
            try Task.checkCancellation()
            await progress(.preparing(message: message))
            try await pause(0.02)
        }
        for step in 1...Self.steps {
            try Task.checkCancellation()
            await progress(.step(current: step, total: Self.steps))
            try await pause(0.72 / Double(Self.steps))
        }
        try Task.checkCancellation()
        await progress(.preparing(message: "Preparing audio decoder"))
        try await pause(0.04)
        let chunk = 25
        let total = preset.frames
        var ready = 0
        while ready < total {
            try Task.checkCancellation()
            ready = min(total, ready + chunk)
            await progress(.renderingAudio(frames: ready, totalFrames: total))
            try await pause(0.12 * Double(chunk) / Double(total))
        }
        try Task.checkCancellation()
        await progress(.saving)
        if savingSeconds > 0 { try await Task.sleep(for: .seconds(savingSeconds)) }
        var pcm = Self.synthesize(seconds: preset.rawValue, seed: request.seed ?? 0)
        // Like a real take from a clip, the demo is as long as the clip rather than its slot.
        if request.mode == .cover || request.mode == .repaint {
            pcm = Array(pcm.prefix(Int(request.duration * Double(MobileAudioGeometry.sampleRate)) * 2))
        }
        try Task.checkCancellation()
        try MusicRenderIO.writeTake(pcm: pcm, channels: 2, to: destination, sampleRate: MobileAudioGeometry.sampleRate,
                                    format: format)
    }

    /// Sleeps for `share` of the configured time. Cancellation ends the sleep at once.
    private func pause(_ share: Double) async throws {
        let duration = seconds * share
        guard duration > 0 else { return }
        try await Task.sleep(for: .seconds(duration))
    }

    /// Interleaved stereo at 48 kHz: a I–V–vi–IV pad with a plucked arpeggio over it. The seed picks the key,
    /// so different takes sound different.
    static func synthesize(seconds: Int, seed: Int) -> [Float] {
        let rate = Double(MobileAudioGeometry.sampleRate)
        let frames = seconds * MobileAudioGeometry.sampleRate
        let root = 48 + Int(UInt64(bitPattern: Int64(seed)) % 7)
        // Semitones above the key's root for each chord: I, V, vi, IV.
        let chords: [[Int]] = [[0, 4, 7], [7, 11, 14], [9, 12, 16], [5, 9, 12]]
        let chordLength = 2.0
        let noteLength = 0.25
        func frequency(_ midi: Int) -> Double { 440 * pow(2, Double(midi - 69) / 12) }

        var pcm = [Float](repeating: 0, count: frames * 2)
        for frame in 0..<frames {
            let time = Double(frame) / rate
            let chordIndex = Int(time / chordLength) % chords.count
            let chord = chords[chordIndex]
            let inChord = time.truncatingRemainder(dividingBy: chordLength)
            let swell = min(1, inChord / 0.08) * (0.6 + 0.4 * exp(-inChord * 1.5))

            var left = 0.0
            var right = 0.0
            for (voice, interval) in chord.enumerated() {
                let tone = sin(2 * .pi * frequency(root + interval) * time) * 0.09 * swell
                left += tone * (voice == 0 ? 0.6 : 1)
                right += tone * (voice == 2 ? 0.6 : 1)
            }

            let noteIndex = Int(time / noteLength)
            let inNote = time.truncatingRemainder(dividingBy: noteLength)
            let pattern = [0, 1, 2, 1]
            let pitch = root + 12 + chord[pattern[noteIndex % pattern.count]]
            let phase = 2 * .pi * frequency(pitch) * time
            let pluck = (sin(phase) + 0.3 * sin(2 * phase)) * 0.16 * min(1, inNote / 0.004) * exp(-inNote * 9)
            let pan = noteIndex.isMultiple(of: 2) ? 0.35 : 0.65
            left += pluck * (1 - pan) * 2
            right += pluck * pan * 2

            // Fade in and out so the take starts and ends without a click.
            let edge = min(1, time / 0.05, (Double(seconds) - time) / 0.4)
            pcm[frame * 2] = Float(left * edge)
            pcm[frame * 2 + 1] = Float(right * edge)
        }
        return pcm
    }
}
#endif
