#if DEBUG
import AVFoundation
import Foundation

/// A debug-only stand-in for the music model, so Generate and its finish can be checked on a Mac
/// without one. Launch with `--ui-demo-render`, alone or with `--ui-layout-audit`. Compose then
/// offers a normal Generate, and the draft moves through the same view-model states and UI as a
/// real render: about eight seconds of passes, then 15 seconds of synthesised tones saved as an
/// ordinary take that plays, appears in Library and can be dragged to Mix.
enum DemoRender {
    static var isEnabled: Bool { ProcessInfo.processInfo.arguments.contains("--ui-demo-render") }
    static let seconds = 15.0
    private static let sampleRate = 48_000.0
    /// A session with a temporary track library (the layout audit, the sound demo) keeps its demo takes out of the
    /// real library too, or they'd be left there with nothing pointing at them. The render check's Generated folder
    /// is already in its isolated home. The sound demo's folder shares its prefix, so its own clean-up removes it.
    static let takes = CantisApp.usesTemporaryStorage && !CantisApp.isRenderCheck
        ? FileManager.default.temporaryDirectory.appending(path: "Cantis-Demo-\(CantisApp.isSoundDemo ? "Sounds-Takes" : "Takes")-\(UUID())",
                                                           directoryHint: .isDirectory)
        : FileUtilities.generatedAudioDirectory

    /// Progress events in the engine's shape. Cancelling the consumer stops the render and removes
    /// anything it wrote.
    static func stream(for request: GenerationParameters, directory: URL = takes,
                       format: TakeAudioFormat = StoragePreferences.current.takes,
                       pass: Duration = .milliseconds(850)) -> AsyncThrowingStream<GenerationProgress, Error> {
        let (stream, continuation) = AsyncThrowingStream<GenerationProgress, Error>.makeStream()
        let seed = UInt64(truncatingIfNeeded: request.seed ?? 0)
        let render = Task.detached(priority: .userInitiated) {
            do {
                continuation.yield(.preparing(message: "Loading models..."))
                try await Task.sleep(for: pass / 2)
                let passes = 8
                for current in 1...passes {
                    try await Task.sleep(for: pass)
                    continuation.yield(.step(current: current, total: passes))
                }
                // The engine reports decoded audio in 25 Hz latent frames.
                let frames = Int(seconds * 25)
                for quarter in 1...4 {
                    try await Task.sleep(for: pass / 4)
                    continuation.yield(.renderingAudio(frames: frames * quarter / 4, totalFrames: frames))
                }
                continuation.yield(.saving)
                let url = try writeTones(seed: seed, in: directory, format: format)
                // A cancel can land after the check, so a take nobody will receive is removed too.
                guard !Task.isCancelled, case .enqueued = continuation.yield(.completed(audioURL: url)) else {
                    try? FileManager.default.removeItem(at: url)
                    throw CancellationError()
                }
                continuation.finish()
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { _ in render.cancel() }
        return stream
    }

    /// Four bars of a plucked arpeggio over a sustained bass, in a key chosen by the seed.
    static func writeTones(seed: UInt64, in directory: URL, format: TakeAudioFormat = .standard) throws -> URL {
        let frameCount = Int(seconds * sampleRate)
        var left = [Float](repeating: 0, count: frameCount)
        var right = [Float](repeating: 0, count: frameCount)
        let roots = [57, 60, 62, 64, 65, 67]
        let key = roots[Int(seed % UInt64(roots.count))]
        // I–vi–IV–V or I–V–vi–IV, each a major or minor triad above its root.
        let progressions = [[(0, true), (9, false), (5, true), (7, true)], [(0, true), (7, true), (9, false), (5, true)]]
        let chords = progressions[Int((seed / 7) % 2)]
        let bar = seconds / Double(chords.count)
        let step = bar / 8

        func frequency(_ note: Int) -> Double { 440 * pow(2, Double(note - 69) / 12) }
        func add(_ note: Int, at start: Double, length: Double, decay: Double, level: Float, pan: Float, harmonic: Double) {
            let first = Int(start * sampleRate), count = min(Int(length * sampleRate), frameCount - first)
            guard count > 0 else { return }
            let omega = 2 * Double.pi * frequency(note) / sampleRate
            for index in 0..<count {
                let time = Double(index) / sampleRate
                let attack = min(1, time / 0.006)
                let release = min(1, Double(count - index) / (0.02 * sampleRate))
                let envelope = Float(attack * release * exp(-time * decay))
                let phase = omega * Double(index)
                let sample = Float(sin(phase) + harmonic * sin(2 * phase)) * envelope * level
                left[first + index] += sample * (1 - pan)
                right[first + index] += sample * (1 + pan)
            }
        }

        for (number, chord) in chords.enumerated() {
            let root = key + chord.0
            let triad = [root, root + (chord.1 ? 4 : 3), root + 7, root + 12]
            let start = Double(number) * bar
            add(root - 24, at: start, length: bar, decay: 0.6, level: 0.22, pan: 0, harmonic: 0.15)
            for (beat, voice) in [0, 1, 2, 3, 2, 1, 0, 2].enumerated() {
                add(triad[voice], at: start + Double(beat) * step, length: min(1.6, seconds - start - Double(beat) * step),
                    decay: 3.2, level: 0.16, pan: beat.isMultiple(of: 2) ? -0.35 : 0.35, harmonic: 0.3)
            }
        }
        let peak = max(left.map(abs).max() ?? 0, right.map(abs).max() ?? 0)
        let gain: Float = peak > 0 ? 0.8 / peak : 0
        let fade = Int(1.5 * sampleRate)

        var pcm = [Float](repeating: 0, count: frameCount * 2)
        for index in 0..<frameCount {
            let tail = Float(min(1, Double(frameCount - index) / Double(fade)))
            pcm[index * 2] = left[index] * gain * tail
            pcm[index * 2 + 1] = right[index] * gain * tail
        }
        let url = directory.appending(path: "generated-" + UUID().uuidString + "." + format.fileExtension)
        try AudioStorageEncoder.writeTake(pcm: pcm, channels: 2, sampleRate: Int(sampleRate), format: format, to: url)
        return url
    }
}
#endif
