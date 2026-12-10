import AVFoundation
import Foundation

#if DEBUG

/// Debug only: `--ui-render-check --ui-sound-check <turbo|sft|base>` tunes a personal sound on one built-in model and
/// renders with it, through the studio's own services, in the render check's isolated home (see `RenderCheck`).
///
/// It writes three synthetic recordings, adds them to a new sound in the session's `SoundLibraryStore`, and trains it
/// with `SoundTrainingService` (pausing once and resuming). It then renders through `NativeInferenceEngine` with the
/// new version twice at one seed, once without it, once more with "Use less memory", runs the Sounds page's listening
/// comparison, and asks for the sound on a model it isn't tuned for. Every result is a `RENDER CHECK SOUND` line;
/// the last one is `SOUND CHECK PASSED` or `SOUND CHECK FAILED`. The app quits when it finishes.
/// `--ui-sound-check-steps <n>` sets the updates (default 6) and `--ui-sound-check-seconds <n>` the take length
/// (default 15).
@MainActor
enum SoundCheck {
    static var model: DiTVariant? {
        value(after: "--ui-sound-check").flatMap(DiTVariant.init(rawValue:))
    }

    private static func value(after flag: String) -> String? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1) else { return nil }
        return arguments[index + 1]
    }

    private static let start = Date()
    private static var failures: [String] = []

    private static func say(_ line: String) {
        let stamp = String(format: "%.3f %8.2f s  ", Date().timeIntervalSince1970, Date().timeIntervalSince(start))
        RenderCheck.say("SOUND " + stamp + line)
    }

    private static func expect(_ condition: Bool, _ what: String) {
        say((condition ? "ok   " : "FAIL ") + what)
        if !condition { failures.append(what) }
    }

    static func run(engine: NativeInferenceEngine, training: SoundTrainingService, store: SoundLibraryStore,
                    settings: SettingsViewModel) async {
        guard CantisApp.isRenderCheck, let model else { return }
        let awake = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical], reason: "Sound check")
        defer { ProcessInfo.processInfo.endActivity(awake) }
        do {
            try await check(model, engine: engine, training: training, store: store, settings: settings)
        } catch {
            failures.append("\(error)")
            say("FAIL error \(String(reflecting: error)): \(error.localizedDescription)")
        }
        say(failures.isEmpty ? "SOUND CHECK PASSED" : "SOUND CHECK FAILED: " + failures.joined(separator: " | "))
        try? await Task.sleep(for: .seconds(1))
        exit(failures.isEmpty ? 0 : 1)
    }

    private static func check(_ model: DiTVariant, engine: NativeInferenceEngine, training: SoundTrainingService,
                              store: SoundLibraryStore, settings: SettingsViewModel) async throws {
        let steps = value(after: "--ui-sound-check-steps").flatMap(Int.init) ?? 6
        let seconds = value(after: "--ui-sound-check-seconds").flatMap(Double.init) ?? 15
        settings.lowMemoryMode = false
        guard settings.selectModel(model, engine: engine) else { throw CheckError("couldn’t select \(model.rawValue)") }
        await engine.checkStatus()
        say("model \(model.rawValue) (\(model.plainName)) at \(engine.activeModelDirectory.path), state \(engine.modelState)")
        expect(engine.canRenderSound(on: model), "the \(model.plainName) model and its Core AI pack are installed")

        // MARK: Tune
        let folder = try TemporaryWork.folder("sound-check")
        let clips = try [("Bright plucked arpeggio", 220.0), ("Low warm pad", 110.0), ("Glassy bell melody", 440.0)]
            .enumerated().map { index, item in
                (try writeRecording(to: folder.appending(path: "recording-\(index + 1).wav"), root: item.1, seed: index), item.0)
            }
        var sound = try await store.create(name: "Sound check \(model.plainName)")
        let issues = try await store.addClips(clips.map(\.0), to: sound.id)
        expect(issues.isEmpty, "three recordings added to the sound \(issues)")
        sound = try await store.project(sound.id)
        for (clip, caption) in zip(sound.clips, clips.map(\.1)) {
            try await store.edit(clip.id, in: sound.id, caption: caption, role: .training)
        }
        sound = try await store.project(sound.id)
        let request = SoundTrainingService.Request(
            projectID: sound.id, soundName: sound.name,
            clips: sound.trainingClips.map { SoundTrainingClip(url: store.clipURL($0, in: sound.id), caption: $0.caption,
                                                                excerptStart: $0.trainingStart) },
            clipRecords: sound.trainingClips.map { .init(id: $0.id, name: $0.originalName, caption: $0.caption) },
            outputDirectory: store.adapterDirectory(sound.id), model: model, steps: steps)
        say("PHASE tune-start \(steps) updates on \(model.rawValue)")
        let tuneStart = Date()
        training.start(request, store: store)
        expect(training.isBusy, "training started (\(training.message))")
        // Pause once, after the second update has started, then resume.
        let pauseAt = "update \(min(3, steps)) of \(steps)"
        while training.isBusy && !training.message.contains(pauseAt) { try await Task.sleep(for: .milliseconds(50)) }
        training.pause()
        while training.isBusy { try await Task.sleep(for: .milliseconds(100)) }
        say("paused: \(training.message)")
        let paused = SoundTrainingRun.resumeInfo(in: request.outputDirectory)
        expect(paused?.model == model, "the paused run remembers \(model.plainName) (\(String(describing: paused?.model)))")
        expect((paused?.completedSteps ?? 0) >= 1, "the pause kept \(paused?.completedSteps ?? 0) completed updates")
        var resumeRequest = request
        resumeRequest.model = .turbo == model ? .sft : .turbo   // The paused run's own model must win.
        say("PHASE tune-resume")
        training.resume(resumeRequest, store: store)
        while training.isBusy { try await Task.sleep(for: .milliseconds(100)) }
        let tuneSeconds = Date().timeIntervalSince(tuneStart)
        say("PHASE tune-end \(String(format: "%.1f", tuneSeconds)) s: \(training.message)")
        guard let pressed = training.lastPressing?.version else { throw CheckError("no version was pressed: \(training.message)") }
        sound = try await store.project(sound.id)
        let versionURL = store.versionURL(pressed.id, in: sound.id)
        let header = try SafetensorsReader(url: versionURL).metadata
        expect(pressed.model == model, "the version records \(model.plainName) (\(pressed.model.rawValue))")
        expect(header["format"] == SoundAdapter.format && header["model"] == model.rawValue,
               "the version file says \(header["format"] ?? "-") for \(header["model"] ?? "-")")
        expect(header["steps"] == String(steps), "the version completed \(header["steps"] ?? "-") of \(steps) updates")
        expect(header["baseIdentity"] == (try ModelIdentity.digest(of: engine.activeModelDirectory.appending(path: "dit/dit_weights.safetensors"))),
               "the version was made on the installed \(model.plainName) checkpoint")
        let losses = pressed.lossCurve
        expect(!losses.isEmpty && losses.allSatisfy(\.isFinite) && (pressed.finalLoss?.isFinite ?? false),
               "losses are finite: final \(pressed.finalLoss.map { String(format: "%.4f", $0) } ?? "-"), curve \(losses.map { String(format: "%.3f", $0) })")
        expect(sound.activeVersion(for: model)?.id == pressed.id, "the new version is the sound's active \(model.plainName) version")
        expect(SoundTrainingRun.resumeInfo(in: request.outputDirectory) == nil, "no paused run is left")

        // MARK: Render
        let selection = SoundSelection(project: sound, chosen: pressed.id) { store.versionURL($0, in: sound.id) }
        let parameters = GenerationParameters(prompt: "Bright plucked arpeggio over a low warm pad", lyrics: "", tags: ["ambient"],
                                              duration: seconds, variance: 0.5, seed: 424_242, variant: model)
        say("render settings: \(parameters.numSteps) steps, guidance \(parameters.cfgScale), shift \(parameters.scheduleShift)")
        func render(_ label: String, sound: SoundSelection?) async throws -> URL {
            try engine.selectSound(sound)
            say("PHASE render-start \(label)")
            let began = Date()
            var output: URL?
            for try await event in engine.generate(request: parameters, outputDirectory: folder, format: .uncompressed) {
                if case .completed(let url) = event { output = url }
            }
            guard let output else { throw CheckError("\(label) produced no audio") }
            // The engine finishes its bookkeeping just after the stream ends.
            await engine.drainPreview()
            say("PHASE render-end \(label) \(String(format: "%.1f", Date().timeIntervalSince(began))) s → \(output.lastPathComponent)")
            return output
        }
        let tunedA = try await render("with-version", sound: selection)
        let tunedB = try await render("with-version-again", sound: selection)
        let plain = try await render("without-version", sound: nil)
        let a = try samples(tunedA), b = try samples(tunedB), c = try samples(plain)
        expect(a.count == Int(seconds * 48_000) * 2, "the take is \(a.count / 2) stereo frames at 48 kHz")
        expect(a.allSatisfy(\.isFinite) && rms(a) > 1e-3, "the take is finite and audible (RMS \(String(format: "%.4f", rms(a))))")
        expect(a == b, "the same seed with the version renders identical audio twice (max difference \(maxDifference(a, b)))")
        expect(maxDifference(a, c) > 1e-2, "the version changes the audio (max difference \(maxDifference(a, c)), RMS of difference \(String(format: "%.4f", rmsDifference(a, c))))")

        settings.lowMemoryMode = true
        engine.unloadModels()
        let low = try await render("with-version-low-memory", sound: selection)
        let lowPlain = try await render("without-version-low-memory", sound: nil)
        let d = try samples(low), e = try samples(lowPlain)
        expect(d.count == a.count && d.allSatisfy(\.isFinite) && rms(d) > 1e-3, "“Use less memory” renders the version (RMS \(String(format: "%.4f", rms(d))))")
        expect(maxDifference(d, e) > 1e-2, "with “Use less memory” the version changes the audio (max difference \(maxDifference(d, e)), RMS of difference \(String(format: "%.4f", rmsDifference(d, e))))")
        // The mapped blocks run on the CPU, so their rounding differs from the resident GPU blocks and 60 guided steps
        // amplify it. The same drift appears without a version.
        say("CPU-mapped vs GPU-resident drift: with the version RMS \(String(format: "%.4f", rmsDifference(a, d))) (correlation \(String(format: "%.4f", correlation(a, d)))), without it RMS \(String(format: "%.4f", rmsDifference(c, e))) (correlation \(String(format: "%.4f", correlation(c, e))))")
        settings.lowMemoryMode = false
        engine.unloadModels()
        try engine.selectSound(nil)

        // MARK: Listen
        say("PHASE compare-start")
        let take = SoundTrainingService.ListeningTake(title: pressed.name, sound: selection)
        let compared = try await training.compare(.original, take, caption: "Glassy bell melody", seed: 7)
        let original = try samples(compared.first), tuned = try samples(compared.second)
        say("PHASE compare-end")
        expect(original.count == tuned.count && maxDifference(original, tuned) > 1e-2,
               "the listening comparison on \(model.plainName) differs with the version (max difference \(maxDifference(original, tuned)))")
        try? FileManager.default.removeItem(at: compared.first.deletingLastPathComponent())

        // MARK: Not tuned
        let other = SoundAdapter.tunableModels.first { $0 != model } ?? .turbo
        guard settings.selectModel(other, engine: engine) else { throw CheckError("couldn’t select \(other.rawValue)") }
        try engine.selectSound(selection)
        expect(engine.draftSoundIssue == .notTuned(sound: sound.name, model: other),
               "on \(other.plainName) the studio says: \(engine.draftSoundIssue?.localizedDescription ?? "nothing")")
        do {
            for try await _ in engine.generate(request: parameters, outputDirectory: folder) {}
            expect(false, "generating on \(other.plainName) with the sound refused")
        } catch let error as SoundAdapterError {
            expect(error == .notTuned(sound: sound.name, model: other), "generating on \(other.plainName) throws “\(error.localizedDescription)”")
        }
        expect(engine.currentVariant == other, "the model stayed \(other.plainName)")
        try engine.selectSound(nil)
        try? FileManager.default.removeItem(at: folder)
    }

    // MARK: - Audio

    private struct CheckError: LocalizedError {
        let errorDescription: String?
        init(_ text: String) { errorDescription = text }
    }

    /// A few seconds of a plucked chord with a little noise, different for each seed: material to tune on.
    private static func writeRecording(to url: URL, root: Double, seed: Int) throws -> URL {
        let rate = 48_000.0, seconds = 8.0
        guard let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(rate * seconds)) else {
            throw CheckError("couldn’t make a recording buffer")
        }
        buffer.frameLength = buffer.frameCapacity
        var generator = SystemRandomNumberGenerator()
        let ratios = [1.0, 1.25, 1.5, 2.0]
        for frame in 0..<Int(buffer.frameLength) {
            let t = Double(frame) / rate
            let beat = t.truncatingRemainder(dividingBy: 0.5)
            let envelope = exp(-beat * 6)
            var value = 0.0
            for (index, ratio) in ratios.enumerated() {
                value += sin(2 * .pi * root * ratio * t + Double(seed + index)) / Double(index + 1)
            }
            value = 0.25 * envelope * value + 0.01 * Double.random(in: -1...1, using: &generator)
            buffer.floatChannelData?[0][frame] = Float(value)
            buffer.floatChannelData?[1][frame] = Float(value * 0.9)
        }
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        try file.write(from: buffer)
        return url
    }

    /// Interleaved stereo samples of a take.
    private static func samples(_ url: URL) throws -> [Float] {
        let file = try AVAudioFile(forReading: url)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)) else {
            throw CheckError("couldn’t read \(url.lastPathComponent)")
        }
        try file.read(into: buffer)
        let channels = Int(buffer.format.channelCount), frames = Int(buffer.frameLength)
        var values = [Float](repeating: 0, count: channels * frames)
        for channel in 0..<channels {
            guard let data = buffer.floatChannelData?[channel] else { continue }
            for frame in 0..<frames { values[frame * channels + channel] = data[frame] }
        }
        return values
    }

    private static func rms(_ values: [Float]) -> Float {
        sqrt(values.reduce(0) { $0 + $1 * $1 } / Float(max(1, values.count)))
    }

    private static func rmsDifference(_ a: [Float], _ b: [Float]) -> Float {
        rms(zip(a, b).map { $0 - $1 })
    }

    private static func maxDifference(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count else { return .infinity }
        return zip(a, b).map { abs($0 - $1) }.max() ?? 0
    }

    private static func correlation(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count, !a.isEmpty else { return 0 }
        let n = Float(a.count)
        let ma = a.reduce(0, +) / n, mb = b.reduce(0, +) / n
        var num: Float = 0, da: Float = 0, db: Float = 0
        for i in a.indices {
            let x = a[i] - ma, y = b[i] - mb
            num += x * y; da += x * x; db += y * y
        }
        return num / max(1e-12, sqrt(da * db))
    }
}

#endif
