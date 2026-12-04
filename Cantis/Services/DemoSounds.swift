#if DEBUG
import AVFoundation
import Foundation

/// A debug-only sound library, so the versions shelf, the training pressing and a new version's
/// arrival can be checked on a Mac without the music model. Launch with `--ui-demo-sounds`, alone or
/// with `--ui-layout-audit`. Cantis then opens Sounds on a temporary library holding one sound with
/// three versions, and Train runs about eight seconds of simulated updates before pressing a new
/// version. Like the layout audit, the demo keeps the track library in memory, uses temporary mix,
/// sound and model folders, skips launch-time maintenance of the Generated folder, and keeps
/// settings and `@AppStorage` in their own domain, which is cleared at launch and at quit along
/// with the temporary library. The version files carry valid headers and placeholder weights, so
/// they can be renamed, exported and imported but not rendered.
enum DemoSounds {
    static var isEnabled: Bool { ProcessInfo.processInfo.arguments.contains("--ui-demo-sounds") }

    private static let prefix = "Cantis-Demo-Sounds-"
    private static let suite = "Cantis-Demo-Sounds"

    /// A fresh library per launch, never the user's Application Support folder.
    static let root = FileManager.default.temporaryDirectory
        .appending(path: "\(prefix)\(UUID())", directoryHint: .isDirectory)

    /// Settings the demo can change, such as choosing Turbo for a draft, without touching the real ones.
    static var defaults: UserDefaults {
        let defaults = UserDefaults(suiteName: suite) ?? .standard
        defaults.removePersistentDomain(forName: suite)
        removeLeftovers()
        return defaults
    }

    /// Remove this launch's library, its mix and model folders, and the demo's settings.
    static func cleanUp() {
        removeFolders(keepingRoot: false)
        UserDefaults(suiteName: suite)?.removePersistentDomain(forName: suite)
        removePreferencesFile()
    }

    /// Folders and settings a demo left behind when it didn't quit normally.
    private static func removeLeftovers() {
        removeFolders(keepingRoot: true)
        removePreferencesFile()
    }

    private static func removeFolders(keepingRoot: Bool) {
        let temporary = FileManager.default.temporaryDirectory
        let entries = (try? FileManager.default.contentsOfDirectory(at: temporary, includingPropertiesForKeys: nil)) ?? []
        for entry in entries where entry.lastPathComponent.hasPrefix(prefix) {
            if keepingRoot && entry.lastPathComponent == root.lastPathComponent { continue }
            try? FileManager.default.removeItem(at: entry)
        }
    }

    private static func removePreferencesFile() {
        guard let library = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask).first else { return }
        try? FileManager.default.removeItem(at: library.appending(path: "Preferences/\(suite).plist"))
    }

    private static let pass = Duration.milliseconds(100)

    // MARK: - Seeding

    static func seed() throws {
        let files = FileManager.default
        let id = UUID()
        let folder = root.appending(path: id.uuidString, directoryHint: .isDirectory)
        let clipsFolder = folder.appending(path: "Clips", directoryHint: .isDirectory)
        let versions = folder.appending(path: "Adapter/Versions", directoryHint: .isDirectory)
        try files.createDirectory(at: clipsFolder, withIntermediateDirectories: true)
        try files.createDirectory(at: versions, withIntermediateDirectories: true)

        let clipID = UUID(), holdoutID = UUID()
        try writeTones(to: clipsFolder.appending(path: "\(clipID.uuidString).wav"), seconds: 6, key: 57)
        try writeTones(to: clipsFolder.appending(path: "\(holdoutID.uuidString).wav"), seconds: 4, key: 62)
        let clips = [
            SoundSourceClip(id: clipID, originalName: "Tape keys – take 3.wav", fileExtension: "wav", duration: 6,
                            checksum: "demo-\(clipID)", caption: "Warm upright piano on cassette, soft hammers, slow tremolo",
                            role: .training),
            SoundSourceClip(id: holdoutID, originalName: "Late room.wav", fileExtension: "wav", duration: 4,
                            checksum: "demo-\(holdoutID)", caption: "A lullaby on a felt piano in a small room",
                            role: .holdout),
        ]
        let used = [SoundVersion.TrainingClip(id: clipID, name: clips[0].originalName, caption: clips[0].caption)]
        let day = 86_400.0
        let first = SoundVersion(id: UUID(), name: "Version 1", number: 1, createdAt: .now.addingTimeInterval(-26 * day),
                                 steps: 40, learningRate: 1e-4, rank: 8, alpha: 16, clips: used, origin: .trained)
        let second = SoundVersion(id: UUID(), name: "Warm room", note: "Softer attack. Best on slow ballads.", number: 2,
                                  createdAt: .now.addingTimeInterval(-9 * day), steps: 120, learningRate: 1e-4, rank: 8,
                                  alpha: 16, clips: used, parentID: first.id, origin: .trained)
        let third = SoundVersion(id: UUID(), name: "Version 3", number: 3, createdAt: .now.addingTimeInterval(-2 * day),
                                 steps: 80, learningRate: 2e-4, rank: 8, alpha: 16, clips: used, origin: .trained)
        var pressed: [SoundVersion] = []
        for (index, version) in [first, second, third].enumerated() {
            let losses = fakeLosses(steps: version.steps, seed: UInt64(index + 1), floor: 0.31 - 0.04 * Double(index))
            let summary = SoundVersion.summarize(losses)
            var record = version
            record.finalLoss = summary.final
            record.lossCurve = summary.curve
            try writeAdapter(to: versions.appending(path: "\(version.id.uuidString).safetensors"),
                             metadata: metadata(steps: version.steps, learningRate: version.learningRate, losses: losses,
                                                annotations: SoundVersionArchive.annotations(name: version.name, parentID: version.parentID, clips: used)))
            pressed.insert(record, at: 0)
        }
        let project = SoundProject(id: id, name: "Tape keys", clips: clips, updatedAt: .now, versions: pressed,
                                   activeVersionID: third.id, pressings: 3)
        try JSONEncoder().encode(project).write(to: folder.appending(path: "project.json"), options: .atomic)
    }

    // MARK: - Simulated training

    /// The trainer's progress messages over about eight seconds, then a new version file.
    static func simulateRun(_ request: SoundTrainingService.Request, annotations: [String: String],
                            progress: @Sendable (String, Double?) async -> Void) async throws -> SoundTrainingRun.Outcome {
        await progress("Preparing the music model…", nil)
        try await Task.sleep(for: pass * 8)
        await progress("Preparing recording 1 of \(max(1, request.clips.count))…", nil)
        try await Task.sleep(for: pass * 6)
        let ticks = 60
        for tick in 0..<ticks {
            let update = max(1, (tick + 1) * request.steps / ticks)
            await progress("Training · update \(update) of \(request.steps)", Double(tick) / Double(ticks))
            try await Task.sleep(for: pass)
        }
        try Task.checkCancellation()
        await progress("Saving your sound…", nil)
        try await Task.sleep(for: pass * 5)
        let jobID = UUID()
        let losses = fakeLosses(steps: request.steps, seed: UInt64(truncatingIfNeeded: jobID.hashValue), floor: 0.2)
        var notes = annotations
        if let parent = request.startingFrom?.id { notes[SoundVersionArchive.Key.parent] = parent.uuidString }
        let destination = request.outputDirectory.appending(path: "Versions/\(jobID.uuidString).safetensors")
        try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        var values = metadata(steps: request.steps, learningRate: request.learningRate, losses: losses, annotations: notes)
        values[SoundVersionArchive.Key.trainingJobID] = jobID.uuidString
        try writeAdapter(to: destination, metadata: values)
        return SoundTrainingRun.Outcome(url: destination, jobID: jobID, steps: request.steps, learningRate: request.learningRate,
                                        losses: losses, startingVersionID: request.startingFrom?.id)
    }

    // MARK: - Files

    private static func metadata(steps: Int, learningRate: Double, losses: [Float], annotations: [String: String]) -> [String: String] {
        var values = [
            SoundVersionArchive.Key.format: SoundVersionArchive.adapterFormat, "baseIdentity": "demo",
            SoundVersionArchive.Key.rank: String(SoundTrainingRecipe.rank), SoundVersionArchive.Key.alpha: String(SoundTrainingRecipe.alpha),
            SoundVersionArchive.Key.steps: String(steps), SoundVersionArchive.Key.learningRate: String(Float(learningRate)),
        ]
        values.merge(annotations) { own, _ in own }
        values.merge(SoundVersionArchive.lossAnnotations(losses)) { _, new in new }
        return values
    }

    /// A valid safetensors header around one placeholder factor.
    private static func writeAdapter(to url: URL, metadata: [String: String]) throws {
        let header: [String: Any] = [
            "__metadata__": metadata,
            "decoder.layers.0.selfAttn.qProj.loraA": ["dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]],
        ]
        var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        json.append(contentsOf: [UInt8](repeating: 0x20, count: (8 - json.count % 8) % 8))
        var data = Data()
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(json)
        withUnsafeBytes(of: Float(0).bitPattern.littleEndian) { data.append(contentsOf: $0) }
        try data.write(to: url, options: .atomic)
    }

    /// A falling, noisy curve like a short LoRA run's.
    private static func fakeLosses(steps: Int, seed: UInt64, floor: Double) -> [Float] {
        var state = seed &* 6_364_136_223_846_793_005 &+ 1
        return (0..<steps).map { step in
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            let noise = Double(state >> 40) / Double(1 << 24) - 0.5
            let progress = Double(step) / Double(max(1, steps - 1))
            return Float(floor + 0.34 * exp(-4 * progress) + 0.08 * noise)
        }
    }

    private static func writeTones(to url: URL, seconds: Double, key: Int) throws {
        let rate = 44_100.0
        let count = Int(seconds * rate)
        guard let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(count)),
              let samples = buffer.floatChannelData?[0] else { throw CocoaError(.fileWriteUnknown) }
        buffer.frameLength = AVAudioFrameCount(count)
        let notes = [0, 4, 7, 12, 7, 4]
        let length = seconds / Double(notes.count)
        for index in 0..<count {
            let time = Double(index) / rate
            let note = notes[min(notes.count - 1, Int(time / length))]
            let local = time.truncatingRemainder(dividingBy: length)
            let frequency = 440 * pow(2, Double(key + note - 69) / 12)
            samples[index] = Float(0.3 * sin(2 * .pi * frequency * time) * exp(-3 * local))
        }
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        try file.write(from: buffer)
    }
}
#endif
