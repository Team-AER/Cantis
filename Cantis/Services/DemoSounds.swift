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
        DemoSync.cleanUp()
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

    /// Three sounds: "Tape keys", tuned for Fast and Detailed with an active version for each; "Felt piano, room
    /// mic", tuned for Fast; and "Choir in the stairwell", recordings only. Tape keys is the newest, so it opens first.
    static func seed() throws {
        let day = 86_400.0
        try seedSound(name: "Tape keys", updated: .now, clips: [
            ("Tape keys – take 3.wav", 6, 57, "Warm upright piano on cassette, soft hammers, slow tremolo", .training),
            ("Late room.wav", 4, 62, "A lullaby on a felt piano in a small room", .holdout),
        ], versions: [
            .init(name: "Version 1", number: 1, age: 26 * day, steps: 40, rate: 1e-4, model: .turbo),
            .init(name: "Warm room", note: "Softer attack. Best on slow ballads.", number: 2, age: 9 * day, steps: 120, rate: 1e-4,
                  model: .turbo, continues: 1, active: true),
            .init(name: "Version 3", number: 3, age: 2 * day, steps: 80, rate: 2e-4, model: .sft, active: true),
        ])
        try seedSound(name: "Felt piano, room mic", updated: .now.addingTimeInterval(-3 * day), clips: [
            ("Felt on, soft.wav", 5, 60, "Felt piano close up, the pedal creaking", .training),
            ("Slow arpeggios.wav", 5, 64, "Slow arpeggios with a long room tail", .training),
        ], versions: [
            .init(name: "Version 1", number: 1, age: 4 * day, steps: 60, rate: 1e-4, model: .turbo, active: true),
            // As a newer Cantis on another device would leave it: tuned for a model this build doesn't know.
            .init(name: "Version 2", number: 2, age: 1 * day, steps: 60, rate: 1e-4, model: .turbo, unknownModel: "studio-xl"),
        ])
        try seedSound(name: "Choir in the stairwell", updated: .now.addingTimeInterval(-6 * day), clips: [
            ("Stairwell hum.wav", 4, 55, "Four voices humming in a concrete stairwell", .training),
        ], versions: [])
    }

    private struct SeedVersion {
        var name: String
        var note = ""
        var number: Int
        var age: TimeInterval
        var steps: Int
        var rate: Double
        var model: DiTVariant
        /// The number of the version this one continued from.
        var continues: Int? = nil
        /// Active for its model.
        var active = false
        /// The name of a model this build doesn't know, for a version a newer Cantis made.
        var unknownModel: String? = nil
    }

    private static func seedSound(name: String, updated: Date,
                                  clips specs: [(String, Double, Int, String, SoundSourceClip.Role)],
                                  versions specs2: [SeedVersion]) throws {
        let files = FileManager.default
        let id = UUID()
        let folder = root.appending(path: id.uuidString, directoryHint: .isDirectory)
        let clipsFolder = folder.appending(path: "Clips", directoryHint: .isDirectory)
        let versionsFolder = folder.appending(path: "Adapter/Versions", directoryHint: .isDirectory)
        try files.createDirectory(at: clipsFolder, withIntermediateDirectories: true)
        try files.createDirectory(at: versionsFolder, withIntermediateDirectories: true)
        var clips: [SoundSourceClip] = []
        for (file, seconds, key, caption, role) in specs {
            let clipID = UUID()
            try writeTones(to: clipsFolder.appending(path: "\(clipID.uuidString).wav"), seconds: seconds, key: key)
            clips.append(SoundSourceClip(id: clipID, originalName: file, fileExtension: "wav", duration: seconds,
                                         checksum: "demo-\(clipID)", caption: caption, role: role))
        }
        let used = clips.filter { $0.role == .training }.map { SoundVersion.TrainingClip(id: $0.id, name: $0.originalName, caption: $0.caption) }
        var pressed: [SoundVersion] = []
        var ids: [Int: UUID] = [:]
        var active: [String: UUID] = [:]
        for spec in specs2 {
            let versionID = UUID()
            ids[spec.number] = versionID
            let losses = fakeLosses(steps: spec.steps, seed: UInt64(spec.number), floor: 0.31 - 0.04 * Double(spec.number - 1))
            let summary = SoundVersion.summarize(losses)
            let parent = spec.continues.flatMap { ids[$0] }
            let version = SoundVersion(id: versionID, name: spec.name, note: spec.note, number: spec.number,
                                       createdAt: .now.addingTimeInterval(-spec.age), steps: spec.steps, learningRate: spec.rate,
                                       rank: 8, alpha: 16, clips: used, finalLoss: summary.final, lossCurve: summary.curve,
                                       parentID: parent, origin: .trained, model: spec.model, unknownModelName: spec.unknownModel)
            try writeAdapter(to: versionsFolder.appending(path: "\(versionID.uuidString).safetensors"),
                             metadata: metadata(steps: spec.steps, learningRate: spec.rate, losses: losses,
                                                annotations: SoundVersionArchive.annotations(name: spec.name, parentID: parent, clips: used),
                                                model: spec.model))
            pressed.insert(version, at: 0)
            if spec.active { active[spec.model.rawValue] = versionID }
        }
        var project = SoundProject(id: id, name: name, clips: clips, updatedAt: updated, versions: pressed,
                                   pressings: specs2.map(\.number).max() ?? 0)
        project.activeVersionIDs = active
        // The newest active version is the one Cantis offers first.
        project.activeVersionID = pressed.first { active.values.contains($0.id) }?.id
        try JSONEncoder().encode(project).write(to: folder.appending(path: "project.json"), options: .atomic)
        if name == "Tape keys", let model = pausedModel { try writePausedRun(in: folder, model: model) }
    }

    /// `--ui-demo-paused <turbo|sft|base>`: Tape keys has a run for that model paused at update 24 of 60.
    static var pausedModel: DiTVariant? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: "--ui-demo-paused"), arguments.indices.contains(index + 1) else { return nil }
        return DiTVariant(rawValue: arguments[index + 1])
    }

    /// The marker a paused run leaves, as the training workspace writes it.
    private static func writePausedRun(in folder: URL, model: DiTVariant) throws {
        let training = folder.appending(path: "Adapter/Training", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: training, withIntermediateDirectories: true)
        let job = SoundTrainingWorkspace.Job(id: UUID(), recipe: "demo", totalSteps: 60, seed: 7, completedSteps: 24,
                                             learningRate: 1e-4, losses: fakeLosses(steps: 24, seed: 5, floor: 0.25), model: model)
        try JSONEncoder().encode(job).write(to: training.appending(path: "job.json"), options: .atomic)
    }

    /// A version file with a valid header and placeholder weights, as another device would have tuned it.
    static func writeVersionFile(to url: URL, name: String, model: DiTVariant, steps: Int) throws {
        let losses = fakeLosses(steps: steps, seed: 99, floor: 0.18)
        try writeAdapter(to: url, metadata: metadata(steps: steps, learningRate: 1e-4, losses: losses,
                                                     annotations: SoundVersionArchive.annotations(name: name, parentID: nil, clips: []),
                                                     model: model))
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
        var values = metadata(steps: request.steps, learningRate: request.learningRate, losses: losses, annotations: notes,
                              model: request.model)
        values[SoundVersionArchive.Key.trainingJobID] = jobID.uuidString
        try writeAdapter(to: destination, metadata: values)
        return SoundTrainingRun.Outcome(url: destination, jobID: jobID, steps: request.steps, learningRate: request.learningRate,
                                        losses: losses, startingVersionID: request.startingFrom?.id, model: request.model)
    }

    // MARK: - Files

    private static func metadata(steps: Int, learningRate: Double, losses: [Float], annotations: [String: String],
                                 model: DiTVariant = .turbo) -> [String: String] {
        var values = [
            SoundVersionArchive.Key.format: SoundVersionArchive.adapterFormat, SoundVersionArchive.Key.model: model.rawValue,
            "baseIdentity": "demo",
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
