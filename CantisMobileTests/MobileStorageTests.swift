import AVFAudio
import XCTest
@testable import CantisMobile

/// Storage on iPhone and iPad: takes saved in the chosen format and found again through `metrics.json`, recordings
/// kept as Apple Lossless, and usage measured by kind. Everything happens in temporary folders and a throwaway
/// defaults suite.
@MainActor
final class MobileStorageTests: XCTestCase {
    private var folder: URL!
    private var suite = ""
    private var defaults: UserDefaults!
    private var previous: UserDefaults!

    override func setUpWithError() throws {
        folder = URL.temporaryDirectory.appending(path: "MobileStorageTests-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        suite = UUID().uuidString
        defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        previous = StoragePreferences.defaults
        StoragePreferences.use(defaults)
    }

    override func tearDown() {
        StoragePreferences.use(previous)
        defaults.removePersistentDomain(forName: suite)
        try? FileManager.default.removeItem(at: folder)
    }

    private static func run() -> RenderMeasurement {
        RenderMeasurement(id: UUID(), started: .now, preset: .short, prompt: "Neon on wet streets", lyrics: "", seed: 44,
                          profile: .sft, steps: 60, guidanceScale: 15, decoderCompute: .gpu, pairedGuidance: true)
    }

    func testATakeRecordsItsAudioFileInItsReport() throws {
        var run = Self.run()
        XCTAssertEqual(run.audio.lastPathComponent, "track.m4a", "Takes are M4A unless saved otherwise")
        run.audioFileName = "track." + TakeAudioFormat.uncompressed.fileExtension
        XCTAssertEqual(run.audio.lastPathComponent, "track.wav")
        let data = try JSONEncoder().encode(run)
        let decoded = try JSONDecoder().decode(RenderMeasurement.self, from: data)
        XCTAssertEqual(decoded.audioFileName, "track.wav")
        XCTAssertEqual(decoded.audio, run.audio)

        run.audioFileName = "../escape.m4a"
        XCTAssertEqual(run.audio.lastPathComponent, "track.m4a", "A name that leaves the folder is ignored")
    }

    func testSavingACoverKeepsTheAudioFileName() throws {
        var run = Self.run()
        run.audioFileName = "track.m4a"
        try FileManager.default.createDirectory(at: run.folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: run.folder) }
        try run.save()
        run.coverFileName = "cover-1234abcd.heic"
        try run.saveCoverFileName()
        let saved = try JSONDecoder().decode(RenderMeasurement.self, from: Data(contentsOf: run.json))
        XCTAssertEqual(saved.audioFileName, "track.m4a")
        XCTAssertEqual(saved.coverFileName, "cover-1234abcd.heic")
    }

    func testTheDemoRendererSavesACompressedTakeThatDecodes() async throws {
        let renderer = MobileDemoRenderer(seconds: 0, savingSeconds: 0)
        let destination = folder.appending(path: "track.m4a")
        let request = GenerationParameters(prompt: "Night drive", lyrics: "", tags: [], duration: 15, variance: 0.5, seed: 3)
        try await renderer.render(request, preset: .short, to: destination, format: .balanced) { _ in }
        let file = try AVAudioFile(forReading: destination)
        XCTAssertEqual(file.fileFormat.streamDescription.pointee.mFormatID, kAudioFormatMPEG4AAC)
        XCTAssertEqual(file.length, AVAudioFramePosition(MobilePreset.short.rawValue * MobileAudioGeometry.sampleRate))
        let size = try XCTUnwrap(destination.resourceValues(forKeys: [.fileSizeKey]).fileSize)
        XCTAssertLessThan(size, MobilePreset.short.rawValue * MobileAudioGeometry.sampleRate * 4 / 4,
                          "Far smaller than the 16-bit WAV it replaces")
    }

    func testRecordingsAreKeptAsAppleLosslessAndStillDeduplicated() async throws {
        defaults.set(RecordingStoragePolicy.storeLossless.rawValue, forKey: StoragePreferences.Keys.recordings)
        let source = folder.appending(path: "Room tone.wav")
        let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48_000, AVNumberOfChannelsKey: 1,
                                       AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false]
        let file = try AVAudioFile(forWriting: source, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 24_000))
        buffer.frameLength = 24_000
        for frame in 0..<24_000 { buffer.floatChannelData![0][frame] = Float(sin(Double(frame) * 0.03)) * 0.4 }
        try file.write(from: buffer)
        file.close()

        let store = MobileLibraryStore(root: folder.appending(path: "Library", directoryHint: .isDirectory))
        let first = try await store.importRecordingReusingDuplicates(from: source)
        XCTAssertFalse(first.reused)
        XCTAssertEqual(first.recording.storedName, "Room tone.m4a")
        let stored = store.recordingURL(first.recording)
        let decoded = try AVAudioFile(forReading: stored)
        XCTAssertEqual(decoded.fileFormat.streamDescription.pointee.mFormatID, kAudioFormatAppleLossless)
        XCTAssertEqual(decoded.length, 24_000)
        let again = try await store.importRecordingReusingDuplicates(from: source)
        XCTAssertTrue(again.reused)
    }

    func testUsageIsMeasuredByKindOnThisDevice() throws {
        let renders = folder.appending(path: "Renders", directoryHint: .isDirectory)
        let take = renders.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: take, withIntermediateDirectories: true)
        try Data(repeating: 1, count: 300_000).write(to: take.appending(path: "track.m4a"))
        try Data(repeating: 1, count: 80_000).write(to: take.appending(path: "cover-1234abcd.heic"))
        try Data("{}".utf8).write(to: take.appending(path: "metrics.json"))
        let orphan = renders.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: orphan, withIntermediateDirectories: true)
        let caches = folder.appending(path: "Caches", directoryHint: .isDirectory)
        let own = caches.appending(path: "app.test", directoryHint: .isDirectory)
        let compiled = caches.appending(path: "coreai-cache/23A100/app.test/model", directoryHint: .isDirectory)
        let system = caches.appending(path: "com.apple.WebKit", directoryHint: .isDirectory)
        for place in [own, compiled, system] { try FileManager.default.createDirectory(at: place, withIntermediateDirectories: true) }
        try Data(repeating: 1, count: 30_000).write(to: own.appending(path: "entry"))
        try Data(repeating: 1, count: 20_000).write(to: compiled.appending(path: "main.odix"))
        try Data(repeating: 1, count: 400_000).write(to: system.appending(path: "entry"))
        let sounds = folder.appending(path: "Sounds", directoryHint: .isDirectory)
        let sound = sounds.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        for part in ["Adapter/Versions", "Clips"] {
            try FileManager.default.createDirectory(at: sound.appending(path: part), withIntermediateDirectories: true)
        }
        try Data(repeating: 1, count: 120_000).write(to: sound.appending(path: "Adapter/Versions/\(UUID().uuidString).safetensors"))
        try Data(repeating: 1, count: 60_000).write(to: sound.appending(path: "Clips/\(UUID().uuidString).wav"))
        let places = MobileStorageLocations(renders: renders, recordings: folder.appending(path: "Recordings"),
                                            mixes: folder.appending(path: "Mixes"), sounds: sounds, models: [folder.appending(path: "SFT")],
                                            caches: caches, cacheName: "app.test", temporary: folder.appending(path: "tmp"))
        let usage = Dictionary(uniqueKeysWithValues: places.measure().map { ($0.kind, $0.bytes) })
        XCTAssertEqual(Double(usage[.soundVersions] ?? 0), 120_000, accuracy: 16_384, "Sounds from iCloud count on this device")
        XCTAssertEqual(Double(usage[.soundTraining] ?? 0), 60_000, accuracy: 16_384)
        XCTAssertEqual(Double(usage[.takes] ?? 0), 300_000, accuracy: 16_384)
        XCTAssertEqual(Double(usage[.covers] ?? 0), 80_000, accuracy: 16_384)
        XCTAssertEqual(Double(usage[.caches] ?? 0), 50_000, accuracy: 16_384, "Only the app's own caches count")
        XCTAssertFalse(places.clearableCaches.contains { $0.path.hasPrefix(system.path) }, "The system's caches are never cleared")
        XCTAssertEqual(Set(usage.keys), Set(MobileStorageLocations.kinds))
        XCTAssertEqual(places.leftovers().map(\.url.lastPathComponent), [orphan.lastPathComponent],
                       "A take folder without its report is a leftover; a complete take is not")
    }
}
