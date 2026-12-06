import SwiftData
import XCTest
@testable import Cantis

final class ServiceTests: XCTestCase {

    // MARK: - AudioFFT

    func testFFTMagnitudesEmptyInput() {
        let result = AudioFFT.magnitudes(samples: [], fftSize: 1024)
        XCTAssertTrue(result.isEmpty)
    }

    func testFFTMagnitudesTooFewSamples() {
        let result = AudioFFT.magnitudes(samples: [Float](repeating: 0, count: 100), fftSize: 1024)
        XCTAssertTrue(result.isEmpty)
    }

    func testFFTMagnitudesNonPowerOfTwo() {
        let result = AudioFFT.magnitudes(samples: [Float](repeating: 0, count: 1000), fftSize: 1000)
        XCTAssertTrue(result.isEmpty)
    }

    func testFFTMagnitudesReturnsCorrectBinCount() {
        let samples = [Float](repeating: 0, count: 1024)
        let result = AudioFFT.magnitudes(samples: samples, fftSize: 1024)
        XCTAssertEqual(result.count, 512)
    }

    func testFFTMagnitudesSilenceProducesZeros() {
        let samples = [Float](repeating: 0, count: 1024)
        let result = AudioFFT.magnitudes(samples: samples, fftSize: 1024)
        let total = result.reduce(0, +)
        XCTAssertEqual(total, 0, accuracy: 0.001)
    }

    func testFFTMagnitudesSineWaveHasPeak() {
        let fftSize = 1024
        let sampleRate: Float = 44100
        let frequency: Float = 440
        var samples = [Float](repeating: 0, count: fftSize)
        for i in 0..<fftSize {
            samples[i] = sin(2 * .pi * frequency * Float(i) / sampleRate)
        }
        let result = AudioFFT.magnitudes(samples: samples, fftSize: fftSize)
        XCTAssertFalse(result.isEmpty)
        guard let peak = result.max() else {
            XCTFail("No peak found")
            return
        }
        XCTAssertGreaterThan(peak, 0.5, "A 440Hz sine wave should produce a clear spectral peak")
    }

    // MARK: - AudioExportFormat

    func testExportFormatAllCases() {
        let allCases = AudioExportFormat.allCases
        XCTAssertEqual(allCases.count, 6)
        XCTAssertTrue(allCases.contains(.stored))
        XCTAssertTrue(allCases.contains(.wav))
        XCTAssertTrue(allCases.contains(.flac))
        XCTAssertTrue(allCases.contains(.mp3))
        XCTAssertTrue(allCases.contains(.aac))
        XCTAssertTrue(allCases.contains(.alac))
    }

    // MARK: - FileUtilities

    func testAppSupportDirectoryExists() {
        let url = FileUtilities.appSupportDirectory
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))
    }

    func testModelDirectoryExists() {
        let url = FileUtilities.modelDirectory
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))
    }

    func testGeneratedAudioDirectoryExists() {
        let url = FileUtilities.generatedAudioDirectory
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))
    }

    func testDiagnosticsDirectoryExists() {
        let url = FileUtilities.diagnosticsDirectory
        XCTAssertTrue(FileManager.default.fileExists(atPath: url.path))
    }

    // MARK: - HistoryService

    private func makeInMemoryContainer() throws -> ModelContainer {
        try ModelContainer(
            for: GeneratedTrack.self, Preset.self, Tag.self,
            configurations: ModelConfiguration(isStoredInMemoryOnly: true)
        )
    }

    private func makeTrack(generationID: String = "job-\(UUID().uuidString)") -> GeneratedTrack {
        GeneratedTrack(
            title: "Test",
            prompt: "ambient",
            lyrics: "",
            tags: ["ambient"],
            duration: 30,
            variance: 0.5,
            seed: nil,
            generationID: generationID
        )
    }

    @MainActor
    func testHistoryServiceInsertAndFetch() throws {
        let container = try makeInMemoryContainer()
        let service = HistoryService(context: container.mainContext)
        let track = makeTrack()

        try service.insert(track)
        let recent = try service.recent(limit: 10)

        XCTAssertEqual(recent.count, 1)
        XCTAssertEqual(recent.first?.generationID, track.generationID)
    }

    @MainActor
    func testHistoryServiceFindsTheTakeForADroppedFile() throws {
        let container = try makeInMemoryContainer()
        let service = HistoryService(context: container.mainContext)
        let take = makeTrack()
        take.title = "Rainy Sunday"
        take.audioFilePath = "generated-\(UUID().uuidString).wav"
        try service.insert(take)
        try service.insert(makeTrack())
        let generated = FileUtilities.generatedAudioDirectory

        XCTAssertEqual(service.track(forAudioAt: generated.appending(path: take.audioFilePath!))?.title, "Rainy Sunday")
        XCTAssertNil(service.track(forAudioAt: generated.appending(path: "generated-other.wav")))
        XCTAssertNil(service.track(forAudioAt: FileManager.default.temporaryDirectory.appending(path: take.audioFilePath!)))
    }

    @MainActor
    func testHistoryServiceDeleteRemovesRow() throws {
        let container = try makeInMemoryContainer()
        let service = HistoryService(context: container.mainContext)
        let track = makeTrack()
        try service.insert(track)

        try service.delete(track)

        let remaining = try service.recent(limit: 10)
        XCTAssertTrue(remaining.isEmpty)
    }

    @MainActor
    func testHistoryServiceDeleteRemovesOrphanFile() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let fileURL = tmpDir.appendingPathComponent("test.wav")
        try Data("RIFF".utf8).write(to: fileURL)
        XCTAssertTrue(FileManager.default.fileExists(atPath: fileURL.path))

        let container = try makeInMemoryContainer()
        let service = HistoryService(context: container.mainContext)
        let track = makeTrack()
        track.audioFilePath = fileURL.path
        try service.insert(track)

        try service.delete(track)

        XCTAssertFalse(FileManager.default.fileExists(atPath: fileURL.path), "File should be removed on delete")
    }

    @MainActor
    func testHistoryServiceSetFavoriteDoesNotDuplicate() throws {
        let container = try makeInMemoryContainer()
        let service = HistoryService(context: container.mainContext)
        let track = makeTrack()
        try service.insert(track)

        try service.setFavorite(track, isFavorite: true)
        try service.setFavorite(track, isFavorite: false)

        let rows = try service.recent(limit: 10)
        XCTAssertEqual(rows.count, 1, "setFavorite must not insert duplicate rows")
        XCTAssertFalse(rows[0].isFavorite)
    }

    @MainActor
    func testHistoryServiceReconcileOrphansRemovesUnreferenced() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        let orphan = tmpDir.appendingPathComponent("orphan.m4a")
        let kept = tmpDir.appendingPathComponent("generated-kept.m4a")
        let keptCover = tmpDir.appendingPathComponent("generated-kept.cover-0a1b2c3d.heic")
        let orphanCover = tmpDir.appendingPathComponent("generated-gone.cover-ffffffff.heic")
        for file in [orphan, kept, keptCover, orphanCover] {
            try Data("RIFF".utf8).write(to: file)
            // Written well before the sweep, as files left by a crash would be.
            try FileManager.default.setAttributes([.modificationDate: Date.now.addingTimeInterval(-3600)], ofItemAtPath: file.path)
        }

        // Sweeps a temporary folder, never the musician's Generated folder.
        let container = try makeInMemoryContainer()
        let service = HistoryService(context: container.mainContext)
        let track = GeneratedTrack(title: "Kept", prompt: "", lyrics: "", tags: [], duration: 30, variance: 0.5,
                                   seed: nil, generationID: UUID().uuidString, audioFilePath: kept.lastPathComponent)
        track.coverFilePath = keptCover.lastPathComponent
        try service.insert(track)
        try await service.reconcileOrphans(in: tmpDir)

        XCTAssertFalse(FileManager.default.fileExists(atPath: orphan.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: orphanCover.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: kept.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: keptCover.path), "A take's cover is not an orphan")
    }

    @MainActor
    func testReconcileOrphansKeepsAbsolutePathsAndFilesWrittenDuringTheSweep() async throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }

        // An older take stores absolute paths for its audio and its cover.
        let audio = tmpDir.appendingPathComponent("generated-old.wav")
        let cover = tmpDir.appendingPathComponent("generated-old.cover-12345678.jpg")
        let orphan = tmpDir.appendingPathComponent("generated-gone.cover-87654321.jpg")
        for file in [audio, cover, orphan] {
            try Data("RIFF".utf8).write(to: file)
            try FileManager.default.setAttributes([.modificationDate: Date.now.addingTimeInterval(-3600)], ofItemAtPath: file.path)
        }
        // A cover saved while the sweep runs isn't in its fetch yet, and must survive it.
        let fresh = tmpDir.appendingPathComponent("generated-new.cover-abcdef12.jpg")
        try Data("RIFF".utf8).write(to: fresh)

        let container = try makeInMemoryContainer()
        let service = HistoryService(context: container.mainContext)
        let track = GeneratedTrack(title: "Old", prompt: "", lyrics: "", tags: [], duration: 30, variance: 0.5,
                                   seed: nil, generationID: UUID().uuidString, audioFilePath: audio.path)
        track.coverFilePath = cover.path
        try service.insert(track)
        try await service.reconcileOrphans(in: tmpDir)

        XCTAssertTrue(FileManager.default.fileExists(atPath: audio.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: cover.path), "An absolute cover path is still referenced")
        XCTAssertFalse(FileManager.default.fileExists(atPath: orphan.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: fresh.path), "A file newer than the sweep stays")
        XCTAssertEqual(track.coverURL?.lastPathComponent, cover.lastPathComponent)
    }

    @MainActor
    func testACoverPathOutsideTheTakesFolderIsIgnored() throws {
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let elsewhere = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        for dir in [tmpDir, elsewhere] { try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true) }
        defer { for dir in [tmpDir, elsewhere] { try? FileManager.default.removeItem(at: dir) } }
        let audio = tmpDir.appendingPathComponent("generated-take.wav")
        let stray = elsewhere.appendingPathComponent("generated-take.cover-11111111.jpg")
        for file in [audio, stray] { try Data("RIFF".utf8).write(to: file) }
        let track = GeneratedTrack(title: "Take", prompt: "", lyrics: "", tags: [], duration: 30, variance: 0.5,
                                   seed: nil, generationID: UUID().uuidString, audioFilePath: audio.path)
        track.coverFilePath = stray.path
        XCTAssertNil(track.coverURL, "An absolute path into another folder")
        track.coverFilePath = tmpDir.path + "/../" + elsewhere.lastPathComponent + "/" + stray.lastPathComponent
        XCTAssertNil(track.coverURL, "A path that climbs out with ..")
        track.coverFilePath = audio.path
        XCTAssertNil(track.coverURL, "Not a cover file")
    }

    // MARK: - PresetService

    @MainActor
    func testPresetServiceSaveUpdatesExistingRow() throws {
        let container = try makeInMemoryContainer()
        let service = PresetService(context: container.mainContext)

        let preset = Preset(
            name: "Test",
            summary: "A test preset",
            prompt: "original",
            lyricTemplate: "",
            tags: [],
            duration: 30,
            variance: 0.5
        )
        try service.save(preset)

        // Update the same preset (it should now be managed by the context)
        preset.prompt = "updated"
        try service.save(preset)

        let all = try service.fetchAll()
        XCTAssertEqual(all.count, 1, "Saving an existing preset must not create a duplicate")
        XCTAssertEqual(all.first?.prompt, "updated")
    }

    @MainActor
    func testRetiringSeededStartersKeepsEverythingElse() throws {
        let container = try makeInMemoryContainer()
        let service = PresetService(context: container.mainContext)
        func preset(_ name: String, _ prompt: String) -> Preset {
            Preset(name: name, summary: "", prompt: prompt, lyricTemplate: "", tags: [], duration: 30, variance: 0.5)
        }
        for (name, prompt) in PresetService.retiredStarters { try service.save(preset(name, prompt)) }
        try service.save(preset("Neon Drive", "my own synth sketch"))
        try service.save(preset("Piano Sonata", "gentle solo piano"))

        try service.retireSeededStarters()

        let left = try service.fetchAll().map(\.prompt).sorted()
        XCTAssertEqual(left, ["gentle solo piano", "my own synth sketch"], "Only untouched copies of the old starters go")
    }

    func testBundledStartersAreSmallInstrumentalSketches() {
        let starters = StudioStarterPreset.bundled
        XCTAssertEqual(starters.map(\.name), ["Piano Sonata", "Little Jingle", "Campfire Strum", "Soft Groove"])
        for starter in starters {
            XCTAssertLessThanOrEqual(starter.duration, 30, starter.name)
            XCTAssertEqual(starter.lyricTemplate, "[Instrumental]", starter.name)
            XCTAssertTrue(starter.tags.contains("instrumental"), starter.name)
            // Whole words, so "rising" is not singing.
            let words = starter.prompt.lowercased().split { !$0.isLetter }
            for vocal in ["vocal", "voice", "choir", "sing", "hum", "orchestr", "symphon", "cinematic"] {
                XCTAssertFalse(words.contains { $0.hasPrefix(vocal) }, "\(starter.name) mentions \(vocal)")
            }
        }
        let jingle = starters.first { $0.name == "Little Jingle" }
        XCTAssertLessThanOrEqual(jingle?.duration ?? 0, 15)
        XCTAssertEqual(StudioStarterPreset.shelf(from: [], limit: 6).count, starters.count, "Compose shows every starter")
        XCTAssertEqual(StudioStarterPreset.shelf(from: [], limit: 3).count, 3)
    }

    // MARK: - FileUtilities (after resolveAudioPath returns Optional)

    func testResolveAudioPathReturnsNilForMissingFile() {
        let result = FileUtilities.resolveAudioPath("/nonexistent/path/audio.wav")
        XCTAssertNil(result, "resolveAudioPath should return nil when the file does not exist")
    }

    func testResolveAudioPathReturnsURLForExistingFile() throws {
        let tmpFile = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).wav")
        try Data("RIFF".utf8).write(to: tmpFile)
        defer { try? FileManager.default.removeItem(at: tmpFile) }

        let result = FileUtilities.resolveAudioPath(tmpFile.path)
        XCTAssertNotNil(result)
        XCTAssertEqual(result?.path, tmpFile.path)
    }

    // MARK: - AudioFFT DC bin

    func testFFTDCBinIsZero() {
        let fftSize = 1024
        var samples = [Float](repeating: 1.0, count: fftSize) // DC signal (constant offset)
        let result = AudioFFT.magnitudes(samples: samples, fftSize: fftSize)
        XCTAssertFalse(result.isEmpty)
        XCTAssertEqual(result[0], 0, accuracy: 0.001, "DC bin (index 0) should be zeroed")
        _ = samples // suppress unused warning
    }

}
