import Foundation
import XCTest
@testable import Cantis

final class RecordingLibraryStoreTests: XCTestCase {
    private var root: URL!
    private var sources: [URL] = []

    override func setUp() {
        root = FileManager.default.temporaryDirectory.appending(path: "Cantis-recordings-\(UUID())", directoryHint: .isDirectory)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        sources.forEach { try? FileManager.default.removeItem(at: $0) }
    }

    private func tone(_ frequency: Double, named name: String) throws -> URL {
        let generated = try AudioFixtures.sineWave(frequency: frequency, duration: 0.5)
        let folder = FileManager.default.temporaryDirectory.appending(path: "Cantis-source-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let named = folder.appending(path: name)
        try FileManager.default.moveItem(at: generated, to: named)
        sources.append(folder)
        return named
    }

    func testImportCopiesTheAudioAndSurvivesRelaunch() async throws {
        let source = try tone(440, named: "Morning take.wav")
        let store = RecordingLibraryStore(root: root)
        let result = try await store.importRecording(from: source)

        XCTAssertFalse(result.reused)
        XCTAssertEqual(result.recording.originalName, "Morning take.wav")
        XCTAssertEqual(result.recording.title, "Morning take")
        XCTAssertEqual(result.recording.duration, 0.5, accuracy: 0.002)
        let copy = store.audioURL(result.recording)
        XCTAssertTrue(store.holds(copy))
        XCTAssertFalse(store.holds(source))
        let bytes = try Data(contentsOf: source)
        try FileManager.default.removeItem(at: source)
        XCTAssertEqual(try Data(contentsOf: copy), bytes)

        let contents = await RecordingLibraryStore(root: root).contents()
        XCTAssertEqual(contents.recordings, [result.recording])
        XCTAssertTrue(contents.issues.isEmpty)
        XCTAssertTrue(contents.missingAudio.isEmpty)
    }

    func testByteIdenticalImportReusesTheExistingRecording() async throws {
        let first = try tone(440, named: "Riff.wav")
        let renamedCopy = try tone(440, named: "Riff (copy).wav")
        XCTAssertEqual(try Data(contentsOf: first), try Data(contentsOf: renamedCopy))
        let store = RecordingLibraryStore(root: root)

        let original = try await store.importRecording(from: first)
        let again = try await store.importRecording(from: renamedCopy)

        XCTAssertTrue(again.reused)
        XCTAssertEqual(again.recording, original.recording)
        let contents = await store.contents()
        XCTAssertEqual(contents.recordings.map(\.id), [original.recording.id])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path).count, 1)
    }

    func testSameSizeWithDifferentContentIsANewRecording() async throws {
        let low = try tone(440, named: "Take.wav")
        let high = try tone(660, named: "Take.wav")
        let size: (URL) throws -> Int? = { try $0.resourceValues(forKeys: [.fileSizeKey]).fileSize }
        XCTAssertEqual(try size(low), try size(high))
        XCTAssertNotEqual(try Data(contentsOf: low), try Data(contentsOf: high))
        let store = RecordingLibraryStore(root: root)

        let first = try await store.importRecording(from: low)
        let second = try await store.importRecording(from: high)

        XCTAssertFalse(second.reused)
        XCTAssertNotEqual(first.recording.id, second.recording.id)
        let contents = await store.contents()
        XCTAssertEqual(Set(contents.recordings.map(\.id)), [first.recording.id, second.recording.id])
        XCTAssertEqual(try Data(contentsOf: store.audioURL(second.recording)), try Data(contentsOf: high))
    }

    func testDeleteRemovesTheRecordingAndItsFolder() async throws {
        let store = RecordingLibraryStore(root: root)
        let kept = try await store.importRecording(from: try tone(440, named: "Keep.wav")).recording
        let removed = try await store.importRecording(from: try tone(550, named: "Remove.wav")).recording
        let removedAudio = store.audioURL(removed)

        try await store.deleteRecording(removed.id)

        XCTAssertFalse(FileManager.default.fileExists(atPath: removedAudio.deletingLastPathComponent().deletingLastPathComponent().path))
        let contents = await store.contents()
        XCTAssertEqual(contents.recordings, [kept])
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root.path), [kept.id.uuidString])
        // Deleting again is harmless.
        try await store.deleteRecording(removed.id)
    }

    func testARecordingWithUnreadableDetailsCanStillBeDeleted() async throws {
        let store = RecordingLibraryStore(root: root)
        let recording = try await store.importRecording(from: try tone(440, named: "Damaged.wav")).recording
        let folder = store.audioURL(recording).deletingLastPathComponent().deletingLastPathComponent()
        try Data("{".utf8).write(to: folder.appending(path: "recording.json"))

        let damaged = await store.contents()
        XCTAssertTrue(damaged.recordings.isEmpty)
        XCTAssertEqual(damaged.issues.map(\.recordingID), [recording.id])

        try await store.deleteRecording(recording.id)
        let contents = await store.contents()
        XCTAssertTrue(contents.issues.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder.path))
    }

    func testRejectsFilesWithoutAudio() async throws {
        let folder = FileManager.default.temporaryDirectory.appending(path: "Cantis-source-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        sources.append(folder)
        let text = folder.appending(path: "notes.wav")
        try Data("not audio".utf8).write(to: text)
        let store = RecordingLibraryStore(root: root)

        do {
            _ = try await store.importRecording(from: text)
            XCTFail("A file without audio must not be imported.")
        } catch {}
        let contents = await store.contents()
        XCTAssertTrue(contents.recordings.isEmpty)
    }

    func testWaveformIsNormalisedAndCached() async throws {
        let store = RecordingLibraryStore(root: root)
        let recording = try await store.importRecording(from: try tone(440, named: "Wave.wav")).recording
        let cache = store.waveformCacheURL(recording)

        let peaks = try RecordingLibraryStore.waveform(of: store.audioURL(recording), cache: cache)

        XCTAssertEqual(peaks.count, RecordingLibraryStore.waveformBins)
        XCTAssertEqual(peaks.max() ?? 0, 1, accuracy: 0.0001)
        XCTAssertEqual(try Data(contentsOf: cache).count, RecordingLibraryStore.waveformBins)
        let cached = try RecordingLibraryStore.waveform(of: URL(fileURLWithPath: "/nonexistent.wav"), cache: cache)
        XCTAssertEqual(cached.count, peaks.count)
    }
}
