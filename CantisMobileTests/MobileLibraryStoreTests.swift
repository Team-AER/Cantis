import AVFAudio
import XCTest
@testable import CantisMobile

final class MobileLibraryStoreTests: XCTestCase {
    func testImportingTheSameFileTwiceReusesTheExistingRecording() async throws {
        let directory = URL.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = MobileLibraryStore(root: directory.appending(path: "library"))

        let original = directory.appending(path: "Room tone.caf")
        try writeTone(to: original, frequency: 220)
        let first = try await store.importRecordingReusingDuplicates(from: original)
        XCTAssertFalse(first.reused)

        // A copy under another name is still the same audio.
        let renamed = directory.appending(path: "Room tone copy.caf")
        try FileManager.default.copyItem(at: original, to: renamed)
        let second = try await store.importRecordingReusingDuplicates(from: renamed)
        XCTAssertTrue(second.reused)
        XCTAssertEqual(second.recording.id, first.recording.id)
        var recordings = await store.contents().recordings
        XCTAssertEqual(recordings.map(\.id), [first.recording.id])

        // Recordings saved before digests existed are hashed on demand.
        let folder = store.recordingURL(first.recording).deletingLastPathComponent().deletingLastPathComponent()
        try FileManager.default.removeItem(at: folder.appending(path: "audio.sha256"))
        let legacy = try await store.importRecording(from: original)
        XCTAssertEqual(legacy.id, first.recording.id)
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder.appending(path: "audio.sha256").path))

        let different = directory.appending(path: "Room tone.wav")
        try writeTone(to: different, frequency: 330)
        let third = try await store.importRecordingReusingDuplicates(from: different)
        XCTAssertFalse(third.reused)
        recordings = await store.contents().recordings
        XCTAssertEqual(Set(recordings.map(\.id)), [first.recording.id, third.recording.id])
    }

    private func writeTone(to url: URL, frequency: Float) throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 12_000))
        buffer.frameLength = 12_000
        let samples = try XCTUnwrap(buffer.floatChannelData?[0])
        for index in 0..<Int(buffer.frameLength) {
            samples[index] = 0.25 * sin(2 * .pi * frequency * Float(index) / 48_000)
        }
        try file.write(from: buffer)
    }
}
