import AVFAudio
import XCTest
@testable import Cantis

final class MixTrackExportTests: XCTestCase {
    func testTrackFilesStayAlignedAndIndependentOfMixerAndExistingExports() throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let store = MixSessionStore(root: root)
        let url = try AudioFixtures.sineWave(duration: 1, sampleRate: 48_000)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: url)
        }
        var mix = MixSession(title: "../Take: \n" + String(repeating: "🎹", count: 100))
        var track = try XCTUnwrap(store.importAudio(url, into: mix.id, name: "Lead / Voice").first)
        mix.tracks = [track]
        track.id = UUID()
        track.offset = 0.25
        track.trimStart = 0.25
        track.trimEnd = 0.5
        track.isMuted = true
        track.gainDB = -24
        mix.tracks.append(track)
        let exported = try store.exportTracks(mix, into: root)
        XCTAssertEqual(exported.deletingLastPathComponent().standardizedFileURL.path, root.standardizedFileURL.path)
        let tracks = try FileManager.default.contentsOfDirectory(at: exported, includingPropertiesForKeys: nil)
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        XCTAssertEqual(tracks.map(\.lastPathComponent), ["01 Lead Voice.wav", "02 Lead Voice.wav"])
        let file = try AVAudioFile(forReading: tracks[1])
        XCTAssertEqual(file.length, 48_000)
        XCTAssertEqual(file.processingFormat.channelCount, 1)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: 48_000))
        try file.read(into: buffer)
        let samples = UnsafeBufferPointer(start: try XCTUnwrap(buffer.floatChannelData)[0], count: 48_000)
        XCTAssertEqual(samples[..<12_000].map(abs).max(), 0)
        XCTAssertEqual(samples[12_000..<24_000].map(abs).max() ?? 0, 0.5, accuracy: 0.0001)
        XCTAssertEqual(samples[24_000...].map(abs).max(), 0)
        let another = try store.exportTracks(mix, into: root)
        XCTAssertNotEqual(another, exported)
        XCTAssertTrue(FileManager.default.fileExists(atPath: tracks[1].path))
    }
}
