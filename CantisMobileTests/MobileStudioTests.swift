import AVFAudio
import XCTest
@testable import CantisMobile

@MainActor
final class MobileStudioTests: XCTestCase {
    func testModelDefaultsAndClipGeometry() throws {
        var draft = MobileComposition()
        draft.prompt = "Soft piano"
        XCTAssertEqual(draft.profile, .sft)
        XCTAssertEqual(draft.compute, .gpu)
        for preset in MobilePreset.allCases {
            draft.duration = preset
            let request = draft.request(seed: 44)
            XCTAssertEqual(request.numSteps, 60)
            XCTAssertEqual(request.cfgScale, 15)
            XCTAssertEqual(request.duration, Double(preset.rawValue))
            let source = [Float](repeating: 0, count: 64 * preset.frames)
            let context = try MobileAudioGeometry.context(source: source, preset: preset)
            XCTAssertEqual(context.count, preset.frames * 128)
            XCTAssertThrowsError(try MobileAudioGeometry.context(source: [], preset: preset))
        }
    }

    func testShortRecordingKeepsItsOriginalAndSurvivesDraftRelaunch() async throws {
        let directory = URL.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let source = directory.appending(path: "Test piano.caf")
        try writeTone(to: source)

        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let library = MobileLibraryStore(root: directory.appending(path: "library"))
        let studio = MobileStudio(defaults: defaults, libraryStore: library)
        try await studio.useSource(source)
        XCTAssertEqual(studio.draft.mode, .cover)
        XCTAssertTrue(FileManager.default.fileExists(atPath: source.path))
        let recordings = await library.contents().recordings
        XCTAssertEqual(recordings.map(\.originalName), ["Test piano.caf"])
        let copy = try XCTUnwrap(studio.draft.source?.url)
        XCTAssertNotEqual(copy, source)
        let reopened = MobileStudio(defaults: defaults, libraryStore: library)
        XCTAssertEqual(reopened.draft.source?.url, copy)
        for preset in MobilePreset.allCases {
            let decoded = try MobileAudioGeometry.decode(copy, preset: preset, padToPreset: true)
            XCTAssertEqual(decoded.latentFrames, preset.frames)
            XCTAssertEqual(decoded.duration, 0.25, accuracy: 0.002)
            XCTAssertEqual(decoded.pcm.last, 0)
        }
        try reopened.useReference(try XCTUnwrap(recordings.first))
        XCTAssertEqual(reopened.draft.mode, .extract)
        XCTAssertEqual(reopened.draft.reference?.url, copy)
    }

    private func writeTone(to url: URL) throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48_000, channels: 1))
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 12_000))
        buffer.frameLength = buffer.frameCapacity
        let channel = try XCTUnwrap(buffer.floatChannelData?[0])
        for i in 0..<Int(buffer.frameLength) { channel[i] = 0.2 * sin(Float(i) * 0.03) }
        try file.write(from: buffer)
    }
}
