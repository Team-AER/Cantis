import Foundation
import XCTest
@testable import Cantis

@MainActor
final class RecordingLibraryViewModelTests: XCTestCase {
    private var root: URL!
    private var files: [URL] = []

    override func setUp() {
        root = FileManager.default.temporaryDirectory.appending(path: "Cantis-recordings-\(UUID())", directoryHint: .isDirectory)
    }

    override func tearDown() {
        try? FileManager.default.removeItem(at: root)
        files.forEach { try? FileManager.default.removeItem(at: $0) }
    }

    private func tone(_ frequency: Double) throws -> URL {
        let url = try AudioFixtures.sineWave(frequency: frequency, duration: 0.5)
        files.append(url)
        return url
    }

    func testTheLibraryIsNotEmptyUntilItHasBeenRead() async {
        let library = RecordingLibraryViewModel(store: RecordingLibraryStore(root: root))
        XCTAssertFalse(library.loaded)
        await library.reload()
        XCTAssertTrue(library.loaded)
        XCTAssertTrue(library.recordings.isEmpty)
    }

    func testFilesArrivingDuringAnImportJoinIt() async throws {
        let library = RecordingLibraryViewModel(store: RecordingLibraryStore(root: root))
        let first = try tone(440), second = try tone(550)

        async let running: Void = library.importFiles([first])
        await Task.yield()
        await library.importFiles([second])
        await running

        XCTAssertFalse(library.importing)
        XCTAssertEqual(library.recordings.count, 2)
        XCTAssertNil(library.errorMessage)
    }

    func testAWaveformIsReadOnceAndCancelledReadsLeaveNoCache() async throws {
        let store = RecordingLibraryStore(root: root)
        let library = RecordingLibraryViewModel(store: store)
        await library.importFiles([try tone(440)])
        let recording = try XCTUnwrap(library.recordings.first)

        let cancelled = Task.detached {
            withUnsafeCurrentTask { $0?.cancel() }
            return try RecordingLibraryStore.waveform(of: store.audioURL(recording), cache: store.waveformCacheURL(recording))
        }
        do {
            _ = try await cancelled.value
            XCTFail("A cancelled read must stop.")
        } catch {}
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.waveformCacheURL(recording).path))

        library.loadWaveform(for: recording)
        library.loadWaveform(for: recording)
        let deadline = ContinuousClock.now + .seconds(5)
        while library.waveforms[recording.id] == nil, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(library.waveforms[recording.id]?.count, RecordingLibraryStore.waveformBins)
    }
}
