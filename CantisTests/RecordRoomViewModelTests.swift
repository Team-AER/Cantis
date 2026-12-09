import AVFoundation
import SwiftData
import XCTest
@testable import Cantis

/// The Mac's Record room: what the card shows, trimming, keeping a recording, and reimagining it on Record's own draft.
@MainActor
final class RecordRoomViewModelTests: XCTestCase {
    private var folder: URL!
    /// A context does not keep its container alive.
    private var container: ModelContainer?
    private var continuations: [AsyncThrowingStream<GenerationProgress, Error>.Continuation] = []
    private var requests: [GenerationParameters] = []

    override func setUp() async throws {
        folder = FileManager.default.temporaryDirectory.appending(path: "RecordRoomTests-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: folder)
        container = nil
        continuations = []
        requests = []
    }

    private func engine() -> NativeInferenceEngine {
        NativeInferenceEngine(modelDirectory: folder.appending(path: "Models", directoryHint: .isDirectory))
    }

    private func room(library: RecordingLibraryViewModel? = nil) throws -> RecordRoomViewModel {
        let draft = GenerationViewModel(engine: engine())
        draft.render = { [unowned self] request in
            requests.append(request)
            let (stream, continuation) = AsyncThrowingStream<GenerationProgress, Error>.makeStream()
            continuations.append(continuation)
            return stream
        }
        let library = library ?? RecordingLibraryViewModel(store: RecordingLibraryStore(root: folder.appending(path: "Recordings")))
        let room = RecordRoomViewModel(recorder: ClipRecorder(limit: 120, minimum: 5, scratch: folder), draft: draft,
                                       recordings: library)
        let container = try ModelContainer(for: GeneratedTrack.self, Preset.self, Tag.self,
                                           configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        self.container = container
        room.context = container.mainContext
        return room
    }

    /// A mono 16-bit WAV of `seconds`, as the recorder writes them (24-bit there; the length is what matters here).
    private func recording(seconds: Double, named name: String = "Kitchen hum") throws -> URL {
        let rate = 48_000.0
        let frames = AVAudioFrameCount(seconds * rate)
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        for frame in 0..<Int(frames) {
            buffer.floatChannelData![0][frame] = Float(sin(Double(frame) * 0.05)) * 0.4
        }
        let scratch = folder.appending(path: "scratch-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        let url = scratch.appending(path: name + ".wav")
        let file = try AVAudioFile(forWriting: url, settings: ClipRecorder.fileSettings(sampleRate: rate, channels: 1),
                                   commonFormat: .pcmFormatFloat32, interleaved: false)
        try file.write(from: buffer)
        file.close()
        return url
    }

    private func settle() async throws {
        for _ in 0..<5 { await Task.yield() }
        try await Task.sleep(for: .milliseconds(40))
    }

    // MARK: Stages

    func testTheCardFollowsTheRecorder() {
        let kept = RecordRoomViewModel.Recording(id: UUID(), title: "Kitchen hum", url: URL(filePath: "/tmp/hum.m4a"),
                                                 duration: 72, createdAt: .now)
        let take = ClipRecorder.Take(url: URL(filePath: "/tmp/hum.wav"), duration: 12)
        typealias Room = RecordRoomViewModel
        XCTAssertEqual(Room.stage(phase: .ready, recording: nil, keeping: false), .empty)
        XCTAssertEqual(Room.stage(phase: .denied("off"), recording: nil, keeping: false), .denied("off"))
        XCTAssertEqual(Room.stage(phase: .denied("off"), recording: kept, keeping: false), .review,
                       "A recording on the card stays listenable when the microphone is refused.")
        XCTAssertEqual(Room.stage(phase: .recording, recording: kept, keeping: false), .recording)
        XCTAssertEqual(Room.stage(phase: .finished(take), recording: nil, keeping: false), .keeping)
        XCTAssertEqual(Room.stage(phase: .ready, recording: nil, keeping: true), .keeping)
        XCTAssertEqual(Room.stage(phase: .failed("Record at least 5 seconds."), recording: nil, keeping: false), .empty,
                       "A recording too short to keep leaves the card as it was.")
        XCTAssertEqual(Room.stage(phase: .failed("Record at least 5 seconds."), recording: kept, keeping: false), .review)
        XCTAssertEqual(Room.stage(phase: .ready, recording: kept, keeping: false), .review)
    }

    func testAShortRecordingSaysWhyAndDismisses() throws {
        let room = try room()
        room.phaseOverride = .failed(ClipRecorder.shortMessage(minimum: 5))
        XCTAssertEqual(room.recordingIssue, "Record at least 5 seconds.")
        XCTAssertEqual(room.stage, .empty)
        room.phaseOverride = .denied(ClipRecorder.deniedMessage)
        XCTAssertEqual(room.deniedMessage, ClipRecorder.deniedMessage)
        XCTAssertEqual(room.stage, .denied(ClipRecorder.deniedMessage))
    }

    // MARK: Keeping

    func testAFinishedRecordingIsKeptInLibraryAndPutOnTheCard() async throws {
        let library = RecordingLibraryViewModel(store: RecordingLibraryStore(root: folder.appending(path: "Recordings")))
        let room = try room(library: library)
        let scratch = try recording(seconds: 12)

        await room.keep(ClipRecorder.Take(url: scratch, duration: 12))

        let kept = try XCTUnwrap(room.recording)
        XCTAssertEqual(library.recordings.map(\.id), [kept.id])
        XCTAssertEqual(kept.title, "Kitchen hum")
        XCTAssertTrue(RecordingLibraryStore.file(kept.url, isInside: library.folder(for: kept.id)),
                      "The card works from the library's copy, not the scratch file.")
        XCTAssertEqual(kept.duration, 12, accuracy: 0.01)
        XCTAssertEqual(room.stage, .review)
        XCTAssertEqual(room.trimStart, 0)
        XCTAssertEqual(room.trimEnd, kept.duration, accuracy: 0.001)
        XCTAssertNil(room.issue)
        XCTAssertFalse(room.keeping)
        // The draft reimagines the whole library recording until Reimagine cuts the kept part.
        XCTAssertEqual(room.draft.mode, .cover)
        XCTAssertEqual(room.draft.sourceAudioURL, kept.url)
        XCTAssertEqual(room.draft.sourceRecordingID, kept.id)
    }

    func testAFailedKeepSaysSoAndLeavesTheRecordingAlone() async throws {
        let room = try room()
        let missing = folder.appending(path: "gone.wav")
        await room.keep(ClipRecorder.Take(url: missing, duration: 12))
        XCTAssertNil(room.recording)
        XCTAssertNotNil(room.issue)
        XCTAssertEqual(room.recordingIssue, room.issue)
        room.dismissIssue()
        XCTAssertNil(room.recordingIssue)
    }

    func testARecordingDeletedInLibraryLeavesTheCard() async throws {
        let library = RecordingLibraryViewModel(store: RecordingLibraryStore(root: folder.appending(path: "Recordings")))
        let room = try room(library: library)
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 8), duration: 8))
        let kept = try XCTUnwrap(room.recording)
        await library.delete(kept.id)
        room.libraryChanged()
        XCTAssertNil(room.recording)
        XCTAssertEqual(room.stage, .empty)
        XCTAssertNil(room.draft.sourceAudioURL)
    }

    // MARK: Trimming

    func testTrimSetsTheTakeLengthAndKeepsTheMinimum() async throws {
        let room = try room()
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 30), duration: 30))
        XCTAssertTrue(room.keepsWhole)
        XCTAssertEqual(room.keptLength, 30, accuracy: 0.01)

        room.setTrim(start: 2, end: 26)
        XCTAssertEqual(room.trimStart, 2)
        XCTAssertEqual(room.trimEnd, 26)
        XCTAssertEqual(room.keptLength, 24, accuracy: 1e-9)
        XCTAssertFalse(room.keepsWhole)
        XCTAssertEqual(RecordRoomViewModel.clock(room.keptLength), "0:24")

        // The ends never cross, and never come closer than five seconds.
        room.setTrim(start: 25)
        XCTAssertEqual(room.trimStart, 21, accuracy: 1e-9)
        room.setTrim(end: 3)
        XCTAssertEqual(room.trimEnd, 26, accuracy: 1e-9)
        XCTAssertEqual(room.keptLength, 5, accuracy: 1e-9)
        // And stay inside the recording.
        room.setTrim(start: -4, end: 99)
        XCTAssertEqual(room.trimStart, 0)
        XCTAssertEqual(room.trimEnd, 30, accuracy: 0.01)
    }

    func testAShortRecordingCanBeKeptWhole() async throws {
        let room = try room()
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 3), duration: 3))
        room.setTrim(start: 1, end: 2)
        XCTAssertEqual(room.trimStart, 0, "A recording under five seconds can't be trimmed shorter.")
        XCTAssertEqual(room.keptLength, 3, accuracy: 0.01)
    }

    // MARK: Reimagining

    func testReimagineCutsTheKeptPartAndLeavesComposeAlone() async throws {
        let compose = GenerationViewModel(engine: engine())
        compose.prompt = "solo piano at dusk"
        compose.tags = ["piano"]
        compose.lyrics = "[Verse]\nlights on the water"
        let room = try room()
        XCTAssertFalse(room.draft === compose)
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 20), duration: 20))
        let kept = try XCTUnwrap(room.recording)
        XCTAssertEqual(room.reimagineHint, "Say how it should sound.")

        room.draft.prompt = "a warm lo-fi band"
        room.draft.tags = ["lofi"]
        room.draft.coverFollow = .loosely
        room.setTrim(start: 2, end: 14)
        XCTAssertNil(room.reimagineHint)
        await room.reimagine()
        try await settle()

        let request = try XCTUnwrap(requests.first)
        XCTAssertEqual(request.mode, .cover)
        XCTAssertEqual(request.prompt, "a warm lo-fi band")
        XCTAssertEqual(request.coverStrength, CoverFollow.loosely.strength)
        let clip = try XCTUnwrap(request.sourceAudioURL)
        XCTAssertNotEqual(clip, kept.url, "The kept part is cut into its own file.")
        XCTAssertEqual(request.duration, 12, accuracy: 0.01, "The take is as long as the kept part.")
        XCTAssertTrue(FileManager.default.fileExists(atPath: clip.path))
        XCTAssertTrue(room.isRendering)

        // Compose's draft is untouched and idle.
        XCTAssertEqual(compose.prompt, "solo piano at dusk")
        XCTAssertEqual(compose.tags, ["piano"])
        XCTAssertEqual(compose.lyrics, "[Verse]\nlights on the water")
        XCTAssertEqual(compose.state, .idle)
        XCTAssertNil(compose.sourceAudioURL)

        // The take lands on Record's card, linked to the recording; the cut part goes.
        let audio = try AudioFixtures.sineWave(duration: 1)
        defer { try? FileManager.default.removeItem(at: audio) }
        continuations[0].yield(.step(current: 4, total: 8))
        try await settle()
        XCTAssertEqual(room.draft.state, .generating)
        continuations[0].yield(.completed(audioURL: audio))
        continuations[0].finish()
        try await settle()
        XCTAssertEqual(room.draft.state, .completed)
        room.renderChanged()

        let take = try XCTUnwrap(room.take)
        XCTAssertEqual(take.sourceRecordingID, kept.id)
        XCTAssertEqual(room.takeCount(kept.id), 1)
        XCTAssertEqual(room.takeNumber, 1)
        XCTAssertEqual(room.listening, .take)
        XCTAssertFalse(FileManager.default.fileExists(atPath: clip.path), "The cut part is temporary.")
        XCTAssertEqual(room.draft.sourceAudioURL, kept.url, "The draft hears the whole recording again.")
        XCTAssertEqual(room.draft.sourceRecordingID, kept.id)
        XCTAssertEqual(compose.state, .idle)

        // Try another cuts again from the library recording, with a fresh seed.
        let firstSeed = requests[0].seed
        await room.reimagine()
        try await settle()
        XCTAssertEqual(requests.count, 2)
        let second = try XCTUnwrap(requests[1].sourceAudioURL)
        XCTAssertNotEqual(second, kept.url)
        XCTAssertTrue(FileManager.default.fileExists(atPath: second.path))
        XCTAssertNotNil(firstSeed)
        room.cancelRender()
        try await settle()
        XCTAssertFalse(room.isRendering)
    }

    func testTheWholeRecordingIsReimaginedWithoutACopy() async throws {
        let room = try room()
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 10), duration: 10))
        let kept = try XCTUnwrap(room.recording)
        room.draft.prompt = "strings"
        await room.reimagine()
        try await settle()
        XCTAssertEqual(requests.first?.sourceAudioURL, kept.url)
        room.cancelRender()
        try await settle()
        XCTAssertTrue(FileManager.default.fileExists(atPath: kept.url.path), "The library recording is never removed.")
    }

    func testAFailedRenderSaysSoAndCanBeDismissed() async throws {
        let room = try room()
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 10), duration: 10))
        room.draft.prompt = "strings"
        await room.reimagine()
        try await settle()
        continuations[0].finish(throwing: CocoaError(.fileReadCorruptFile))
        try await settle()
        guard case .failed = room.draft.state else { return XCTFail("The render should have failed") }
        XCTAssertFalse(room.isRendering)
        XCTAssertNil(room.take)
        room.dismissRenderFailure()
        XCTAssertEqual(room.draft.state, .idle)
    }

    func testNothingToReimagineWithoutARecording() async throws {
        let room = try room()
        room.draft.prompt = "strings"
        XCTAssertEqual(room.reimagineHint, "Record an idea first.")
        await room.reimagine()
        XCTAssertTrue(requests.isEmpty)
    }

    // MARK: Review fixes

    func testQuittingWaitsForARecordingBeingKept() async throws {
        let library = RecordingLibraryViewModel(store: RecordingLibraryStore(root: folder.appending(path: "Recordings")))
        let room = try room(library: library)
        XCTAssertFalse(room.needsToFinishBeforeQuit)
        let take = ClipRecorder.Take(url: try recording(seconds: 30), duration: 30)
        let keeping = Task { await room.keep(take) }
        while !room.needsToFinishBeforeQuit { await Task.yield() }
        // What the app delegate does on ⌘Q before the scratch sweep: wait for it.
        await room.finishBeforeQuit()
        XCTAssertFalse(room.needsToFinishBeforeQuit)
        let kept = try XCTUnwrap(room.recording)
        XCTAssertEqual(library.recordings.map(\.id), [kept.id], "The recording is in Library before the sweep")
        XCTAssertTrue(FileManager.default.fileExists(atPath: kept.url.path))
        await keeping.value
    }

    func testAFailedKeepOffersTryAgainAndDiscard() {
        let take = ClipRecorder.Take(url: URL(filePath: "/tmp/hum.wav"), duration: 12)
        XCTAssertEqual(RecordRoomViewModel.stage(phase: .finished(take), recording: nil, keeping: false, keepIssue: "Disk full"),
                       .keepFailed("Disk full"))
        XCTAssertEqual(RecordRoomViewModel.stage(phase: .finished(take), recording: nil, keeping: true, keepIssue: "Disk full"),
                       .keeping, "Trying again shows the copy under way")
    }

    func testANewRecordingIsShownAndReimagineWaitsWhileItIsKept() async throws {
        let room = try room()
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 10, named: "First"), duration: 10))
        let first = try XCTUnwrap(room.recording)
        room.draft.prompt = "strings"
        XCTAssertNil(room.reimagineHint)

        let second = ClipRecorder.Take(url: try recording(seconds: 90, named: "Second"), duration: 90)
        let keeping = Task { await room.keep(second) }
        while !room.keeping { await Task.yield() }
        XCTAssertEqual(room.reimagineHint, "Wait until the new recording is kept.")
        await room.reimagine()
        XCTAssertTrue(requests.isEmpty, "Nothing renders the old recording while the new one is kept")
        await keeping.value
        XCTAssertEqual(room.recording?.title, "Second")
        XCTAssertNotEqual(room.recording?.id, first.id)
    }

    func testANewRecordingKeptDuringARenderStillComesOntoTheCard() async throws {
        let room = try room()
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 10, named: "First"), duration: 10))
        let first = try XCTUnwrap(room.recording)
        room.draft.prompt = "strings"
        room.setTrim(start: 1, end: 9)
        await room.reimagine()
        try await settle()
        XCTAssertTrue(room.isRendering)
        let cut = try XCTUnwrap(requests.first?.sourceAudioURL)

        await room.keep(ClipRecorder.Take(url: try recording(seconds: 8, named: "Second"), duration: 8))
        let second = try XCTUnwrap(room.recording)
        XCTAssertNotEqual(second.id, first.id, "A kept recording always comes onto the card")

        let audio = try AudioFixtures.sineWave(duration: 1)
        defer { try? FileManager.default.removeItem(at: audio) }
        continuations[0].yield(.completed(audioURL: audio))
        continuations[0].finish()
        try await settle()
        room.renderChanged()
        XCTAssertNil(room.take, "The first recording's take isn't shown on the second's card")
        XCTAssertEqual(room.recording?.id, second.id)
        XCTAssertEqual(room.draft.sourceAudioURL, second.url)
        XCTAssertFalse(FileManager.default.fileExists(atPath: cut.path))
    }

    func testARenderRefusedBeforeItBeginsTidiesUp() async throws {
        let room = try room()
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 10), duration: 10))
        let kept = try XCTUnwrap(room.recording)
        room.draft.prompt = "strings"
        try FileManager.default.removeItem(at: kept.url)
        await room.reimagine()
        guard case .failed = room.draft.state else { return XCTFail("An unreadable recording can't render") }
        XCTAssertTrue(requests.isEmpty)
        XCTAssertFalse(room.isRendering)
        XCTAssertEqual(room.draft.sourceRecordingID, kept.id)
    }

    func testATakeDeletedInLibraryLeavesTheTakeCard() async throws {
        let room = try room()
        await room.keep(ClipRecorder.Take(url: try recording(seconds: 10), duration: 10))
        room.draft.prompt = "strings"
        await room.reimagine()
        try await settle()
        let audio = try AudioFixtures.sineWave(duration: 1)
        defer { try? FileManager.default.removeItem(at: audio) }
        continuations[0].yield(.completed(audioURL: audio))
        continuations[0].finish()
        try await settle()
        room.renderChanged()
        let take = try XCTUnwrap(room.take)
        let context = try XCTUnwrap(room.context)
        context.delete(take)
        try context.save()
        room.libraryChanged()
        XCTAssertNil(room.take)
        XCTAssertEqual(room.listening, .recording)
    }

    // MARK: Words

    func testWordsForTimesAndTakes() {
        XCTAssertEqual(RecordRoomViewModel.clock(0), "0:00")
        XCTAssertEqual(RecordRoomViewModel.clock(62.9), "1:02")
        XCTAssertEqual(RecordRoomViewModel.clock(120), "2:00")
        XCTAssertEqual(RecordRoomViewModel.takes(0), "no takes yet")
        XCTAssertEqual(RecordRoomViewModel.takes(1), "1 take")
        XCTAssertEqual(RecordRoomViewModel.takes(3), "3 takes")
        let now = Date(timeIntervalSince1970: 1_800_000_000)
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = TimeZone(identifier: "UTC")!
        XCTAssertEqual(RecordRoomViewModel.when(now.addingTimeInterval(-20), now: now, calendar: calendar), "Just now")
        XCTAssertEqual(RecordRoomViewModel.when(now.addingTimeInterval(-86_400), now: now, calendar: calendar), "Yesterday")
    }
}
