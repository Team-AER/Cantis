import AVFAudio
import XCTest
@testable import CantisMobile

/// The Record room's own state on iPhone and iPad: its stages, the trim and what it makes of a take, the cut part it
/// hands the renderer, and that it never touches Compose's draft.
@MainActor
final class MobileRecordRoomStateTests: XCTestCase {
    private var directory: URL!
    private var suite: String!
    private var defaults: UserDefaults!
    private var studio: MobileStudio!
    private var room: MobileRecordRoom!

    override func setUp() async throws {
        directory = URL.temporaryDirectory.appending(path: "record-room-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        suite = UUID().uuidString
        defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        studio = MobileStudio(defaults: defaults, libraryStore: MobileLibraryStore(root: directory.appending(path: "Library")))
        room = MobileRecordRoom(studio: studio, player: MobilePlayer(), defaults: defaults,
                                scratch: directory.appending(path: "Scratch", directoryHint: .isDirectory))
        try FileManager.default.createDirectory(at: directory.appending(path: "Scratch"), withIntermediateDirectories: true)
    }

    override func tearDown() async throws {
        room = nil
        studio = nil
        defaults.removePersistentDomain(forName: suite)
        try? FileManager.default.removeItem(at: directory)
    }

    // MARK: Stages

    func testKeepingOpensReviewAndRecordAgainLeavesTheRecordingInLibrary() async throws {
        XCTAssertEqual(room.stage, .capture)
        XCTAssertTrue(room.earlier.isEmpty, "A first visit lists no recordings.")
        let source = try writeTone(named: "Kitchen hum.wav", seconds: 20)

        let kept = await room.keep(fileAt: source)
        XCTAssertTrue(kept)
        XCTAssertEqual(room.stage, .review)
        let recording = try XCTUnwrap(room.recording)
        XCTAssertEqual(recording.title, "Kitchen hum")
        XCTAssertEqual(room.trim.lowerBound, 0)
        XCTAssertEqual(room.trim.upperBound, 20, accuracy: 0.01)
        XCTAssertEqual(room.earlier.map(\.id), [recording.id])
        XCTAssertFalse(room.keeping)

        room.recordAgain()
        XCTAssertEqual(room.stage, .capture)
        XCTAssertNil(room.recording)
        await room.refresh()
        XCTAssertEqual(room.earlier.map(\.id), [recording.id], "The recording stays in Library.")
        XCTAssertTrue(MobileLibraryStore.hasFile(at: studio.libraryStore.recordingURL(recording)))

        room.open(recording)
        XCTAssertEqual(room.stage, .review)
        XCTAssertEqual(room.recording?.id, recording.id)
    }

    func testFinishingDoesNothingUntilTheRecorderHasATake() async {
        await room.keepFinished()
        XCTAssertEqual(room.stage, .capture)
        room.recorder.clearFinished()
        XCTAssertNil(room.recording)
    }

    func testAFileThatIsNotAudioIsNotKept() async throws {
        let text = directory.appending(path: "notes.wav")
        try Data("not audio".utf8).write(to: text)
        let kept = await room.keep(fileAt: text)
        XCTAssertFalse(kept)
        XCTAssertEqual(room.stage, .capture)
        XCTAssertNotNil(room.message)
    }

    // MARK: Trim, length and slot

    func testTrimHoldsToTheLimitAndTheShortestPart() {
        typealias Room = MobileRecordRoom
        let long = 48.0
        var range = 0.0...30.0
        range = Room.trimmed(range, moving: .end, to: 45, duration: long)
        XCTAssertEqual(range, 0...30, "No more than the limit is kept.")
        range = Room.trimmed(range, moving: .start, to: 20, duration: long)
        XCTAssertEqual(range, 20...30)
        range = Room.trimmed(range, moving: .end, to: 45, duration: long)
        XCTAssertEqual(range, 20...45)
        range = Room.trimmed(range, moving: .start, to: 44.8, duration: long)
        XCTAssertEqual(range, 44...45, "At least a second is kept.")
        range = Room.trimmed(range, moving: .start, to: -3, duration: long)
        XCTAssertEqual(range, 15...45, "Moving the start back keeps within the limit of the end.")
        range = Room.trimmed(0...0.6, moving: .end, to: 0.1, duration: 0.6)
        XCTAssertEqual(range, 0...0.6, "A recording shorter than a second keeps all of itself.")
    }

    func testTheKeptPartDecidesTheTakeLengthAndItsSlot() async throws {
        await room.keep(fileAt: try writeTone(named: "Riff.wav", seconds: 20))
        XCTAssertEqual(room.takeSeconds, 20, accuracy: 0.01)
        XCTAssertEqual(room.renderPreset, .long)

        room.moveTrim(.end, to: 12)
        XCTAssertEqual(room.kept, 12, accuracy: 0.001)
        XCTAssertEqual(room.takeSeconds, 12, accuracy: 0.001)
        XCTAssertEqual(room.renderPreset, .short)

        room.moveTrim(.end, to: 15)
        XCTAssertEqual(room.renderPreset, .short, "Fifteen seconds still fits the short slot.")
        room.moveTrim(.start, to: 2)
        room.moveTrim(.end, to: 17.5)
        XCTAssertEqual(room.kept, 15.5, accuracy: 0.001)
        XCTAssertEqual(room.renderPreset, .long)

        room.brief.prompt = "a string quartet"
        room.brief.follow = .loosely
        let plan = room.plan
        XCTAssertEqual(plan.mode, .cover)
        XCTAssertEqual(plan.source?.recordingID, room.recording?.id)
        XCTAssertEqual(plan.request(seed: 3).duration, 15.5, accuracy: 0.001)
        XCTAssertEqual(plan.request(seed: 3).coverStrength, 0.4)
    }

    // MARK: The cut part

    func testTheCutPartIsTemporaryAndTheRecordingIsNeverTouched() async throws {
        await room.keep(fileAt: try writeTone(named: "Hum.wav", seconds: 10))
        let recording = try XCTUnwrap(room.recording)
        let original = studio.libraryStore.recordingURL(recording)

        // The whole recording needs no copy: the part is the recording's own file.
        let whole = try await room.prepareClip().url
        XCTAssertEqual(whole, original)

        room.moveTrim(.start, to: 2)
        room.moveTrim(.end, to: 7)
        let part = try await room.prepareClip().url
        XCTAssertNotEqual(part, original)
        XCTAssertTrue(part.deletingLastPathComponent().lastPathComponent.hasPrefix(TemporaryWork.prefix))
        let file = try AVAudioFile(forReading: part)
        XCTAssertEqual(Double(file.length) / file.fileFormat.sampleRate, 5, accuracy: 0.01)
        let again = try await room.prepareClip().url
        XCTAssertEqual(again, part, "An unchanged part is cut once.")

        room.moveTrim(.end, to: 6)
        let shorter = try await room.prepareClip().url
        XCTAssertNotEqual(shorter, part)
        XCTAssertFalse(FileManager.default.fileExists(atPath: part.path), "The earlier cut goes.")

        room.recordAgain()
        XCTAssertFalse(FileManager.default.fileExists(atPath: shorter.path))
        XCTAssertTrue(MobileLibraryStore.hasFile(at: original), "The recording in Library is never removed.")
    }

    func testCutsWaitForEachOther() async throws {
        await room.keep(fileAt: try writeTone(named: "Hum.wav", seconds: 10))
        let room: MobileRecordRoom = try XCTUnwrap(self.room)
        room.moveTrim(.start, to: 1)
        async let first = room.prepareClip()
        await Task.yield()
        room.moveTrim(.end, to: 5)
        async let second = room.prepareClip()
        let (a, b) = try await (first, second)
        XCTAssertEqual(b.range, 1...5)
        XCTAssertTrue(a.range == b.range || !FileManager.default.fileExists(atPath: a.url.path),
                      "The first cut goes only once the second is done with it.")
        let file = try AVAudioFile(forReading: b.url)
        XCTAssertEqual(Double(file.length) / file.fileFormat.sampleRate, 4, accuracy: 0.01)
    }

    // MARK: Presence

    func testPlaybackKeepsTheMicrophoneClosed() async {
        room.isAudible = { true }
        await room.arrive(UUID(), active: true)
        XCTAssertFalse(room.wantsMonitoring)
        XCTAssertFalse(room.recorder.isMonitoring)
    }

    func testLeavingClosesTheMicrophoneAtOnceAndWindowsCountApart() async throws {
        try XCTSkipUnless(AVAudioApplication.shared.recordPermission == .granted,
                          "Opening the microphone needs the permission already granted.")
        let one = UUID(), two = UUID()
        await room.arrive(one, active: true)
        await room.arrive(two, active: true)
        XCTAssertTrue(room.wantsMonitoring)
        XCTAssertTrue(room.recorder.isMonitoring)
        room.leave(one)
        XCTAssertTrue(room.recorder.isMonitoring, "Another window still shows the room.")
        room.deactivate(two)
        XCTAssertFalse(room.wantsMonitoring)
        XCTAssertFalse(room.recorder.isMonitoring, "An inactive window closes the meter at once.")
        await room.arrive(two, active: true)
        XCTAssertTrue(room.recorder.isMonitoring)
        room.leave(two)
        XCTAssertFalse(room.recorder.isMonitoring)
    }

    func testANewRoomCanRecordAndDiscardIsHarmless() {
        XCTAssertTrue(room.canRecord)
        XCTAssertFalse(room.holdsUnkeptRecording)
        room.discardRecording()
        XCTAssertFalse(room.keepFailed)
    }

    // MARK: Reuse

    func testReusingARecordTakeFollowsTheLibraryRecording() async throws {
        await room.keep(fileAt: try writeTone(named: "Hum.wav", seconds: 10))
        let recording = try XCTUnwrap(room.recording)
        room.moveTrim(.end, to: 4)
        room.brief.prompt = "a brass band"
        let part = try await room.prepareClip()
        var run = RenderMeasurement(id: UUID(), started: .now, preset: .short, prompt: "a brass band", lyrics: "", seed: 3,
                                    profile: .sft, steps: 60, guidanceScale: 15, decoderCompute: .gpu, pairedGuidance: true)
        run.composition = room.composition(source: MobileAudioInput(recording: recording, url: part.url, duration: 4))
        studio.reuse(run)
        XCTAssertEqual(studio.draft.mode, .cover)
        XCTAssertEqual(studio.draft.source?.url, studio.libraryStore.recordingURL(recording))
        XCTAssertEqual(studio.draft.source?.recordingID, recording.id)
        XCTAssertEqual(studio.draft.source?.duration ?? 0, 10, accuracy: 0.01)
        XCTAssertNil(studio.draft.validationIssue)
    }

    // MARK: Compose's draft

    func testTheRoomNeverTouchesComposesDraft() async throws {
        studio.draft.prompt = "Gentle solo piano"
        studio.draft.tagsText = "piano, calm"
        studio.draft.duration = .short
        let draft = try canonical(JSONEncoder().encode(studio.draft))

        await room.keep(fileAt: try writeTone(named: "Idea.wav", seconds: 8))
        room.brief.prompt = "a warm lo-fi band"
        room.brief.tags = ["lofi", "jazz"]
        room.pendingTag = "brushes"
        room.brief.lyrics = "la la la"

        // Without a model, Reimagine offers to set one up, as Compose's Generate does.
        var opened = false
        await room.reimagine { opened = true }
        XCTAssertEqual(opened, room.needsSetup)

        let composition = room.composition(source: nil)
        XCTAssertEqual(composition.prompt, "a warm lo-fi band")
        XCTAssertEqual(composition.tags, ["lofi", "jazz", "brushes"])
        XCTAssertEqual(composition.lyrics, "la la la")

        // A render started for the room reports its trouble to the room, never to Compose.
        let source = try XCTUnwrap(room.plan.source)
        let id = studio.start(room.composition(source: source), from: .record)
        if id == nil {
            XCTAssertNil(studio.message)
            XCTAssertNotNil(studio.recordMessage)
        }
        XCTAssertEqual(try canonical(JSONEncoder().encode(studio.draft)), draft)
        XCTAssertEqual(try canonical(XCTUnwrap(defaults.data(forKey: "studio.compose.draft"))), draft)
        XCTAssertEqual(studio.activeOrigin, .compose, "Nothing renders, so Compose owns the stage again.")
    }

    func testTheBriefIsKeptApartAcrossLaunches() {
        room.brief.prompt = "a brass band"
        room.brief.follow = .somewhat
        let reopened = MobileRecordRoom(studio: studio, player: MobilePlayer(), defaults: defaults, scratch: directory)
        XCTAssertEqual(reopened.brief.prompt, "a brass band")
        XCTAssertEqual(reopened.brief.follow, .somewhat)
        XCTAssertEqual(studio.draft.prompt, "")
    }

    func testValidationAsksForARecordingThenABrief() async throws {
        XCTAssertEqual(room.validationIssue, "Record or choose a recording first.")
        XCTAssertFalse(room.canReimagine)
        await room.keep(fileAt: try writeTone(named: "Idea.wav", seconds: 6))
        room.brief = MobileRecordBrief()
        XCTAssertEqual(room.validationIssue, "Describe what it should become, or add a style.")
        room.pendingTag = "lofi"
        XCTAssertNil(room.validationIssue, "A tag still being typed counts.")
    }

    // MARK: Naming

    func testRenamingKeepsTheAudio() async throws {
        await room.keep(fileAt: try writeTone(named: "Thursday evening.wav", seconds: 6))
        let before = try XCTUnwrap(room.recording)
        await room.rename(to: "Kitchen hum")
        let after = try XCTUnwrap(room.recording)
        XCTAssertEqual(after.id, before.id)
        XCTAssertEqual(after.title, "Kitchen hum")
        XCTAssertTrue(MobileLibraryStore.hasFile(at: studio.libraryStore.recordingURL(after)))
        let listed = await studio.libraryStore.contents().recordings
        XCTAssertEqual(listed.map(\.title), ["Kitchen hum"])
    }

    func testANewRecordingIsNamedForThePartOfTheDay() throws {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = try XCTUnwrap(TimeZone(identifier: "UTC"))
        calendar.locale = Locale(identifier: "en_US")
        // Thursday 10 December 2026.
        let day = try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 12, day: 10)))
        func name(_ hour: Int) -> String {
            MobileRecordRoom.defaultName(at: day.addingTimeInterval(Double(hour) * 3600), calendar: calendar)
        }
        XCTAssertTrue(name(9).hasSuffix(" morning"))
        XCTAssertTrue(name(14).hasSuffix(" afternoon"))
        XCTAssertTrue(name(20).hasSuffix(" evening"))
        XCTAssertTrue(name(23).hasSuffix(" night"))
        XCTAssertFalse(name(20).contains(":"), "A file name never holds a colon.")
    }

    // MARK: Workspace rules

    func testSpaceStartsAndStopsARecordingInRecord() {
        XCTAssertEqual(MobileSpaceTarget.resolve(inMix: false, mixAvailable: false, mixPlaying: false, takeLoaded: false,
                                                 takePlaying: false, recordCapture: true), .record)
        XCTAssertEqual(MobileSpaceTarget.resolve(inMix: false, mixAvailable: false, mixPlaying: false, takeLoaded: true,
                                                 takePlaying: true, recordCapture: true), .take,
                       "Something audible is paused first.")
        XCTAssertEqual(MobileSpaceTarget.resolve(inMix: false, mixAvailable: false, mixPlaying: false, takeLoaded: false,
                                                 takePlaying: false, recording: true), .record)
        XCTAssertNil(MobileSpaceTarget.resolve(inMix: false, mixAvailable: false, mixPlaying: false, takeLoaded: false,
                                               takePlaying: false))
    }

    func testTheRenderStripLeadsBackToThePageThatStartedIt() {
        XCTAssertEqual(MobileSection(origin: .record), .record)
        XCTAssertEqual(MobileSection(origin: .compose), .compose)
        XCTAssertEqual(MobileSection.tabs(wide: false), [.compose, .record, .sounds, .library, .mix])
        XCTAssertEqual(MobileSection.pages, [.compose, .record, .sounds, .library, .mix])
        XCTAssertEqual(MobileSection.tabs(wide: true).last, .models, "Models stays at the foot of the sidebar.")
    }

    func testTimeLeftIsOnlyGuessedOnceTheRenderHasSaidEnough() {
        XCTAssertNil(MobileRecordTake.estimate(elapsed: 10, fraction: 0.05))
        XCTAssertNil(MobileRecordTake.estimate(elapsed: 1, fraction: 0.5))
        XCTAssertEqual(MobileRecordTake.estimate(elapsed: 10, fraction: 0.25), "about 30 seconds left")
        XCTAssertEqual(MobileRecordTake.estimate(elapsed: 30, fraction: 0.9), "a few seconds left")
        XCTAssertEqual(MobileRecordTake.estimate(elapsed: 30, fraction: 0.25), "about 2 minutes left")
    }

    // MARK: Helpers

    /// JSON with its keys in order, so two encodings of the same value compare equal.
    private func canonical(_ data: Data) throws -> Data {
        try JSONSerialization.data(withJSONObject: JSONSerialization.jsonObject(with: data), options: .sortedKeys)
    }

    private func writeTone(named name: String, seconds: Double) throws -> URL {
        let url = directory.appending(path: name)
        let rate = 16_000.0
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1))
        let file = try AVAudioFile(forWriting: url, settings: format.settings)
        let frames = AVAudioFrameCount(seconds * rate)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        let samples = try XCTUnwrap(buffer.floatChannelData?[0])
        for index in 0..<Int(frames) {
            samples[index] = 0.25 * sin(2 * .pi * 220 * Float(index) / Float(rate))
        }
        try file.write(from: buffer)
        return url
    }
}
