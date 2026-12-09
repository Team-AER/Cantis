import AVFoundation
import SwiftData
import XCTest
@testable import Cantis

/// "Follow the recording": the cover-strength rule, the musical names and the request field.
final class CoverFollowTests: XCTestCase {
    func testCoverStepsMatchUpstreamFloor() {
        // Python `int(n * s)` for the same inputs.
        let strengths = [1.0, 0.6, 0.4, 0.7, 0.2, 0.0, 0.35, 0.9]
        let expected: [Int: [Int]] = [
            8: [8, 4, 3, 5, 1, 0, 2, 7],
            20: [20, 12, 8, 14, 4, 0, 7, 18],
            32: [32, 19, 12, 22, 6, 0, 11, 28],
            60: [60, 36, 24, 42, 12, 0, 21, 54],
        ]
        for (total, steps) in expected {
            XCTAssertEqual(strengths.map { MusicRenderIO.coverSteps(total: total, strength: $0) }, steps, "\(total) steps")
        }
    }

    func testCoverStepsHoldOddStrengths() {
        XCTAssertEqual(MusicRenderIO.coverSteps(total: 8, strength: 1.5), 8)
        XCTAssertEqual(MusicRenderIO.coverSteps(total: 8, strength: -1), 0)
        XCTAssertEqual(MusicRenderIO.coverSteps(total: 8, strength: .nan), 8)
        XCTAssertEqual(MusicRenderIO.coverSteps(total: 0, strength: 0.5), 0)
    }

    func testFollowNamesMapToStrengths() {
        XCTAssertEqual(CoverFollow.allCases.map(\.title), ["Closely", "Somewhat", "Loosely"])
        XCTAssertEqual(CoverFollow.allCases.map(\.strength), [1.0, 0.6, 0.4])
        XCTAssertEqual(CoverFollow.standard, .closely)
        XCTAssertEqual(CoverFollow(strength: 1), .closely)
        XCTAssertEqual(CoverFollow(strength: 0.55), .somewhat)
        XCTAssertEqual(CoverFollow(strength: 0.1), .loosely)
    }

    func testCoverStrengthDefaultsAndDecodesWhenMissing() throws {
        XCTAssertEqual(GenerationParameters.default.coverStrength, 1.0)
        var request = GenerationParameters.default
        request.coverStrength = 0.4
        let data = try JSONEncoder().encode(request)
        XCTAssertEqual(try JSONDecoder().decode(GenerationParameters.self, from: data).coverStrength, 0.4)

        var fields = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        fields.removeValue(forKey: "coverStrength")
        let older = try JSONSerialization.data(withJSONObject: fields)
        XCTAssertEqual(try JSONDecoder().decode(GenerationParameters.self, from: older).coverStrength, 1.0)
    }

    func testOnlyAPartialCoverSwitchesConditioning() throws {
        #if canImport(CoreAI)
        guard #available(macOS 27.0, *) else { throw XCTSkip("Core AI needs macOS 27.") }
        var request = GenerationParameters.default
        request.mode = .cover
        XCTAssertFalse(CoreAIRenderSteps.releasesCover(request), "Full strength renders exactly as before.")
        request.coverStrength = 0.6
        XCTAssertTrue(CoreAIRenderSteps.releasesCover(request))
        request.coverStrength = .nan
        XCTAssertFalse(CoreAIRenderSteps.releasesCover(request))
        request.coverStrength = 0.4
        for mode in [GenerationMode.text2music, .repaint, .extract, .instrumentLayer] {
            request.mode = mode
            XCTAssertFalse(CoreAIRenderSteps.releasesCover(request), "\(mode)")
        }
        #else
        throw XCTSkip("Core AI is unavailable.")
        #endif
    }

    func testDecoderContextInterleavesLatentsWithAMask() throws {
        #if canImport(CoreAI)
        guard #available(macOS 27.0, *) else { throw XCTSkip("Core AI needs macOS 27.") }
        let source = (0..<(3 * 64)).map(Float.init)
        let context = CoreAIRenderSteps.context(for: source)
        XCTAssertEqual(context.count, 3 * 128)
        for frame in 0..<3 {
            XCTAssertEqual(Array(context[(frame * 128)..<(frame * 128 + 64)]), Array(source[(frame * 64)..<(frame * 64 + 64)]))
            XCTAssertEqual(Array(context[(frame * 128 + 64)..<(frame * 128 + 128)]), [Float](repeating: 1, count: 64))
        }
        #else
        throw XCTSkip("Core AI is unavailable.")
        #endif
    }
}

/// Cutting the kept part of a recording, leaving the recording itself alone.
final class ClipTrimTests: XCTestCase {
    private var folder: URL!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appending(path: "ClipTrimTests-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: folder)
    }

    /// A stereo 16-bit WAV whose left channel counts frames, so a cut can be checked sample by sample.
    private func ramp(seconds: Double, rate: Double = 48_000) throws -> URL {
        let frames = AVAudioFrameCount(seconds * rate)
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 2))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames))
        buffer.frameLength = frames
        for frame in 0..<Int(frames) {
            buffer.floatChannelData![0][frame] = Float(frame % 30_000) / 32_768
            buffer.floatChannelData![1][frame] = -0.25
        }
        let url = folder.appending(path: "Kitchen hum.wav")
        let file = try AVAudioFile(forWriting: url, settings: ClipRecorder.fileSettings(sampleRate: rate, channels: 2),
                                   commonFormat: .pcmFormatFloat32, interleaved: false)
        try file.write(from: buffer)
        file.close()
        return url
    }

    func testWholeRangeReturnsTheRecordingItself() throws {
        let url = try ramp(seconds: 1)
        XCTAssertEqual(try ClipTrim.keep(url, from: 0, to: 1, in: folder), url)
        XCTAssertEqual(try ClipTrim.keep(url, from: -1, to: 5, in: folder), url)
        XCTAssertTrue(TemporaryWork.leftovers(in: folder, includingOwn: true).isEmpty, "Nothing is written for the whole file.")
    }

    func testPartIsCutSampleForSampleIntoTemporaryWork() throws {
        let url = try ramp(seconds: 2)
        let before = try Data(contentsOf: url)
        let part = try ClipTrim.keep(url, from: 0.5, to: 1.25, in: folder)
        XCTAssertNotEqual(part, url)
        XCTAssertEqual(part.lastPathComponent, "Kitchen hum.caf")
        XCTAssertEqual(TemporaryWork.leftovers(in: folder, includingOwn: true).map(\.lastPathComponent),
                       [part.deletingLastPathComponent().lastPathComponent])
        XCTAssertEqual(try Data(contentsOf: url), before, "The recording is untouched.")

        let cut = try AVAudioFile(forReading: part)
        XCTAssertEqual(cut.length, 36_000)
        XCTAssertEqual(cut.fileFormat.sampleRate, 48_000)
        XCTAssertEqual(cut.fileFormat.channelCount, 2)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: cut.processingFormat, frameCapacity: 36_000))
        try cut.read(into: buffer)
        let original = try AVAudioFile(forReading: url)
        let reference = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: original.processingFormat, frameCapacity: 96_000))
        try original.read(into: reference)
        for frame in stride(from: 0, to: 36_000, by: 997) {
            XCTAssertEqual(buffer.floatChannelData![0][frame], reference.floatChannelData![0][24_000 + frame])
            XCTAssertEqual(buffer.floatChannelData![1][frame], reference.floatChannelData![1][24_000 + frame])
        }
    }

    func testEmptyOrInvertedRangeIsRefused() throws {
        let url = try ramp(seconds: 1)
        XCTAssertThrowsError(try ClipTrim.keep(url, from: 0.6, to: 0.4, in: folder)) {
            XCTAssertEqual($0 as? ClipTrim.TrimError, .invalidRange)
        }
        XCTAssertThrowsError(try ClipTrim.keep(url, from: 3, to: 4, in: folder))
        XCTAssertThrowsError(try ClipTrim.keep(url, from: .nan, to: 1, in: folder))
        XCTAssertNil(ClipTrim.frames(from: 0.5, to: 0.5, sampleRate: 48_000, length: 48_000))
        XCTAssertEqual(ClipTrim.frames(from: 0.25, to: 2, sampleRate: 48_000, length: 48_000), 12_000..<48_000)
    }
}

/// The microphone recorder's parts that don't need a microphone: the tap's file and levels, and its rules.
final class ClipRecorderTests: XCTestCase {
    private var folder: URL!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appending(path: "ClipRecorderTests-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: folder)
    }

    private func buffer(_ format: AVAudioFormat, frames: Int, value: (Int, Int) -> Float) throws -> AVAudioPCMBuffer {
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames)))
        buffer.frameLength = AVAudioFrameCount(frames)
        for channel in 0..<Int(format.channelCount) {
            for frame in 0..<frames { buffer.floatChannelData![channel][frame] = value(channel, frame) }
        }
        return buffer
    }

    private func drain(_ stream: AsyncStream<ClipRecorderTap.Event>) async -> [ClipRecorderTap.Event] {
        var events: [ClipRecorderTap.Event] = []
        for await event in stream { events.append(event) }
        return events
    }

    func testTapWritesTheFirstTwoChannelsUpToTheLimit() async throws {
        let rate = 48_000.0
        // A four-input interface, as the Mac's engine reports one.
        let layout = AVAudioChannelLayout(layoutTag: kAudioChannelLayoutTag_DiscreteInOrder | 4)
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: rate, interleaved: false,
                                   channelLayout: try XCTUnwrap(layout))
        let (stream, continuation) = AsyncStream.makeStream(of: ClipRecorderTap.Event.self)
        let tap = ClipRecorderTap(format: format, levelsPerSecond: ClipRecorder.levelsPerSecond, events: continuation)
        XCTAssertEqual(tap.fileChannels, 2)
        let url = folder.appending(path: "idea.wav")
        let file = try AVAudioFile(forWriting: url, settings: ClipRecorder.fileSettings(sampleRate: rate, channels: tap.fileChannels),
                                   commonFormat: .pcmFormatFloat32, interleaved: false)
        // Metering only: nothing is written before `begin`.
        tap.receive(try buffer(format, frames: 4_800) { _, _ in 0.5 })
        tap.begin(file, limit: 12_000, recording: 7)
        for _ in 0..<4 {
            tap.receive(try buffer(format, frames: 4_800) { channel, frame in channel == 3 ? 0.9 : Float(channel + 1) / 8 * (frame.isMultiple(of: 2) ? 1 : -1) })
        }
        XCTAssertEqual(tap.end(), 12_000)
        tap.close()
        let events = await drain(stream)

        var recordedLevels = 0, meteredLevels = 0, limits = 0
        for event in events {
            switch event {
            case .levels(let levels, let recording, _):
                if let recording {
                    XCTAssertEqual(recording, 7, "Levels in the file carry their recording's number")
                    recordedLevels += levels.count
                } else {
                    meteredLevels += levels.count
                }
                XCTAssertTrue(levels.allSatisfy { (0...1).contains($0) })
            case .reachedLimit(let recording):
                XCTAssertEqual(recording, 7, "A late limit can't finish a later recording")
                limits += 1
            case .failed(let message, _): XCTFail(message)
            }
        }
        XCTAssertEqual(limits, 1)
        XCTAssertEqual(meteredLevels, 2 + 1 + 2, "The first buffer, then whatever came after the limit")
        XCTAssertEqual(recordedLevels, 5, "12 000 frames at 20 levels a second")

        let written = try AVAudioFile(forReading: url)
        XCTAssertEqual(written.length, 12_000)
        XCTAssertEqual(written.fileFormat.channelCount, 2)
        let description = written.fileFormat.streamDescription.pointee
        XCTAssertEqual(description.mBitsPerChannel, 24)
        XCTAssertEqual(description.mFormatFlags & kAudioFormatFlagIsFloat, 0)
        let read = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: written.processingFormat, frameCapacity: 12_000))
        try written.read(into: read)
        XCTAssertEqual(read.floatChannelData![0][0], 0.125, accuracy: 1e-6)
        XCTAssertEqual(read.floatChannelData![1][1], -0.25, accuracy: 1e-6)
    }

    func testRecordingIsKeptAsAppleLosslessByTheLibrary() throws {
        let rate = 44_100.0
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1))
        let (_, continuation) = AsyncStream.makeStream(of: ClipRecorderTap.Event.self)
        let tap = ClipRecorderTap(format: format, levelsPerSecond: 20, events: continuation)
        XCTAssertEqual(tap.fileChannels, 1)
        let url = folder.appending(path: ClipRecorder.filename("Kitchen hum"))
        let file = try AVAudioFile(forWriting: url, settings: ClipRecorder.fileSettings(sampleRate: rate, channels: 1),
                                   commonFormat: .pcmFormatFloat32, interleaved: false)
        tap.begin(file, limit: 1_000_000)
        tap.receive(try buffer(format, frames: 44_100) { _, frame in Float(sin(Double(frame) / 20)) * 0.4 })
        XCTAssertEqual(tap.end(), 44_100)
        tap.close()

        let stored = try RecordingStorage.store(url, policy: .storeLossless)
        XCTAssertEqual(stored.pathExtension, "m4a", "A recording is plain integer PCM the store converts exactly.")
        XCTAssertFalse(FileManager.default.fileExists(atPath: url.path))
        XCTAssertEqual(try AVAudioFile(forReading: stored).length, 44_100)
    }

    func testLevelsRunFromTheFloorToFullScale() {
        XCTAssertEqual(ClipRecorder.level(meanSquare: 0), 0)
        XCTAssertEqual(ClipRecorder.level(meanSquare: 1), 1)
        XCTAssertEqual(ClipRecorder.level(meanSquare: 4), 1)
        XCTAssertEqual(ClipRecorder.level(meanSquare: 1e-6), 0, accuracy: 1e-6, "-60 dBFS is the floor")
        XCTAssertEqual(ClipRecorder.level(meanSquare: 1e-3), 0.5, accuracy: 1e-5, "-30 dBFS is halfway")
        XCTAssertEqual(ClipRecorder.level(meanSquare: .nan), 0)
    }

    func testEnvelopeKeepsEachBinsPeak() {
        XCTAssertEqual(ClipRecorder.envelope([0.1, 0.9, 0.2, 0.3, 0.8, 0.1], bins: 3), [0.9, 0.3, 0.8])
        XCTAssertEqual(ClipRecorder.envelope([0.5, 0.2], bins: 4), [0.5, 0.5, 0.2, 0.2])
        XCTAssertEqual(ClipRecorder.envelope([], bins: 4), [])
        XCTAssertEqual(ClipRecorder.envelope([0.4], bins: 0), [])
    }

    func testMinimumAndLimitRules() {
        XCTAssertFalse(ClipRecorder.keeps(duration: 4.9, minimum: 5, reachedLimit: false))
        XCTAssertTrue(ClipRecorder.keeps(duration: 5, minimum: 5, reachedLimit: false))
        XCTAssertTrue(ClipRecorder.keeps(duration: 3, minimum: 5, reachedLimit: true))
        XCTAssertEqual(ClipRecorder.shortMessage(minimum: 5), "Record at least 5 seconds.")
    }

    func testAFailedInputNeverTouchesAFinishedTake() {
        let take = ClipRecorder.Take(url: URL(filePath: "/tmp/idea.wav"), duration: 12)
        let kept = ClipRecorder.afterFailure(.finished(take), recording: false, message: "No microphone")
        XCTAssertEqual(kept.phase, .finished(take), "Changing or losing a microphone while a take is kept leaves it")
        XCTAssertFalse(kept.removesScratch)
        let lost = ClipRecorder.afterFailure(.recording, recording: true, message: "No microphone")
        XCTAssertEqual(lost.phase, .failed("No microphone"))
        XCTAssertTrue(lost.removesScratch)
        let idle = ClipRecorder.afterFailure(.ready, recording: false, message: "No microphone")
        XCTAssertEqual(idle.phase, .failed("No microphone"))
        XCTAssertFalse(idle.removesScratch)
    }

    @MainActor
    func testMonitoringStoppedWhileAskingForTheMicrophoneStaysOff() async {
        let recorder = ClipRecorder(limit: 30, scratch: folder, permission: .undetermined)
        recorder.askPermission = {
            try? await Task.sleep(for: .milliseconds(150))
            return true
        }
        let start = Task { await recorder.startMonitoring() }
        await Task.yield()
        // The page goes away while the system asks.
        recorder.stopMonitoring()
        await start.value
        XCTAssertFalse(recorder.isMonitoring, "The input stays closed with no page to show it")
        XCTAssertEqual(recorder.permission, .granted)
    }

    func testFilenamesAreSafeForTheLibrary() {
        XCTAssertEqual(ClipRecorder.filename("Kitchen hum"), "Kitchen hum.wav")
        XCTAssertEqual(ClipRecorder.filename("  a/b:c "), "a.b.c.wav")
        XCTAssertEqual(ClipRecorder.filename("..."), "Recording.wav")
        let dated = ClipRecorder.filename(nil)
        XCTAssertTrue(dated.hasPrefix("Recording "))
        XCTAssertFalse(dated.dropLast(4).contains(":") || dated.contains("/"))
    }

    @MainActor
    func testRecorderStartsReadyWithItsLimits() {
        let recorder = ClipRecorder(limit: 30, scratch: folder)
        XCTAssertEqual(recorder.limit, 30)
        XCTAssertEqual(recorder.minimum, 5)
        XCTAssertEqual(ClipRecorder(limit: 3, scratch: folder).minimum, 3, "The minimum never exceeds the limit.")
        XCTAssertFalse(recorder.isMonitoring)
        XCTAssertTrue(recorder.levels.isEmpty)
        switch recorder.phase {
        case .ready: XCTAssertNotEqual(recorder.permission, .denied)
        case .denied(let message): XCTAssertEqual(message, ClipRecorder.deniedMessage)
        default: XCTFail("A new recorder is ready or denied, not \(recorder.phase)")
        }
        XCTAssertFalse(recorder.selectInput(named: "No such microphone \(UUID())"))
    }
}

/// A take remembers the recording it came from.
final class TakeRecordingLinkTests: XCTestCase {
    @MainActor
    func testTakesAreFoundByTheirRecording() throws {
        let container = try ModelContainer(for: GeneratedTrack.self, configurations: ModelConfiguration(isStoredInMemoryOnly: true))
        let history = HistoryService(context: container.mainContext)
        let hum = UUID(), riff = UUID()
        func take(_ title: String, from recording: UUID?, at offset: TimeInterval) -> GeneratedTrack {
            let track = GeneratedTrack(title: title, prompt: title, lyrics: "", tags: [], duration: 21, variance: 0.5, seed: 1,
                                       generationID: UUID().uuidString, createdAt: Date(timeIntervalSince1970: offset))
            track.sourceRecordingID = recording
            return track
        }
        try history.insert(take("first", from: hum, at: 1))
        try history.insert(take("second", from: hum, at: 2))
        try history.insert(take("riff", from: riff, at: 3))
        try history.insert(take("words", from: nil, at: 4))

        XCTAssertEqual(try history.takes(fromRecording: hum).map(\.title), ["second", "first"])
        XCTAssertEqual(try history.takes(fromRecording: UUID()).count, 0)
        XCTAssertEqual(try history.takeCounts(), [hum: 2, riff: 1])
    }

    @MainActor
    func testComposeRemembersTheRecordingUntilTheClipChanges() {
        let compose = GenerationViewModel(engine: NativeInferenceEngine())
        let recording = UUID()
        let part = URL(fileURLWithPath: "/tmp/Cantis-Work-part/Kitchen hum.caf")
        compose.useRecording(recording, clip: part)
        XCTAssertEqual(compose.sourceAudioURL, part)
        XCTAssertEqual(compose.sourceRecordingID, recording)
        compose.sourceAudioURL = part
        XCTAssertEqual(compose.sourceRecordingID, recording, "Setting the same clip keeps the link.")
        compose.sourceAudioURL = URL(fileURLWithPath: "/tmp/other.wav")
        XCTAssertNil(compose.sourceRecordingID)
        XCTAssertEqual(compose.coverFollow, .closely)
    }
}
