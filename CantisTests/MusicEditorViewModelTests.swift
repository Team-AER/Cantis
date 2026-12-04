import AVFAudio
import XCTest
@testable import Cantis

@MainActor
final class MusicEditorViewModelTests: XCTestCase {
    func testMixFixPreviewIsTemporaryAndApplyIsUndoable() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let source = try AudioFixtures.sineWave(duration: 2)
        defer {
            for url in [root, source] { try? FileManager.default.removeItem(at: url) }
        }
        let editor = MusicEditorViewModel(store: MixSessionStore(root: root))
        editor.importFiles([source, source])
        try await settle(editor)
        let snapshot = editor.session
        let track = try XCTUnwrap(snapshot.tracks.first)
        let fix = MixCheck.Fix.lowerTrack(track.id, by: 3)
        editor.selectedID = snapshot.tracks.last?.id
        XCTAssertTrue(editor.jumpToMixFinding(at: 1, trackID: track.id, in: snapshot))
        XCTAssertEqual(editor.playback.position, 1)
        XCTAssertEqual(editor.selectedID, track.id)

        XCTAssertTrue(editor.auditionMix(at: 1, in: snapshot))
        XCTAssertTrue(editor.playback.isAuditioning)
        let start = editor.playback.position
        XCTAssertTrue(editor.auditionMix(at: 1, in: snapshot, fix: fix))
        XCTAssertEqual(editor.playback.position, start)
        XCTAssertEqual(editor.session, snapshot)
        XCTAssertEqual(try editor.store.load(), snapshot)
        XCTAssertTrue(editor.jumpToMixFinding(at: 1.25, trackID: track.id, in: snapshot))
        XCTAssertFalse(editor.playback.isAuditioning)
        XCTAssertEqual(editor.playback.position, 1.25)

        XCTAssertTrue(editor.auditionMix(at: 1, in: snapshot, fix: fix))
        XCTAssertTrue(editor.applyMixFix(fix, to: snapshot))
        XCTAssertFalse(editor.playback.isAuditioning)
        let edited = editor.session
        XCTAssertEqual(edited.tracks.first?.gainDB, track.gainDB - 3)
        XCTAssertEqual(try editor.store.load(), edited)
        XCTAssertFalse(editor.applyMixFix(fix, to: snapshot))
        XCTAssertFalse(editor.auditionMix(at: 1, in: snapshot, fix: fix))
        editor.undo()
        XCTAssertEqual(editor.session, snapshot)
        editor.redo()
        XCTAssertEqual(editor.session, edited)
    }

    func testRedrawAddsAnIndependentTrackBesideTheSourceAndCanBeUndone() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let recording = try AudioFixtures.sineWave(frequency: 440, duration: 1)
        let redraw = try AudioFixtures.sineWave(frequency: 110, duration: 0.6)
        defer {
            for url in [root, recording, redraw] { try? FileManager.default.removeItem(at: url) }
        }
        let editor = MusicEditorViewModel(store: MixSessionStore(root: root))
        editor.addAudio(recording, name: "Piano", offset: 2)
        try await settle(editor)
        let imported = try XCTUnwrap(editor.selectedTrack)
        XCTAssertTrue(editor.setTiming(imported.id, start: 0.2, end: 0.8, offset: 2))
        let original = try XCTUnwrap(editor.selectedTrack)
        editor.addRedraw(redraw, sourceID: original.id, in: editor.session.id, instrument: .bass)
        try await settle(editor)

        XCTAssertNil(editor.errorMessage)
        let layer = try XCTUnwrap(editor.selectedTrack)
        XCTAssertEqual(editor.session.tracks, [original, layer])
        XCTAssertNotEqual(original.assetID, layer.assetID)
        XCTAssertEqual(layer.name, "Bass")
        XCTAssertEqual(layer.offset, original.offset)
        XCTAssertEqual(layer.trimStart, 0)
        XCTAssertEqual(layer.duration, original.duration, accuracy: 1.0 / 48_000)
        XCTAssertEqual(layer.gainDB, -8, accuracy: 0.2)
        XCTAssertEqual(try editor.store.load()?.tracks, [original, layer])
        editor.undo()
        XCTAssertEqual(editor.session.tracks, [original])
        editor.redo()
        XCTAssertEqual(editor.session.tracks, [original, layer])
    }

    func testImportedAndGeneratedLayersRestoreWithClipEditsAndOneUndoPerGesture() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let source = try AudioFixtures.sineWave(duration: 0.6)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: source)
        }
        let store = MixSessionStore(root: root)
        let editor = MusicEditorViewModel(store: store)
        editor.importFiles([source])
        editor.addAudio(source, name: "New take", offset: 2)
        try await settle(editor)
        XCTAssertNil(editor.errorMessage)
        XCTAssertEqual(editor.session.tracks.count, 2)
        let generated = try XCTUnwrap(editor.selectedTrack)
        XCTAssertEqual(generated.name, "New take")
        XCTAssertEqual(generated.offset, 2)
        editor.rename(generated.id, title: "Vocals")
        XCTAssertTrue(editor.setTiming(generated.id, start: 0.1, end: 0.5, offset: 1))
        editor.adjusting(true)
        editor.update(generated.id) { $0.gainDB = -4 }
        editor.update(generated.id) { $0.gainDB = -8 }
        editor.adjusting(false)
        editor.undo()
        XCTAssertEqual(editor.selectedTrack?.gainDB, 0)
        XCTAssertEqual(editor.selectedTrack?.name, "Vocals")
        editor.redo()
        let snapshot = editor.session
        let reopened = MusicEditorViewModel(store: store)
        XCTAssertEqual(reopened.session, snapshot)
        reopened.seek(1.2)
        reopened.cut(try XCTUnwrap(reopened.session.tracks.last))
        XCTAssertEqual(reopened.session.tracks.count, 3)
        let left = reopened.session.tracks[1], right = reopened.session.tracks[2]
        XCTAssertEqual(left.assetID, right.assetID)
        XCTAssertEqual(left.trimEnd, right.trimStart)
        XCTAssertEqual(left.offset + left.duration, right.offset, accuracy: 1 / 48_000)
        XCTAssertEqual(right.gainDB, -8)
        reopened.undo()
        XCTAssertEqual(reopened.session, snapshot)
        reopened.createMix()
        XCTAssertTrue(reopened.session.tracks.isEmpty)
        reopened.open(snapshot)
        XCTAssertEqual(reopened.session, snapshot)
    }

    func testPartialImportAndRemovingLastTrackStayRecoverable() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let source = try AudioFixtures.sineWave()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: source)
        }
        let editor = MusicEditorViewModel(store: MixSessionStore(root: root))
        editor.importFiles([root.appending(path: "missing.wav"), source])
        try await settle(editor)
        XCTAssertTrue(editor.errorMessage?.contains("missing.wav") == true)
        let track = try XCTUnwrap(editor.selectedTrack)
        XCTAssertEqual(editor.session.tracks.count, 1)
        editor.remove(track)
        XCTAssertTrue(editor.session.tracks.isEmpty)
        XCTAssertTrue(editor.canUndo)
        editor.undo()
        XCTAssertEqual(editor.selectedTrack, track)
        XCTAssertEqual(try editor.store.load()?.tracks, [track])
    }

    func testPendingPlaybackCanPauseAtZeroAndSurviveAnExport() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let source = try AudioFixtures.sineWave()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: source)
        }
        let editor = MusicEditorViewModel(store: MixSessionStore(root: root))
        editor.importFiles([source])
        try await settle(editor)

        var requests = 0
        editor.willPlay = { requests += 1 }
        editor.togglePlayback()
        XCTAssertTrue(editor.hasPlaybackSession)
        XCTAssertTrue(editor.isPlaybackRequested)
        let exported = root.appending(path: "Mix.wav")
        editor.export(to: exported)
        XCTAssertTrue(editor.busy)
        XCTAssertTrue(editor.isPlaybackRequested)

        // A second click can arrive before an audio graph has even been prepared.
        editor.togglePlayback()
        XCTAssertFalse(editor.isPlaybackRequested)
        XCTAssertTrue(editor.hasPlaybackSession)
        XCTAssertEqual(editor.playback.position, 0)
        await Task.yield()
        XCTAssertFalse(editor.playback.isPlaying)
        XCTAssertEqual(requests, 1)

        editor.seek(0.2)
        editor.togglePlayback()
        editor.yieldPlayback()
        XCTAssertFalse(editor.hasPlaybackSession)
        XCTAssertEqual(editor.playback.position, 0.2, accuracy: 0.001)
        XCTAssertEqual(requests, 2)
        try await settle(editor)
        XCTAssertEqual(editor.lastExport, exported)
        XCTAssertTrue(FileManager.default.fileExists(atPath: exported.path))
        editor.stopPlayback()
        XCTAssertEqual(editor.playback.position, 0)
    }

    func testBundledSonataExportsThePhraseHeardOnTheTour() async throws {
        let source = try XCTUnwrap(OnboardingPiano.sampleURL)
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = MixSessionStore(root: root)
        let editor = MusicEditorViewModel(store: store)
        try await editor.openOnboardingPiano(at: source, selection: 18...22)
        let track = try XCTUnwrap(editor.selectedTrack)
        XCTAssertEqual(track.sourceDuration, 120, accuracy: 0.05)
        XCTAssertEqual(track.channelCount, 2)
        XCTAssertEqual(track.trimStart, 18)
        XCTAssertEqual(track.trimEnd, 22)

        let destination = root.appending(path: "Piano phrase.wav")
        let result = try store.render(editor.session, to: destination)
        let output = try AVAudioFile(forReading: destination)
        XCTAssertEqual(output.processingFormat.channelCount, 2)
        XCTAssertEqual(output.length, 4 * 48_000)

        let original = try AVAudioFile(forReading: store.sourceURL(for: track, in: editor.session.id))
        original.framePosition = 18 * 48_000
        let count: AVAudioFrameCount = 4096
        let reference = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: original.processingFormat, frameCapacity: count))
        let rendered = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: output.processingFormat, frameCapacity: count))
        try original.read(into: reference, frameCount: count)
        try output.read(into: rendered, frameCount: count)
        let expected = try XCTUnwrap(reference.floatChannelData)
        let actual = try XCTUnwrap(rendered.floatChannelData)
        let gain = Float(pow(10, -result.attenuationDB / 20))
        for channel in 0..<2 {
            var peak: Float = 0
            var largestError: Float = 0
            for frame in 0..<Int(count) {
                peak = max(peak, abs(actual[channel][frame]))
                largestError = max(largestError, abs(expected[channel][frame] * gain - actual[channel][frame]))
            }
            XCTAssertGreaterThan(peak, 0.001)
            XCTAssertLessThan(largestError, 0.00001)
        }
    }

    func testPianoHandoffKeepsTheSourceAndReopensTheEditedMix() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let source = try AudioFixtures.sineWave(duration: 1)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: source)
        }
        let store = MixSessionStore(root: root)
        let editor = MusicEditorViewModel(store: store)
        editor.importFiles([source])
        try await settle(editor)
        editor.rename("My earlier mix")
        let earlier = editor.session
        XCTAssertFalse(editor.hasOnboardingPianoMix)

        try await editor.openOnboardingPiano(at: source, selection: 0.1...0.45)
        let sample = try XCTUnwrap(editor.selectedTrack)
        XCTAssertEqual(editor.session.tracks.count, 1)
        XCTAssertEqual(sample.trimStart, 0.1)
        XCTAssertEqual(sample.trimEnd, 0.45)
        XCTAssertEqual(sample.sourceDuration, 1, accuracy: 0.001)
        XCTAssertEqual(editor.session.duration, 0.35, accuracy: 0.001)
        XCTAssertEqual(try store.load(earlier.id), earlier)

        let demoID = editor.session.id
        editor.rename("My variation")
        XCTAssertTrue(editor.setTiming(sample.id, start: 0.3, end: 0.8, offset: 1))
        let variation = editor.session
        try await editor.openOnboardingPiano(at: source, selection: nil)
        XCTAssertTrue(editor.canUndo)
        XCTAssertEqual(editor.session, variation)
        editor.open(earlier)

        let reopened = MusicEditorViewModel(store: store)
        XCTAssertTrue(reopened.hasOnboardingPianoMix)
        try await reopened.openOnboardingPiano(at: source, selection: 0...0.2)
        XCTAssertEqual(reopened.session.id, demoID)
        XCTAssertEqual(reopened.session, variation)
        XCTAssertEqual(try store.sessions().count, 2)
    }

    func testInvalidPianoPhraseLeavesCurrentMixAndImportedAssetsIntact() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let source = try AudioFixtures.sineWave()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: source)
        }
        let store = MixSessionStore(root: root)
        let editor = MusicEditorViewModel(store: store)
        editor.importFiles([source])
        try await settle(editor)
        let previous = editor.session
        do {
            try await editor.openOnboardingPiano(at: source, selection: 1...2)
            XCTFail("An out-of-bounds phrase was accepted")
        } catch MixAudioError.invalidTrack { }
        XCTAssertEqual(try store.load(), previous)
        XCTAssertEqual(editor.session, previous)
        XCTAssertFalse(editor.hasOnboardingPianoMix)
        XCTAssertFalse(editor.busy)
        let files = try XCTUnwrap(FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil))
        XCTAssertEqual(files.compactMap { $0 as? URL }.filter { $0.pathExtension == "caf" }.count, 1)

        try await editor.openOnboardingPiano(at: source, selection: nil)
        let track = try XCTUnwrap(editor.selectedTrack)
        XCTAssertEqual(track.trimStart, 0)
        XCTAssertEqual(track.trimEnd, track.sourceDuration)
    }

    func testMatchBPMRendersTheTrimAtTheNewTempoAndCanBeUndone() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let source = try AudioFixtures.sineWave(duration: 1.4, sampleRate: 48_000)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: source)
        }
        let store = MixSessionStore(root: root)
        let editor = MusicEditorViewModel(store: store)
        editor.importFiles([source])
        try await settle(editor)
        let original = try XCTUnwrap(editor.selectedTrack)
        editor.update(original.id) { $0.gainDB = -6 }
        let before = editor.session
        let hint = RhythmAlignment.Hint(position: nil, clipBPM: 120, referenceBPM: 90,
                                        anchors: [.init(source: 0.25, target: 0.4)])
        XCTAssertTrue(editor.matchBPM(original.id, start: 0.2, end: 1.1, hint: hint))
        try await settle(editor)
        XCTAssertNil(editor.errorMessage)
        let matched = try XCTUnwrap(editor.selectedTrack)
        XCTAssertEqual(matched.id, original.id)
        XCTAssertNotEqual(matched.assetID, original.assetID)
        XCTAssertEqual(matched.duration, 1.2, accuracy: 0.001)
        XCTAssertEqual(matched.offset, 0.4 - 0.05 / 0.75, accuracy: 0.001)
        XCTAssertEqual(matched.gainDB, -6)

        let file = try AVAudioFile(forReading: store.sourceURL(for: matched, in: editor.session.id))
        let frames: AVAudioFrameCount = 24_000
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: frames))
        file.framePosition = 12_000
        try file.read(into: buffer, frameCount: frames)
        let samples = try XCTUnwrap(buffer.floatChannelData)[0]
        let fftSize = 16_384
        let window = Array(UnsafeBufferPointer(start: samples, count: Int(buffer.frameLength)))
        let spectrum = AudioFFT.magnitudes(samples: window, fftSize: fftSize)
        let bin = try XCTUnwrap(spectrum.indices.max { spectrum[$0] < spectrum[$1] })
        XCTAssertEqual(Double(bin) * file.processingFormat.sampleRate / Double(fftSize), 440, accuracy: 3)

        editor.undo()
        XCTAssertEqual(editor.session, before)
        XCTAssertEqual(try store.load(), before)
        editor.redo()
        XCTAssertEqual(editor.selectedTrack, matched)
    }

    func testDroppedAudioJoinsAtTheInsertionPointNamedAfterItsTake() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let first = try AudioFixtures.sineWave(frequency: 220, duration: 0.4)
        let last = try AudioFixtures.sineWave(frequency: 330, duration: 0.4)
        let take = try AudioFixtures.sineWave(frequency: 440, duration: 0.4)
        let queued = try AudioFixtures.sineWave(frequency: 550, duration: 0.4)
        defer {
            for url in [root, first, last, take, queued] { try? FileManager.default.removeItem(at: url) }
        }
        let editor = MusicEditorViewModel(store: MixSessionStore(root: root))
        editor.trackTitle = { $0 == take ? "Evening take" : nil }
        editor.importFiles([first, last])
        try await settle(editor)
        let before = editor.session.tracks

        editor.importFiles([take], at: 1)
        // A drop while the editor is busy waits, then joins the end of the mix.
        editor.importFiles([queued], at: 0)
        try await settle(editor)

        XCTAssertNil(editor.errorMessage)
        let names = editor.session.tracks.map(\.name)
        XCTAssertEqual(names, [before[0].name, "Evening take", before[1].name, queued.deletingPathExtension().lastPathComponent])
        editor.undo()
        editor.undo()
        XCTAssertEqual(editor.session.tracks, before)
    }

    func testFilesBeingAddedAreReportedUntilTheyLand() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        let first = try AudioFixtures.sineWave(frequency: 220, duration: 0.4)
        let queued = try AudioFixtures.sineWave(frequency: 330, duration: 0.4)
        defer {
            for url in [root, first, queued] { try? FileManager.default.removeItem(at: url) }
        }
        let editor = MusicEditorViewModel(store: MixSessionStore(root: root))
        XCTAssertFalse(editor.importFiles([]))

        XCTAssertTrue(editor.importFiles([first]))
        XCTAssertTrue(editor.importFiles([queued]))
        XCTAssertTrue(editor.isAdding(first))
        XCTAssertTrue(editor.isAdding(queued))
        try await settle(editor)

        XCTAssertFalse(editor.isAdding(first))
        XCTAssertFalse(editor.isAdding(queued))
        XCTAssertEqual(editor.session.tracks.count, 2)
    }

    private func settle(_ editor: MusicEditorViewModel) async throws {
        let deadline = ContinuousClock.now + .seconds(12)
        while editor.busy, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertFalse(editor.busy)
    }
}
