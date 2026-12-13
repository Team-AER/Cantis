import AVFAudio
import XCTest
@testable import CantisMobile

@MainActor
final class MobileStudioTests: XCTestCase {
    func testModelDefaultsAndClipGeometry() throws {
        var draft = MobileComposition()
        draft.prompt = "Soft piano"
        XCTAssertEqual(draft.profile, MobileRenderProfile.supportsFlash ? .flash : .sft)
        draft.profile = .sft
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

    func testFlashEligibilityAndClipRouting() throws {
        XCTAssertFalse(MobileRenderProfile.supportsFlash(memory: 6_000_000_000, apple7: true))
        XCTAssertFalse(MobileRenderProfile.supportsFlash(memory: 8_000_000_000, apple7: false))
        XCTAssertTrue(MobileRenderProfile.supportsFlash(memory: 7_500_000_000, apple7: true))
        var draft = MobileComposition()
        draft.profile = .flash
        draft.prompt = "Warm piano"
        XCTAssertEqual(draft.request(seed: 44).numSteps, 15)
        XCTAssertFalse(draft.profile.variant.respectsCFG)
        XCTAssertEqual(draft.profile.clipProfile, .sft)
        draft.mode = .cover
        XCTAssertEqual(draft.profile, .sft)
        var restored = try JSONDecoder().decode(MobileComposition.self, from: JSONEncoder().encode(draft))
        restored.mode = .text2music
        XCTAssertEqual(restored.profile, .preferred)
        XCTAssertEqual(restored.prompt, "Warm piano")
        restored.profile = .turbo
        restored.mode = .extract
        XCTAssertEqual(restored.profile, .turbo)
        restored.mode = .text2music
        XCTAssertEqual(restored.profile, .turbo)
    }

    func testClipLatentsFillTheSlotWithSilence() throws {
        let clip = [Float](repeating: 2, count: 3 * 64)
        let silence = (0..<(2 * 64)).map(Float.init)
        let filled = try MobileAudioGeometry.filled(clip, with: silence, frames: 6)
        XCTAssertEqual(filled.count, 6 * 64)
        XCTAssertEqual(Array(filled.prefix(3 * 64)), clip)
        // The silence latent repeats from its start, as upstream tiles it.
        XCTAssertEqual(Array(filled[(3 * 64)..<(5 * 64)]), silence)
        XCTAssertEqual(Array(filled.suffix(64)), Array(silence.prefix(64)))
        XCTAssertThrowsError(try MobileAudioGeometry.filled(clip, with: silence, frames: 2))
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
        // A take from a clip uses the smallest slot that holds it and is as long as the clip.
        XCTAssertEqual(studio.draft.renderPreset, .short)
        XCTAssertEqual(studio.draft.takeSeconds, 0.25, accuracy: 0.002)
        XCTAssertEqual(studio.draft.request(seed: 1).duration, 0.25, accuracy: 0.002)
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

    func testEarlierDraftsDecodeAndEachModeFamilyKeepsItsBrief() throws {
        // A draft saved before the audio brief and default-decoding were added.
        let legacy = Data("""
        {"prompt":"Felt piano","tagsText":"lofi, jazz","lyrics":"","duration":30,"mode":"text2music",
         "repaintStart":"0","repaintEnd":"5","seedText":"","profile":"sft","compute":"gpu",
         "scheduleShift":1,"guidance":15,"repaintFadeFrames":10,"repaintInjectionRatio":0.5}
        """.utf8)
        var draft = try JSONDecoder().decode(MobileComposition.self, from: legacy)
        XCTAssertEqual(draft.prompt, "Felt piano")
        XCTAssertEqual(draft.inactiveBrief, "")
        XCTAssertEqual(draft.tags, ["lofi", "jazz"])

        let sparse = try JSONDecoder().decode(MobileComposition.self, from: Data(#"{"prompt":"Pads"}"#.utf8))
        XCTAssertEqual(sparse.prompt, "Pads")
        XCTAssertEqual(sparse.duration, .short)
        XCTAssertEqual(sparse.profile, .sft)

        draft.mode = .repaint
        XCTAssertEqual(draft.prompt, "")
        XCTAssertEqual(draft.wordsBrief, "Felt piano")
        draft.prompt = "Bring the drums forward"
        draft.mode = .cover
        XCTAssertEqual(draft.prompt, "Bring the drums forward")
        draft.mode = .text2music
        XCTAssertEqual(draft.prompt, "Felt piano")
        XCTAssertEqual(draft.audioBrief, "Bring the drums forward")

        let reopened = try JSONDecoder().decode(MobileComposition.self, from: JSONEncoder().encode(draft))
        XCTAssertEqual(reopened.mode, .text2music)
        XCTAssertEqual(reopened.prompt, "Felt piano")
        XCTAssertEqual(reopened.audioBrief, "Bring the drums forward")

        draft.tags = ["electronic", "synth"]
        XCTAssertEqual(draft.tagsText, "electronic, synth")
    }

    func testPresetsAndReuseKeepTheOtherFamilysBrief() throws {
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = MobileStudio(defaults: defaults)
        studio.draft.prompt = "Felt piano"
        studio.draft.mode = .repaint
        studio.draft.prompt = "Bring the drums forward"

        var stale = MobileComposition()
        stale.prompt = "Neon synthwave"
        stale.inactiveBrief = "An old edit"
        studio.loadPreset(MobileNamedPreset(name: "Neon", composition: stale))
        XCTAssertEqual(studio.draft.mode, .text2music)
        XCTAssertEqual(studio.draft.prompt, "Neon synthwave")
        XCTAssertEqual(studio.draft.audioBrief, "Bring the drums forward")

        var cover = MobileComposition()
        cover.mode = .cover
        cover.prompt = "Make it a waltz"
        cover.inactiveBrief = "Old words"
        let run = RenderMeasurement(id: UUID(), started: .now, preset: .short, prompt: "Make it a waltz", lyrics: "",
                                    seed: 7, profile: .sft, steps: 60, guidanceScale: 15, decoderCompute: .gpu,
                                    pairedGuidance: true, composition: cover)
        studio.reuse(run)
        XCTAssertEqual(studio.draft.prompt, "Make it a waltz")
        XCTAssertEqual(studio.draft.wordsBrief, "Neon synthwave")
        XCTAssertEqual(studio.draft.seedText, "7")
    }

    func testPendingTagCountsTowardTheBriefAndDuplicatesCollapse() throws {
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = MobileStudio(defaults: defaults)
        studio.draft = MobileComposition()
        XCTAssertEqual(studio.validationIssue, "Describe your music or add a style tag.")
        studio.pendingTag = "synth"
        XCTAssertNil(studio.validationIssue)
        studio.commitPendingTag()
        XCTAssertEqual(studio.pendingTag, "")
        XCTAssertEqual(studio.draft.tags, ["synth"])

        studio.draft.tagsText = "Lofi, jazz, lofi,, Jazz"
        XCTAssertEqual(studio.draft.tags, ["Lofi", "jazz"])
        studio.pendingTag = "JAZZ, piano"
        studio.commitPendingTag()
        XCTAssertEqual(studio.draft.tagsText, "Lofi, jazz, piano")
    }

    func testLibraryRecordingFillsTheSourceWithoutAnotherImport() async throws {
        let directory = URL.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = directory.appending(path: "Room tone.caf")
        try writeTone(to: file)
        let suite = UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let library = MobileLibraryStore(root: directory.appending(path: "library"))
        let recording = try await library.importRecording(from: file)
        let studio = MobileStudio(defaults: defaults, libraryStore: library)
        studio.draft.mode = .repaint
        XCTAssertEqual(MobileComposeAction(studio: studio).missingAudio, true)
        XCTAssertEqual(MobileComposeAction(studio: studio).needsSetup, false)
        try studio.useRecording(recording, in: .source)
        XCTAssertEqual(studio.draft.source?.url, library.recordingURL(recording))
        XCTAssertEqual(MobileComposeAction(studio: studio).missingAudio, false)
        let count = await library.contents().recordings.count
        XCTAssertEqual(count, 1)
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

    /// A sound made on the Mac renders on the model it was tuned for, and says plainly when it isn't tuned for the
    /// draft's model instead of rendering without it.
    func testSoundIsUsedOnlyForTheModelItWasTunedFor() throws {
        let suite = "MobileSoundTests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = MobileStudio(defaults: defaults)
        let url = URL.temporaryDirectory.appending(path: "missing-\(UUID().uuidString).safetensors")
        let fast = SoundSelection.Version(id: UUID(), name: "Version 1", model: .turbo, url: url)
        let sound = SoundSelection(id: UUID(), name: "Tape keys", versions: [fast])
        studio.useSound(sound)
        studio.profile = .sft
        XCTAssertEqual(studio.soundIssue, .notTuned(sound: "Tape keys", model: .sft))
        XCTAssertEqual(studio.soundIssue?.localizedDescription, "Tape keys isn’t tuned for Detailed yet.")
        var draft = studio.draft
        draft.prompt = "Soft keys"
        XCTAssertNil(studio.start(draft, from: .compose, sound: sound), "Nothing renders without the sound.")
        XCTAssertEqual(studio.message, "Tape keys isn’t tuned for Detailed yet.")
        XCTAssertNil(studio.active)
        studio.profile = .turbo
        // Tuned for Fast, but the version made on the Mac hasn't reached this device yet.
        XCTAssertEqual(studio.soundIssue, .unavailable(sound: "Tape keys", version: "Version 1"))
        draft.profile = .turbo
        XCTAssertNil(studio.start(draft, from: .compose, sound: sound), "Nothing renders without the version's file.")
        XCTAssertEqual(studio.message, "Version 1 of Tape keys isn’t on this device yet.")
        XCTAssertFalse(studio.canGenerate)
        try Data("placeholder".utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        XCTAssertNil(studio.soundIssue)
        XCTAssertEqual(try sound.adapter(for: studio.profile.variant).url, url)
        #if canImport(CoreAI)
        XCTAssertFalse(MobileSFTRenderer.usesPairedGuidance(profile: .sft, adapter: try sound.adapter(for: .turbo)))
        XCTAssertTrue(MobileSFTRenderer.usesPairedGuidance(profile: .sft, adapter: nil))
        XCTAssertFalse(MobileSFTRenderer.usesPairedGuidance(profile: .turbo, adapter: nil))
        #endif
    }

}
