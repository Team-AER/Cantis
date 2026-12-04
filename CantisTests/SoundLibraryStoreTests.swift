import Foundation
import XCTest
@testable import Cantis

@MainActor
final class SoundLibraryStoreTests: XCTestCase {
    private func temporaryLibrary() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-library-\(UUID())", isDirectory: true)
    }

    func testCopiesSurviveSourceRemovalAndDatasetMetadataSurvivesRelaunch() async throws {
        let root = temporaryLibrary()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = SoundLibraryStore(root: root)
        let project = try await store.create(name: " Tape keys ")
        let original = try AudioFixtures.sineWave()
        defer { try? FileManager.default.removeItem(at: original) }
        let messages = try await store.addClips([original], to: project.id)
        XCTAssertTrue(messages.isEmpty)
        let withClip = try await store.project(project.id)
        XCTAssertEqual(withClip.name, "Tape keys")
        let clip = try XCTUnwrap(withClip.clips.first)
        XCTAssertEqual(clip.duration, 0.5, accuracy: 0.002)
        let copy = store.clipURL(clip, in: project.id)
        let bytes = try Data(contentsOf: original)
        try FileManager.default.removeItem(at: original)
        XCTAssertEqual(try Data(contentsOf: copy), bytes)
        try await store.edit(clip.id, in: project.id, caption: "  A single held tone  ", role: .holdout)
        try await store.rename(project.id, to: "Evening")

        let listing = try await SoundLibraryStore(root: root).list()
        let saved = try XCTUnwrap(listing.projects.first)
        XCTAssertTrue(listing.issues.isEmpty)
        XCTAssertEqual(saved.name, "Evening")
        XCTAssertEqual(saved.clips.first?.caption, "A single held tone")
        XCTAssertEqual(saved.clips.first?.role, .holdout)
        XCTAssertTrue(saved.trainingClips.isEmpty)
        try await store.remove(clip.id, from: project.id)
        XCTAssertFalse(FileManager.default.fileExists(atPath: copy.path))
    }

    func testSavedPassageSurvivesRelaunchAndLoadsTheSelectedAudio() async throws {
        let root = temporaryLibrary()
        let source = try AudioFixtures.sineWave(frequency: 440.25, duration: 14, sampleRate: 48_000)
        defer {
            try? FileManager.default.removeItem(at: source)
            try? FileManager.default.removeItem(at: root)
        }
        let store = SoundLibraryStore(root: root)
        let project = try await store.create(name: "Piano")
        let errors = try await store.addClips([source], to: project.id)
        XCTAssertTrue(errors.isEmpty)
        let added = try await store.project(project.id)
        let original = try XCTUnwrap(added.clips.first)
        XCTAssertNil(original.excerptStart)
        XCTAssertEqual(original.trainingStart, 0)
        XCTAssertEqual(original.latestExcerptStart, 2)
        XCTAssertEqual(original.excerptDuration, 12)
        try await store.edit(original.id, in: project.id, caption: "Steady piano notes", role: .training, excerptStart: 1)
        do {
            try await store.edit(original.id, in: project.id, caption: "Invalid change", role: .excluded, excerptStart: 3)
            XCTFail("A passage cannot extend past the end of the recording.")
        } catch {}
        let reopened = try await SoundLibraryStore(root: root).project(project.id)
        let clip = try XCTUnwrap(reopened.trainingClips.first)
        XCTAssertEqual(clip.caption, "Steady piano notes")
        XCTAssertEqual(clip.trainingStart, 1)
        XCTAssertEqual(clip.usageSummary, "Training · 0:01–0:13 of 0:14")
        let url = store.clipURL(clip, in: project.id)
        let beginning = try AudioFileLoader.loadPCM(url: url, maxDuration: 2)
        let passage = try AudioFileLoader.loadPCM(url: url, start: clip.trainingStart, maxDuration: clip.excerptDuration)
        XCTAssertEqual(passage.count, 12 * 48_000 * 2)
        XCTAssertNotEqual(beginning[64], passage[64])
        XCTAssertEqual(beginning[48_000 * 2 + 64], passage[64], accuracy: 0.0001)
        let first = SoundTrainingClip(url: url, caption: clip.caption)
        let moved = SoundTrainingClip(url: url, caption: clip.caption, excerptStart: clip.trainingStart)
        let originalKey = try SoundTrainingWorkspace.digest(["model", clip.checksum, clip.caption])
        XCTAssertEqual(try first.exampleKey(preparation: "model", audioDigest: clip.checksum), originalKey)
        XCTAssertNotEqual(try moved.exampleKey(preparation: "model", audioDigest: clip.checksum), originalKey)
    }

    func testPartialImportReportsBadAndDuplicateRecordingsWithoutLosingGoodInputs() async throws {
        let root = temporaryLibrary()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = SoundLibraryStore(root: root)
        let project = try await store.create(name: "Sound")
        let first = try AudioFixtures.sineWave(frequency: 110)
        let second = try AudioFixtures.sineWave(frequency: 220)
        defer { try? FileManager.default.removeItem(at: first); try? FileManager.default.removeItem(at: second) }
        let bad = root.appendingPathComponent("broken.wav")
        try Data("junk".utf8).write(to: bad)
        let issues = try await store.addClips([first, bad, first, second], to: project.id)
        let saved = try await store.project(project.id)
        XCTAssertEqual(issues.count, 2)
        XCTAssertEqual(saved.trainingClips.count, 2)
        XCTAssertEqual(Set(saved.clips.map(\.checksum)).count, 2)
        let dir = store.directory(project.id).appendingPathComponent("Clips")
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path).count, 2)

        // Simulate process termination after copying the audio and before committing the manifest.
        let orphan = dir.appendingPathComponent("\(UUID()).wav")
        try FileManager.default.copyItem(at: first, to: orphan)
        let recovered = try await store.list()
        XCTAssertTrue(recovered.issues.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: orphan.path))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: dir.path).count, 2)
    }

    func testDeleteRemovesPrivateTrainingFilesAndRetiresAppliedSound() async throws {
        let root = temporaryLibrary()
        let original = try AudioFixtures.sineWave()
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: original)
        }
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Tape piano")
        let other = try await store.create(name: "Drums")
        let issues = try await store.addClips([original], to: sound.id)
        XCTAssertTrue(issues.isEmpty)
        let sourceBytes = try Data(contentsOf: original)
        let adapterRoot = store.adapterDirectory(sound.id)
        let adapter = adapterRoot.appendingPathComponent("adapter.safetensors")
        var running: SoundTrainingWorkspace? = try SoundTrainingWorkspace(output: adapterRoot)
        XCTAssertNotNil(running)
        try Data("adapter".utf8).write(to: adapter)
        try Data().write(to: adapterRoot.appendingPathComponent("Training/Examples/recording.safetensors"))
        try Data().write(to: adapterRoot.appendingPathComponent("Training/Checkpoints/update.safetensors"))
        let engine = NativeInferenceEngine(turboPreviewDirectory: root)
        try engine.selectSound(.init(id: sound.id, name: sound.name, url: adapter))

        do {
            try await engine.retireSound(sound.id) { try await store.delete(sound.id) }
            XCTFail("Deleted files while the training workspace was locked.")
        } catch AdapterTrainingError.invalid {}
        XCTAssertEqual(engine.draftSound?.id, sound.id)
        XCTAssertTrue(FileManager.default.fileExists(atPath: adapter.path))
        running = nil
        XCTAssertTrue(engine.beginTraining(.comparison))
        do {
            try await engine.retireSound(sound.id) { XCTFail("Started deletion during comparison.") }
            XCTFail("Expected the active comparison to reject deletion.")
        } catch NativeEngineError.generationFailed {}
        engine.endTraining()
        try await engine.retireSound(other.id) { try await store.delete(other.id) }
        XCTAssertEqual(engine.draftSound?.id, sound.id)

        try await engine.retireSound(sound.id) {
            XCTAssertFalse(engine.beginTraining())
            XCTAssertThrowsError(try engine.selectSound(nil))
            try await store.delete(sound.id)
        }
        XCTAssertNil(engine.draftSound)
        XCTAssertNil(engine.modelWork)
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.directory(sound.id).path))
        XCTAssertEqual(try Data(contentsOf: original), sourceBytes)
        try await store.delete(sound.id)
        let reopened = try await SoundLibraryStore(root: root).list()
        XCTAssertTrue(reopened.projects.isEmpty)
        XCTAssertTrue(reopened.issues.isEmpty)
    }

    func testListingCompletesInterruptedDeletionWithoutTouchingOtherProjects() async throws {
        let root = temporaryLibrary()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = SoundLibraryStore(root: root)
        let removed = try await store.create(name: "Removed")
        let kept = try await store.create(name: "Kept")
        let detached = root.appendingPathComponent(".deleting-" + removed.id.uuidString)
        try FileManager.default.moveItem(at: store.directory(removed.id), to: detached)
        let reopened = try await SoundLibraryStore(root: root).list()
        XCTAssertEqual(reopened.projects.map(\.id), [kept.id])
        XCTAssertTrue(reopened.issues.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: detached.path))
    }

    func testBadManifestLeavesOtherSoundsAvailable() async throws {
        let root = temporaryLibrary()
        defer { try? FileManager.default.removeItem(at: root) }
        let store = SoundLibraryStore(root: root)
        let good = try await store.create(name: "Good")
        let damaged = try await store.create(name: "Damaged")
        try Data("{".utf8).write(to: store.directory(damaged.id).appendingPathComponent("project.json"))
        let listing = try await store.list()
        XCTAssertEqual(listing.projects.map(\.id), [good.id])
        XCTAssertEqual(listing.issues.count, 1)
    }
}

extension SoundLibraryStoreTests {
    func testComparisonTakesShareSeekPosition() throws {
        let base = try AudioFixtures.sineWave(frequency: 220)
        let tuned = try AudioFixtures.sineWave(frequency: 330)
        defer { try? FileManager.default.removeItem(at: base); try? FileManager.default.removeItem(at: tuned) }
        let player = SoundComparisonPlayer()
        try player.load(base: base, tuned: tuned)
        XCTAssertTrue(player.ready)
        player.volume = 0.38
        player.seek(to: 0.28)
        player.select(tuned: true)
        XCTAssertEqual(player.volume, 0.38, accuracy: 0.001)
        XCTAssertEqual(player.position, 0.28, accuracy: 0.001)
        XCTAssertFalse(player.playing)
        player.select(tuned: false)
        XCTAssertEqual(player.position, 0.28, accuracy: 0.001)
        player.unload()
        XCTAssertFalse(player.ready)
    }
}
