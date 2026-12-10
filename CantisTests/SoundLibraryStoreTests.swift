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

// MARK: - Versions

@MainActor
final class SoundVersionStoreTests: XCTestCase {
    private var root: URL!

    override func setUp() async throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-versions-\(UUID())", isDirectory: true)
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: root)
    }

    /// A safetensors file with a valid adapter header and one placeholder factor.
    private func writeAdapter(to url: URL, metadata extra: [String: String] = [:]) throws {
        var metadata = ["format": "cantis-turbo-lora-v1", "baseIdentity": "test", "rank": "8", "alpha": "16.0",
                        "steps": "40", "learningRate": "0.0001"]
        metadata.merge(extra) { _, new in new }
        let header: [String: Any] = [
            "__metadata__": metadata,
            "decoder.layers.0.selfAttn.qProj.loraA": ["dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]],
        ]
        var json = try JSONSerialization.data(withJSONObject: header)
        json.append(contentsOf: [UInt8](repeating: 0x20, count: (8 - json.count % 8) % 8))
        var data = Data()
        withUnsafeBytes(of: UInt64(json.count).littleEndian) { data.append(contentsOf: $0) }
        data.append(json)
        withUnsafeBytes(of: Float(0.5).bitPattern.littleEndian) { data.append(contentsOf: $0) }
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
    }

    private func pressedVersion(in store: SoundLibraryStore, project: UUID, name: String = "", steps: Int = 40) throws -> SoundVersion {
        let id = UUID()
        try writeAdapter(to: store.versionURL(id, in: project), metadata: ["trainingJobID": id.uuidString])
        return SoundVersion(id: id, name: name, createdAt: .now, steps: steps, learningRate: 1e-4, rank: 8, alpha: 16,
                            clips: [.init(id: UUID(), name: "take.wav", caption: "Soft keys")],
                            finalLoss: 0.25, lossCurve: [0.5, 0.4, 0.3])
    }

    func testProjectSavedBeforeVersionsStillOpens() async throws {
        let store = SoundLibraryStore(root: root)
        let id = UUID()
        let folder = store.directory(id)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let legacy = #"{"id":"\#(id.uuidString)","name":"Old piano","clips":[],"updatedAt":700000000}"#
        try Data(legacy.utf8).write(to: folder.appendingPathComponent("project.json"))
        let project = try await store.project(id)
        XCTAssertEqual(project.name, "Old piano")
        XCTAssertTrue(project.versions.isEmpty)
        XCTAssertNil(project.activeVersionID)
        XCTAssertEqual(project.nextVersionName, "Version 1")
        let listing = try await store.list()
        XCTAssertEqual(listing.projects.map(\.id), [id])
        XCTAssertTrue(listing.issues.isEmpty)
    }

    func testSingleAdapterBecomesVersionOneOnceAndFinishesItsJob() async throws {
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Tape keys")
        let jobID = UUID()
        let adapters = store.adapterDirectory(sound.id)
        let legacy = adapters.appendingPathComponent("adapter.safetensors")
        try writeAdapter(to: legacy, metadata: ["trainingJobID": jobID.uuidString, "steps": "120", "learningRate": "0.0002"])
        // A job marker left by a process that stopped after publishing the adapter.
        try FileManager.default.createDirectory(at: adapters.appendingPathComponent("Training"), withIntermediateDirectories: true)
        let marker = SoundTrainingWorkspace.Job(id: jobID, recipe: "r", totalSteps: 120, seed: 1, completedSteps: 115)
        try JSONEncoder().encode(marker).write(to: adapters.appendingPathComponent("Training/job.json"))
        XCTAssertNil(SoundTrainingRun.resumeInfo(in: adapters))

        let first = try await store.list()
        let migrated = try XCTUnwrap(first.projects.first)
        XCTAssertTrue(first.issues.isEmpty)
        XCTAssertEqual(migrated.versions.count, 1)
        let version = try XCTUnwrap(migrated.versions.first)
        XCTAssertEqual(version.id, jobID)
        XCTAssertEqual(version.name, "Version 1")
        XCTAssertEqual(version.number, 1)
        XCTAssertEqual(version.steps, 120)
        XCTAssertEqual(version.learningRate, 2e-4, accuracy: 1e-9)
        XCTAssertEqual(version.origin, .migrated)
        XCTAssertEqual(migrated.activeVersionID, jobID)
        XCTAssertFalse(FileManager.default.fileExists(atPath: legacy.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.versionURL(jobID, in: sound.id).path))
        // The moved file still marks the job as finished.
        XCTAssertNil(SoundTrainingRun.resumeInfo(in: adapters))

        let second = try await SoundLibraryStore(root: root).list()
        XCTAssertEqual(second.projects.first?.versions.map(\.id), [jobID])
        XCTAssertEqual(second.projects.first?.nextVersionName, "Version 2")
    }

    func testVersionFileWithoutManifestEntryIsAdoptedWithItsRecord() async throws {
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Drums")
        let id = UUID()
        let clips = SoundVersionArchive.annotations(name: "Dusty", parentID: nil, clips: [.init(id: UUID(), name: "a.wav", caption: "Brushes")])
        try writeAdapter(to: store.versionURL(id, in: sound.id),
                         metadata: clips.merging(SoundVersionArchive.lossAnnotations([0.6, 0.5, 0.4, 0.3])) { _, new in new })
        let junk = store.versionsDirectory(sound.id).appendingPathComponent("\(UUID()).safetensors")
        try Data("junk".utf8).write(to: junk)

        let listing = try await store.list()
        let project = try XCTUnwrap(listing.projects.first)
        XCTAssertEqual(project.versions.map(\.id), [id])
        let version = try XCTUnwrap(project.versions.first)
        XCTAssertEqual(version.name, "Dusty")
        XCTAssertEqual(version.clips.first?.caption, "Brushes")
        XCTAssertEqual(version.lossCurve.count, 4)
        XCTAssertEqual(version.finalLoss ?? 0, 0.3, accuracy: 1e-6)
        XCTAssertEqual(listing.issues.count, 1, "An unreadable file is reported once, by name, and set aside.")
        XCTAssertTrue(listing.issues[0].contains(junk.lastPathComponent))
        XCTAssertFalse(FileManager.default.fileExists(atPath: junk.path))
        let quarantined = store.versionsDirectory(sound.id).appendingPathComponent(".unreadable-" + junk.lastPathComponent)
        XCTAssertTrue(FileManager.default.fileExists(atPath: quarantined.path))
        let again = try await store.list()
        XCTAssertEqual(again.projects.first?.versions.count, 1)
        XCTAssertTrue(again.issues.isEmpty)
    }

    func testCommitRenameNoteActivateAndDeleteVersions() async throws {
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Keys")
        let one = try await store.commitVersion(pressedVersion(in: store, project: sound.id), to: sound.id)
        let two = try await store.commitVersion(pressedVersion(in: store, project: sound.id, name: " Warm room "), to: sound.id)
        let three = try await store.commitVersion(pressedVersion(in: store, project: sound.id), to: sound.id)
        XCTAssertEqual([one.name, two.name, three.name], ["Version 1", "Warm room", "Version 3"])
        XCTAssertEqual([one.number, two.number, three.number], [1, 2, 3])
        // The file carries the pressed name from the start, so the copy sync sends matches this device's byte for byte.
        let label = try SafetensorsReader(url: store.versionURL(one.id, in: sound.id)).metadata
        XCTAssertEqual(label[SoundVersionArchive.Key.name], "Version 1")
        XCTAssertEqual(label[SoundVersionArchive.Key.note], "")
        var project = try await store.project(sound.id)
        XCTAssertEqual(project.versions.map(\.id), [three.id, two.id, one.id])
        XCTAssertEqual(project.activeVersionID, three.id)

        try await store.renameVersion(one.id, in: sound.id, to: "First take")
        try await store.editVersionNote(one.id, in: sound.id, note: "  Bright, a little thin.  ")
        try await store.setActiveVersion(one.id, in: sound.id)
        // Committing the same version again keeps its number and the name the musician chose.
        let recommitted = try await store.commitVersion(SoundVersion(id: one.id, name: "", createdAt: .now, steps: 40,
                                                                     learningRate: 1e-4, rank: 8, alpha: 16), to: sound.id, activate: false)
        XCTAssertEqual(recommitted.number, 1)
        XCTAssertEqual(recommitted.name, "First take")
        XCTAssertEqual(recommitted.note, "Bright, a little thin.")
        project = try await store.project(sound.id)
        XCTAssertEqual(project.activeVersionID, one.id)
        XCTAssertEqual(project.versions.count, 3)

        project = try await store.deleteVersion(one.id, from: sound.id)
        XCTAssertEqual(project.versions.map(\.id), [three.id, two.id])
        XCTAssertEqual(project.activeVersionID, three.id, "Deleting the active version activates the newest one left.")
        XCTAssertFalse(FileManager.default.fileExists(atPath: store.versionURL(one.id, in: sound.id).path))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: store.versionsDirectory(sound.id).path).count, 2)
        XCTAssertEqual(project.nextVersionName, "Version 4", "A deleted number is never pressed again.")
        let reopened = try await SoundLibraryStore(root: root).list()
        XCTAssertEqual(reopened.projects.first?.versions.map(\.id), [three.id, two.id])
        XCTAssertTrue(reopened.issues.isEmpty)
    }

    func testDeletingAVersionWaitsForTrainingAndOnlyRetiresItsDraft() async throws {
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Keys")
        let kept = try await store.commitVersion(pressedVersion(in: store, project: sound.id), to: sound.id)
        let removed = try await store.commitVersion(pressedVersion(in: store, project: sound.id), to: sound.id)
        let engine = NativeInferenceEngine(turboPreviewDirectory: root)
        try engine.selectSound(.init(id: sound.id, name: sound.name, url: store.versionURL(kept.id, in: sound.id),
                                     versionID: kept.id, versionName: kept.name))

        var lease: SoundTrainingWorkspace? = try SoundTrainingWorkspace(output: store.adapterDirectory(sound.id))
        XCTAssertNotNil(lease)
        do {
            try await engine.retireSound(sound.id, version: removed.id) { try await store.deleteVersion(removed.id, from: sound.id) }
            XCTFail("Deleted a version while its sound was training.")
        } catch AdapterTrainingError.invalid {}
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.versionURL(removed.id, in: sound.id).path))
        lease = nil

        try await engine.retireSound(sound.id, version: removed.id) { try await store.deleteVersion(removed.id, from: sound.id) }
        XCTAssertEqual(engine.draftSound?.versionID, kept.id, "The draft used another version.")
        try await engine.retireSound(sound.id, version: kept.id) { try await store.deleteVersion(kept.id, from: sound.id) }
        XCTAssertNil(engine.draftSound)
        let project = try await store.project(sound.id)
        XCTAssertTrue(project.versions.isEmpty)
        XCTAssertNil(project.activeVersionID)
    }

    func testExportedVersionImportsWithItsNameNoteAndRecord() async throws {
        let store = SoundLibraryStore(root: root)
        let source = try await store.create(name: "Keys")
        var version = try await store.commitVersion(pressedVersion(in: store, project: source.id, name: "Late room", steps: 200), to: source.id)
        try await store.editVersionNote(version.id, in: source.id, note: "Slow ballads")
        let noted = try await store.project(source.id)
        version = try XCTUnwrap(noted.version(version.id))
        let exported = root.appendingPathComponent("Export/Keys – Late room.safetensors")
        try FileManager.default.createDirectory(at: exported.deletingLastPathComponent(), withIntermediateDirectories: true)
        try await store.exportVersion(version.id, in: source.id, to: exported)
        let header = try SoundVersionArchive.validate(exported)
        XCTAssertNotNil(header.metadata[SoundVersionArchive.Key.record])
        XCTAssertEqual(header.metadata["format"], "cantis-turbo-lora-v1")
        let original = try SafetensorsReader(url: store.versionURL(version.id, in: source.id))
        XCTAssertEqual(try header.floats("decoder.layers.0.selfAttn.qProj.loraA"), try original.floats("decoder.layers.0.selfAttn.qProj.loraA"))

        let target = try await store.create(name: "Borrowed")
        let imported = try await store.importVersion(from: exported, into: target.id)
        XCTAssertNotEqual(imported.id, version.id)
        XCTAssertEqual(imported.name, "Late room")
        XCTAssertEqual(imported.note, "Slow ballads")
        XCTAssertEqual(imported.steps, 200)
        XCTAssertEqual(imported.lossCurve, version.lossCurve)
        XCTAssertEqual(imported.number, 1)
        XCTAssertEqual(imported.origin, .imported)
        XCTAssertEqual(imported.clips.map(\.caption), ["Soft keys"])
        XCTAssertEqual(imported.clips.map(\.name), [""], "Exports keep captions but not recording file names.")
        XCTAssertFalse(header.metadata.values.contains { $0.contains("take.wav") })
        let project = try await store.project(target.id)
        XCTAssertEqual(project.activeVersionID, imported.id)

        let junk = root.appendingPathComponent("not-a-version.safetensors")
        try Data("{}".utf8).write(to: junk)
        do {
            try await store.importVersion(from: junk, into: target.id)
            XCTFail("Imported a file that isn't a sound version.")
        } catch {}
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: store.versionsDirectory(target.id).path).count, 1)
    }

    func testPendingJobIsFinishedByItsVersionFile() throws {
        let output = root.appendingPathComponent("Adapter")
        let workspace = try SoundTrainingWorkspace(output: output)
        let job = try workspace.begin(output: output, recipe: "recipe", steps: 10, exampleKeys: [], resume: false,
                                      learningRate: 2e-4, startingVersionID: nil)
        let info = try XCTUnwrap(SoundTrainingRun.resumeInfo(in: output))
        XCTAssertEqual(info.totalSteps, 10)
        XCTAssertEqual(info.learningRate, 2e-4, accuracy: 1e-12)
        try writeAdapter(to: SoundTrainingWorkspace.publishedVersion(job, output: output), metadata: ["trainingJobID": UUID().uuidString])
        XCTAssertNotNil(SoundTrainingRun.resumeInfo(in: output), "Another job's version doesn't finish this one.")
        try writeAdapter(to: SoundTrainingWorkspace.publishedVersion(job, output: output), metadata: ["trainingJobID": job.id.uuidString])
        XCTAssertNil(SoundTrainingRun.resumeInfo(in: output))
    }

    func testJobMarkerFromBeforeVersionsResumesWithTheDefaultRecipe() throws {
        let output = root.appendingPathComponent("Adapter")
        try FileManager.default.createDirectory(at: output.appendingPathComponent("Training"), withIntermediateDirectories: true)
        let marker = #"{"id":"\#(UUID().uuidString)","recipe":"r","totalSteps":40,"seed":7,"completedSteps":12}"#
        try Data(marker.utf8).write(to: output.appendingPathComponent("Training/job.json"))
        let info = try XCTUnwrap(SoundTrainingRun.resumeInfo(in: output))
        XCTAssertEqual(info.completedSteps, 12)
        XCTAssertEqual(info.learningRate, SoundTrainingRecipe.defaultLearningRate)
        XCTAssertNil(info.startingVersionID)
        let keys = ["a", "b"]
        // The recipe and trainer settings the previous build used for every run.
        XCTAssertEqual(SoundTrainingRecipe.rank, 8)
        XCTAssertEqual(SoundTrainingRecipe.alpha, 16)
        XCTAssertEqual(SoundTrainingRecipe.dropout, 0.1)
        XCTAssertEqual(Float(SoundTrainingRecipe.defaultLearningRate), Float(1e-4), "Checkpoints compare the learning rate as a Float.")
        XCTAssertEqual(try SoundTrainingRun.recipe(keys: keys, learningRate: info.learningRate, startingVersionID: info.startingVersionID),
                       try SoundTrainingWorkspace.digest(["turbo-r8-alpha16-dropout0.1-adamw-v1"] + keys))
        XCTAssertNil(info.versionName)
        XCTAssertNotEqual(try SoundTrainingRun.recipe(keys: keys, learningRate: 2e-4, startingVersionID: nil),
                          try SoundTrainingRun.recipe(keys: keys, learningRate: 1e-4, startingVersionID: nil))
        XCTAssertNotEqual(try SoundTrainingRun.recipe(keys: keys, learningRate: 1e-4, startingVersionID: UUID()),
                          try SoundTrainingRun.recipe(keys: keys, learningRate: 1e-4, startingVersionID: nil))
    }

    func testImportedRecordsAreBoundedAndTakeTheirShapeFromTheHeader() async throws {
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Keys")
        let record = SoundVersion(id: UUID(), name: String(repeating: "n", count: 500), note: String(repeating: "x", count: 5_000),
                                  createdAt: .now, steps: 99_999, learningRate: 5, rank: 64, alpha: 999,
                                  clips: (0..<200).map { .init(id: UUID(), name: "c\($0)", caption: "") },
                                  finalLoss: 1e12, lossCurve: (0..<500).map { $0 == 3 ? 1e12 : Double($0) / 500 })
        let json = String(decoding: try JSONEncoder.versionArchive.encode(record), as: UTF8.self)
        let file = root.appendingPathComponent("odd.safetensors")
        try writeAdapter(to: file, metadata: [SoundVersionArchive.Key.record: json])
        let imported = try await store.importVersion(from: file, into: sound.id)
        XCTAssertEqual(imported.name.count, SoundVersion.maximumNameLength)
        XCTAssertEqual(imported.note.count, SoundVersion.maximumNoteLength)
        XCTAssertEqual(imported.steps, 0)
        XCTAssertEqual(imported.learningRate, SoundTrainingRecipe.defaultLearningRate)
        XCTAssertEqual(imported.rank, 8)
        XCTAssertEqual(imported.alpha, 16)
        XCTAssertEqual(imported.clips.count, SoundVersion.maximumClips)
        XCTAssertNil(imported.finalLoss)
        XCTAssertEqual(imported.lossCurve.count, SoundVersion.lossCurvePoints)
        XCTAssertTrue(imported.lossCurve.allSatisfy { $0 <= 1 })

        let folder = root.appendingPathComponent("folder.safetensors", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        do {
            try await store.importVersion(from: folder, into: sound.id)
            XCTFail("Imported a folder.")
        } catch {}
    }

    func testVersionFromANewerBuildStillOpens() throws {
        let json = #"{"id":"\#(UUID().uuidString)","name":"Future","createdAt":0,"origin":"synthesised"}"#
        let version = try JSONDecoder().decode(SoundVersion.self, from: Data(json.utf8))
        XCTAssertEqual(version.origin, .trained)
        XCTAssertEqual(version.name, "Future")
    }

    func testRenameWritesTheFileAndAnEmptyNameRestoresTheDefault() async throws {
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Keys")
        let version = try await store.commitVersion(pressedVersion(in: store, project: sound.id), to: sound.id)
        try await store.renameVersion(version.id, in: sound.id, to: "Warm room")
        try await store.editVersionNote(version.id, in: sound.id, note: "Ballads")
        let header = try SafetensorsReader(url: store.versionURL(version.id, in: sound.id))
        XCTAssertEqual(header.metadata[SoundVersionArchive.Key.name], "Warm room")
        XCTAssertEqual(header.metadata[SoundVersionArchive.Key.note], "Ballads")
        XCTAssertEqual(header.metadata["format"], "cantis-turbo-lora-v1")
        XCTAssertEqual(try header.floats("decoder.layers.0.selfAttn.qProj.loraA"), [0.5])

        // A manifest that lost the entry gets the name and note back from the file.
        let file = store.directory(sound.id).appendingPathComponent("project.json")
        var manifest = try JSONDecoder().decode(SoundProject.self, from: Data(contentsOf: file))
        manifest.versions = []
        manifest.activeVersionID = nil
        try JSONEncoder().encode(manifest).write(to: file)
        let restored = try await store.list().projects.first?.versions.first
        XCTAssertEqual(restored?.name, "Warm room")
        XCTAssertEqual(restored?.note, "Ballads")

        try await store.renameVersion(version.id, in: sound.id, to: "  ")
        let project = try await store.project(sound.id)
        XCTAssertEqual(project.versions.first?.name, SoundVersion.defaultName(project.versions.first?.number ?? 0))
    }

    func testHousekeepingKeepsTheLibraryOrder() async throws {
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Keys")
        let before = try await store.project(sound.id).updatedAt
        try writeAdapter(to: store.adapterDirectory(sound.id).appendingPathComponent("adapter.safetensors"))
        let listed = try await store.list()
        XCTAssertEqual(listed.projects.first?.versions.count, 1)
        XCTAssertEqual(listed.projects.first?.updatedAt, before)
    }

    func testFinishedOrDeletedJobsDoNotComeBackAsPausedRuns() async throws {
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Keys")
        let output = store.adapterDirectory(sound.id)
        var workspace: SoundTrainingWorkspace? = try SoundTrainingWorkspace(output: output)
        let job = try XCTUnwrap(workspace).begin(output: output, recipe: "r", steps: 10, exampleKeys: [], resume: false,
                                                 versionName: "Late room")
        workspace = nil
        XCTAssertEqual(SoundTrainingRun.resumeInfo(in: output)?.versionName, "Late room")
        let checkpoint = output.appendingPathComponent("Training/Checkpoints/\(job.id.uuidString)-5.safetensors")
        try Data().write(to: checkpoint)
        try writeAdapter(to: SoundTrainingWorkspace.publishedVersion(job, output: output), metadata: ["trainingJobID": job.id.uuidString])
        XCTAssertNil(SoundTrainingRun.resumeInfo(in: output))
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.appendingPathComponent("Training/job.json").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: checkpoint.path))

        // A marker restored after the version was deleted.
        let version = try await store.commitVersion(SoundVersion(id: job.id, name: "", createdAt: .now, steps: 10, learningRate: 1e-4,
                                                                 rank: 8, alpha: 16), to: sound.id)
        try JSONEncoder().encode(job).write(to: output.appendingPathComponent("Training/job.json"))
        try await store.deleteVersion(version.id, from: sound.id)
        XCTAssertNil(SoundTrainingRun.resumeInfo(in: output))
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.appendingPathComponent("Training/job.json").path))
    }

    func testLearningRatesReadAsWordsAndLowerCaseScientific() {
        XCTAssertEqual(SoundTrainingRecipe.learningRates.map { SoundTrainingRecipe.rateText($0.value) }, ["5e-5", "1e-4", "2e-4", "4e-4"])
        XCTAssertEqual(SoundTrainingRecipe.rateName(1e-4), "Balanced")
        XCTAssertEqual(SoundTrainingRecipe.rateName(3e-3), "Custom")
        XCTAssertEqual(LossSparkline.sharedRange([
            SoundVersion(id: UUID(), name: "A", createdAt: .now, steps: 1, learningRate: 1e-4, rank: 8, alpha: 16, lossCurve: [0.5, 0.3]),
            SoundVersion(id: UUID(), name: "B", createdAt: .now, steps: 1, learningRate: 1e-4, rank: 8, alpha: 16, lossCurve: [0.4, 0.2]),
        ]), 0.2...0.5)
    }

    func testLossSummaryKeepsAnEvenCurveAndASteadyFinalLoss() {
        let losses = (0..<100).map { Float(1 - Double($0) / 100) }
        let summary = SoundVersion.summarize(losses)
        XCTAssertEqual(summary.curve.count, SoundVersion.lossCurvePoints)
        XCTAssertGreaterThan(summary.curve.first ?? 0, summary.curve.last ?? 1)
        XCTAssertEqual(summary.final ?? 0, 0.055, accuracy: 1e-4)
        XCTAssertEqual(SoundVersion.summarize([0.4, 0.3]).curve, [Double(Float(0.4)), Double(Float(0.3))])
        XCTAssertNil(SoundVersion.summarize([]).final)
    }
}
