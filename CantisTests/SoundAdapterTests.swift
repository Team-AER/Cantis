import Foundation
import XCTest
@testable import Cantis

/// Versions know their model, sounds keep an active version per model, and a render refuses a version it can't use
/// with a typed, plain reason. None of this needs model weights.
final class SoundAdapterTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-adapters-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private func version(_ model: DiTVariant, name: String, number: Int) -> SoundVersion {
        SoundVersion(id: UUID(), name: name, number: number, createdAt: .now, steps: 40, learningRate: 1e-4, rank: 8, alpha: 16,
                     model: model)
    }

    /// A safetensors file with an adapter header and one placeholder factor.
    private func writeAdapter(_ metadata: [String: String], name: String = UUID().uuidString) throws -> URL {
        let url = root.appendingPathComponent(name + ".safetensors")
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
        try data.write(to: url)
        return url
    }

    // MARK: - Versions and sounds

    func testVersionModelDefaultsToFastAndRoundTrips() throws {
        let legacy = #"{"id":"\#(UUID().uuidString)","name":"Version 1","createdAt":0,"steps":40,"learningRate":0.0001,"rank":8,"alpha":16}"#
        let old = try JSONDecoder().decode(SoundVersion.self, from: Data(legacy.utf8))
        XCTAssertEqual(old.knownModel, .turbo)
        XCTAssertFalse(old.isForUnknownModel)
        let detailed = version(.sft, name: "Detailed one", number: 1)
        let data = try JSONEncoder().encode(detailed)
        XCTAssertTrue(String(decoding: data, as: UTF8.self).contains(#""model":"sft""#))
        XCTAssertEqual(try JSONDecoder().decode(SoundVersion.self, from: data).knownModel, .sft)
    }

    /// A version made for a model this build doesn't know stays unknown: it keeps its model name through a save and a
    /// reload (so sync carries it unchanged), and is never offered for a render or chosen as any model's version.
    func testVersionForAnUnknownModelStaysUnknownAndIsNeverChosen() throws {
        for name in ["a-future-model", "xl-sft"] {
            let json = #"{"id":"\#(UUID().uuidString)","name":"Newer","createdAt":0,"steps":40,"learningRate":0.0001,"rank":8,"alpha":16,"model":"\#(name)"}"#
            let unknown = try JSONDecoder().decode(SoundVersion.self, from: Data(json.utf8))
            XCTAssertTrue(unknown.isForUnknownModel, name)
            XCTAssertNil(unknown.knownModel, name)
            XCTAssertEqual(unknown.modelName, name)
            let again = try JSONEncoder().encode(unknown)
            XCTAssertTrue(String(decoding: again, as: UTF8.self).contains(#""model":"\#(name)""#), "The name round-trips.")
            XCTAssertEqual(try JSONDecoder().decode(SoundVersion.self, from: again).modelName, name)

            let fast = version(.turbo, name: "Fast", number: 1)
            var sound = SoundProject(id: UUID(), name: "Keys")
            sound.versions = [unknown, fast]
            sound.activeVersionID = unknown.id
            XCTAssertEqual(sound.activeVersion(for: .turbo)?.id, fast.id, "An unknown version never becomes Fast's.")
            XCTAssertEqual(sound.tunedModels, [.turbo])
            XCTAssertEqual(sound.versions(for: .turbo).map(\.id), [fast.id])
            XCTAssertTrue(sound.activeVersionIDs.isEmpty || sound.activeVersionIDs.values.allSatisfy { $0 != unknown.id })
            let selection = SoundSelection(project: sound, chosen: unknown.id) { self.root.appendingPathComponent($0.uuidString) }
            XCTAssertEqual(selection.versions.map(\.id), [fast.id])
            XCTAssertEqual(selection.version(for: .turbo)?.id, fast.id)
            let reloaded = try JSONDecoder().decode(SoundProject.self, from: JSONEncoder().encode(sound))
            XCTAssertEqual(reloaded.version(unknown.id)?.modelName, name)
            XCTAssertEqual(reloaded.activeVersion(for: .turbo)?.id, fast.id)
        }
    }

    func testSoundKeepsAnActiveVersionForEachModel() throws {
        let fastOld = version(.turbo, name: "Fast 1", number: 1)
        let detailed = version(.sft, name: "Detailed 2", number: 2)
        let fastNew = version(.turbo, name: "Fast 3", number: 3)
        var sound = SoundProject(id: UUID(), name: "Tape keys")
        sound.versions = [fastNew, detailed, fastOld]
        XCTAssertEqual(sound.activeVersion(for: .turbo)?.id, fastNew.id, "With no choice, the newest version of the model.")
        XCTAssertEqual(sound.activeVersion(for: .sft)?.id, detailed.id)
        XCTAssertNil(sound.activeVersion(for: .base))
        XCTAssertEqual(sound.tunedModels, [.turbo, .sft])
        XCTAssertEqual(sound.versions(for: .turbo).map(\.id), [fastNew.id, fastOld.id])

        // The single active version callers already set stays meaningful, and also picks its model's version.
        sound.activeVersionID = fastOld.id
        XCTAssertEqual(sound.activeVersion(for: .turbo)?.id, fastOld.id)
        sound.activeVersionID = detailed.id
        XCTAssertEqual(sound.activeVersion?.id, detailed.id)
        XCTAssertEqual(sound.activeVersion(for: .turbo)?.id, fastOld.id, "Activating a Detailed version keeps Fast's choice.")
        XCTAssertEqual(sound.activeVersion(for: .sft)?.id, detailed.id)

        // Saved and reloaded, every model keeps its choice.
        let reloaded = try JSONDecoder().decode(SoundProject.self, from: JSONEncoder().encode(sound))
        XCTAssertEqual(reloaded.activeVersion(for: .turbo)?.id, fastOld.id)
        XCTAssertEqual(reloaded.activeVersion(for: .sft)?.id, detailed.id)

        // A deleted choice falls back to the model's newest version.
        sound.versions.removeAll { $0.id == fastOld.id }
        XCTAssertEqual(sound.activeVersion(for: .turbo)?.id, fastNew.id)
    }

    func testSoundSavedBeforePerModelChoicesKeepsItsActiveVersion() throws {
        let one = version(.turbo, name: "Version 1", number: 1)
        let two = version(.turbo, name: "Version 2", number: 2)
        let json = """
        {"id":"\(UUID().uuidString)","name":"Old","versions":\(String(decoding: try JSONEncoder().encode([two, one]), as: UTF8.self)),
         "activeVersionID":"\(one.id.uuidString)"}
        """
        let sound = try JSONDecoder().decode(SoundProject.self, from: Data(json.utf8))
        XCTAssertEqual(sound.activeVersion(for: .turbo)?.id, one.id)
        XCTAssertEqual(sound.activeVersionIDs["turbo"], one.id)
    }

    func testSelectionUsesTheChosenVersionOnlyForItsOwnModel() {
        let fastA = version(.turbo, name: "Fast A", number: 1)
        let fastB = version(.turbo, name: "Fast B", number: 2)
        let exploratory = version(.base, name: "Wide", number: 3)
        var sound = SoundProject(id: UUID(), name: "Brushes")
        sound.versions = [exploratory, fastB, fastA]
        sound.activeVersionID = fastA.id
        let selection = SoundSelection(project: sound, chosen: exploratory.id) { self.root.appendingPathComponent($0.uuidString) }
        XCTAssertEqual(selection.version(for: .base)?.id, exploratory.id)
        XCTAssertEqual(selection.version(for: .turbo)?.id, fastA.id, "Fast uses the sound's active Fast version.")
        XCTAssertNil(selection.version(for: .sft))
        XCTAssertNil(selection.version(for: .xlTurbo))
        XCTAssertThrowsError(try selection.adapter(for: .sft)) { error in
            XCTAssertEqual(error as? SoundAdapterError, .notTuned(sound: "Brushes", model: .sft))
            XCTAssertEqual(error.localizedDescription, "Brushes isn’t tuned for Detailed yet.")
        }
        let adapter = try? selection.adapter(for: .turbo)
        XCTAssertEqual(adapter?.model, .turbo)
        XCTAssertEqual(adapter?.versionName, "Fast A")
        XCTAssertEqual(adapter?.url.lastPathComponent, fastA.id.uuidString)
    }

    // MARK: - Version files

    func testArchiveReadsTheModelFromTheHeader() throws {
        let detailed = try writeAdapter(["format": SoundAdapter.format, "model": "sft", "baseIdentity": "x", "rank": "8", "alpha": "16"])
        let reader = try SoundVersionArchive.validate(detailed)
        let record = SoundVersionArchive.version(from: reader.metadata, id: UUID(), fallbackName: "Found", createdAt: .now, origin: .imported)
        XCTAssertEqual(record.model, .sft)
        let legacy = try writeAdapter(["format": SoundAdapter.legacyFormat, "baseIdentity": "x", "rank": "8", "alpha": "16"])
        let old = SoundVersionArchive.version(from: try SoundVersionArchive.validate(legacy).metadata, id: UUID(), fallbackName: "Old",
                                              createdAt: .now, origin: .migrated)
        XCTAssertEqual(old.model, .turbo, "Existing Fast files keep loading as Fast.")
        let xl = try writeAdapter(["format": SoundAdapter.format, "model": "xl-sft", "baseIdentity": "x", "rank": "8", "alpha": "16"])
        XCTAssertThrowsError(try SoundVersionArchive.validate(xl))
        let unnamed = try writeAdapter(["format": SoundAdapter.format, "baseIdentity": "x", "rank": "8", "alpha": "16"])
        XCTAssertThrowsError(try SoundVersionArchive.validate(unnamed))
        // An exported record can't make a file claim another model than its header names.
        var forged = version(.base, name: "Forged", number: 1)
        forged.note = "n"
        let relabelled = try writeAdapter(["format": SoundAdapter.format, "model": "sft", "baseIdentity": "x", "rank": "8", "alpha": "16",
                                           SoundVersionArchive.Key.record: String(decoding: try JSONEncoder.versionArchive.encode(forged), as: UTF8.self)])
        XCTAssertEqual(SoundVersionArchive.version(from: try SoundVersionArchive.validate(relabelled).metadata, id: UUID(),
                                                   fallbackName: "", createdAt: .now, origin: .imported).model, .sft)
    }

    func testRenderCheckGivesATypedReasonForEachProblem() throws {
        let header = ["format": SoundAdapter.format, "model": "sft", "baseIdentity": "abc", "rank": "8", "alpha": "16"]
        let url = try writeAdapter(header)
        func choice(_ url: URL, _ model: DiTVariant) -> SoundAdapterChoice {
            SoundAdapterChoice(soundName: "Keys", versionName: "Version 2", url: url, model: model)
        }
        XCTAssertNoThrow(try choice(url, .sft).check(baseIdentity: "abc"))
        func reason(_ body: () throws -> Void) -> SoundAdapterError? {
            do { try body(); return nil } catch { return error as? SoundAdapterError }
        }
        XCTAssertEqual(reason { try choice(url, .sft).check(baseIdentity: "other") }, .differentBase(sound: "Keys", version: "Version 2", model: .sft))
        XCTAssertEqual(reason { try choice(url, .base).check(baseIdentity: "abc") },
                       .wrongModel(sound: "Keys", version: "Version 2", madeFor: .sft, render: .base))
        let missing = root.appendingPathComponent("not-downloaded.safetensors")
        XCTAssertEqual(reason { try choice(missing, .sft).check(baseIdentity: "abc") }, .unavailable(sound: "Keys", version: "Version 2"))
        let garbage = root.appendingPathComponent("garbage.safetensors")
        try Data("not a version".utf8).write(to: garbage)
        XCTAssertEqual(reason { try choice(garbage, .sft).check(baseIdentity: "abc") }, .damaged(sound: "Keys", version: "Version 2"))
        let legacy = try writeAdapter(["format": SoundAdapter.legacyFormat, "baseIdentity": "abc", "rank": "8", "alpha": "16"])
        XCTAssertNoThrow(try choice(legacy, .turbo).check(baseIdentity: "abc"))
        XCTAssertEqual(SoundAdapterError.unavailable(sound: "Keys", version: "Version 2").localizedDescription,
                       "Version 2 of Keys isn’t on this device yet.")
        for error in [SoundAdapterError.notTuned(sound: "Keys", model: .base), .customModel(sound: "Keys"),
                      .wrongModel(sound: "Keys", version: "V", madeFor: .sft, render: .turbo),
                      .differentBase(sound: "Keys", version: "V", model: .sft), .damaged(sound: "Keys", version: "V")] {
            let text = try XCTUnwrap(error.errorDescription)
            for jargon in ["Turbo", "SFT", "LoRA", "adapter", "Base "] { XCTAssertFalse(text.contains(jargon), text) }
        }
    }

    func testCheckpointIdentityIsHashedOnceAndRehashedWhenTheFileChanges() throws {
        let checkpoint = root.appendingPathComponent("dit_weights.safetensors")
        let store = root.appendingPathComponent("identities.json")
        try Data("first".utf8).write(to: checkpoint)
        let first = try ModelIdentity.digest(of: checkpoint, store: store)
        XCTAssertEqual(first, try ModelIdentity.computeDigest(of: checkpoint))
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.path))
        // A record for the same size and date is trusted without reading the file: prove it with a forged digest.
        var saved = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: store)) as? [String: [String: Any]])
        let key = try XCTUnwrap(saved.keys.first)
        saved[key]?["digest"] = "remembered"
        try JSONSerialization.data(withJSONObject: saved).write(to: store)
        ModelIdentity.forgetRemembered()
        XCTAssertEqual(try ModelIdentity.digest(of: checkpoint, store: store), "remembered")
        // A replaced file has another size or date and is read again.
        try Data("second, longer".utf8).write(to: checkpoint)
        XCTAssertEqual(try ModelIdentity.digest(of: checkpoint, store: store), try ModelIdentity.computeDigest(of: checkpoint))
        ModelIdentity.forgetRemembered()
    }

    func testAlphaIsBoundedToWhatTheRecipeWrites() throws {
        XCTAssertEqual(SoundAdapter.maximumAlpha, SoundTrainingRecipe.alpha)
        XCTAssertEqual(SoundAdapter.rank, SoundTrainingRecipe.rank)
        let header = ["format": SoundAdapter.format, "model": "sft", "baseIdentity": "abc", "rank": "8"]
        for (alpha, usable) in [("16", true), ("4", true), ("16.5", false), ("32", false), ("1e30", false), ("inf", false), ("0", false)] {
            let url = try writeAdapter(header.merging(["alpha": alpha]) { _, new in new })
            let choice = SoundAdapterChoice(soundName: "Keys", versionName: "V", url: url, model: .sft)
            XCTAssertEqual((try? choice.check(baseIdentity: "abc")) != nil, usable, alpha)
            XCTAssertEqual((try? SoundVersionArchive.validate(url)) != nil, usable, alpha)
        }
    }

    func testFileHeaderDeclaresItsModelForSync() throws {
        let detailed = try writeAdapter(["format": SoundAdapter.format, "model": "sft", "baseIdentity": "x", "rank": "8", "alpha": "16"])
        let legacy = try writeAdapter(["format": SoundAdapter.legacyFormat, "baseIdentity": "x", "rank": "8", "alpha": "16"])
        let future = try writeAdapter(["format": SoundAdapter.format, "model": "a-future-model", "baseIdentity": "x", "rank": "8", "alpha": "16"])
        let other = try writeAdapter(["format": "something-else"])
        XCTAssertEqual(try SoundAdapter.declaredModelName(at: detailed), "sft")
        XCTAssertEqual(try SoundAdapter.declaredModelName(at: legacy), "turbo")
        XCTAssertEqual(try SoundAdapter.declaredModelName(at: future), "a-future-model")
        XCTAssertNil(try SoundAdapter.declaredModelName(at: other))
        XCTAssertEqual(try SoundAdapter.model(at: detailed), .sft)
        XCTAssertNil(try SoundAdapter.model(at: future))
        let garbage = root.appendingPathComponent("garbage")
        try Data("nope".utf8).write(to: garbage)
        XCTAssertThrowsError(try SoundAdapter.declaredModelName(at: garbage))
    }

    func testADecoderFaultReadsAsTheSoundsDamagedVersion() async {
        let choice = SoundAdapterChoice(soundName: "Keys", versionName: "Version 3", url: root, model: .sft)
        do {
            _ = try await choice.binding { () async throws -> Int in throw SoundAdapterTensorError(reason: "NaN factor") }
            XCTFail("The fault passed through.")
        } catch {
            XCTAssertEqual(error as? SoundAdapterError, .damaged(sound: "Keys", version: "Version 3"))
        }
        // Anything else, such as a broken pack, passes through as itself.
        do {
            _ = try await choice.binding { () async throws -> Int in throw CocoaError(.fileReadCorruptFile) }
            XCTFail("The error vanished.")
        } catch {
            XCTAssertNil(error as? SoundAdapterError)
        }
    }

    /// Entries are keyed under the home folder, so moving the whole container (as an iPhone app update does) reuses
    /// them; entries whose files have gone are dropped; concurrent writers don't lose each other's entries.
    func testIdentityRecordSurvivesAContainerMoveAndPrunesAndSerialises() throws {
        let homeA = root.appendingPathComponent("ContainerA"), homeB = root.appendingPathComponent("ContainerB")
        let store = root.appendingPathComponent("identities.json")
        let relative = "Documents/SFT/dit/dit_weights.safetensors"
        let fileA = homeA.appending(path: relative)
        try FileManager.default.createDirectory(at: fileA.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("weights".utf8).write(to: fileA)
        _ = try ModelIdentity.digest(of: fileA, store: store, home: homeA)
        var saved = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: store)) as? [String: [String: Any]])
        XCTAssertEqual(Array(saved.keys), ["~/" + relative])
        saved["~/" + relative]?["digest"] = "remembered"
        try JSONSerialization.data(withJSONObject: saved).write(to: store)
        ModelIdentity.forgetRemembered()
        try FileManager.default.createDirectory(at: homeB, withIntermediateDirectories: true)
        try FileManager.default.moveItem(at: homeA.appending(path: "Documents"), to: homeB.appending(path: "Documents"))
        XCTAssertEqual(try ModelIdentity.digest(of: homeB.appending(path: relative), store: store, home: homeB), "remembered",
                       "The moved container's checkpoint isn't hashed again.")

        // Concurrent first reads of several files all land in the record; the gone file's entry is dropped.
        ModelIdentity.forgetRemembered()
        let files = (0..<8).map { homeB.appending(path: "Documents/f\($0)") }
        for (index, file) in files.enumerated() { try Data("file \(index)".utf8).write(to: file) }
        try FileManager.default.removeItem(at: homeB.appending(path: relative))
        DispatchQueue.concurrentPerform(iterations: files.count) { index in
            _ = try? ModelIdentity.digest(of: files[index], store: store, home: homeB)
        }
        let final = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: store)) as? [String: Any])
        XCTAssertEqual(Set(final.keys), Set((0..<8).map { "~/Documents/f\($0)" }))
        ModelIdentity.forgetRemembered()
    }

    /// The first read of a checkpoint runs off the main actor, which keeps running meanwhile, and stops when cancelled.
    @MainActor func testIdentityHashesOffTheMainActorAndCancels() async throws {
        let big = root.appendingPathComponent("big.safetensors")
        FileManager.default.createFile(atPath: big.path, contents: nil)
        let handle = try FileHandle(forWritingTo: big)
        try handle.truncate(atOffset: 1 << 30)   // 1 GB, sparse: reads fast, still takes a while to hash.
        try handle.close()
        var ticks = 0
        let ticker = Task { @MainActor in
            while !Task.isCancelled { ticks += 1; try? await Task.sleep(for: .milliseconds(5)) }
        }
        let digest = try await ModelIdentity.identity(of: big, store: nil)
        ticker.cancel()
        XCTAssertEqual(digest.count, 64)
        // The ticker must both start and resume on the main actor before hashing returns.
        // The number of timer wakeups per second varies with CI load and timer coalescing.
        XCTAssertGreaterThan(ticks, 1, "Hashing blocked the main actor.")

        ModelIdentity.forgetRemembered()
        let hashing = Task { try await ModelIdentity.identity(of: big, store: nil) }
        try await Task.sleep(for: .milliseconds(20))
        hashing.cancel()
        do {
            _ = try await hashing.value
            XCTFail("Hashing ignored cancellation.")
        } catch is CancellationError {}
        ModelIdentity.forgetRemembered()
    }

    // MARK: - Engine

    @MainActor func testDraftSoundStaysAcrossModelsAndSaysWhenItIsNotTuned() throws {
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let settings = SettingsViewModel(defaults: defaults)
        settings.ditVariant = .sft
        let engine = NativeInferenceEngine(settings: settings, modelDirectory: root)
        let fast = SoundSelection.Version(id: UUID(), name: "Version 1", model: .turbo, url: root.appendingPathComponent("a"))
        let sound = SoundSelection(id: UUID(), name: "Piano", versions: [fast])
        XCTAssertNoThrow(try engine.selectSound(sound), "A sound joins the draft whatever the model.")
        XCTAssertEqual(engine.draftSound?.id, sound.id)
        XCTAssertEqual(engine.draftSoundIssue, .notTuned(sound: "Piano", model: .sft))
        XCTAssertNil(engine.draftAdapter)

        XCTAssertTrue(settings.selectModel(.turbo, engine: engine))
        XCTAssertEqual(engine.draftSound?.id, sound.id, "Changing the model keeps the sound in the draft.")
        XCTAssertNil(engine.draftSoundIssue)
        XCTAssertEqual(engine.draftAdapter?.url, fast.url)
        XCTAssertTrue(settings.selectModel(.base, engine: engine))
        XCTAssertEqual(engine.draftSoundIssue, .notTuned(sound: "Piano", model: .base))
        XCTAssertEqual(engine.draftSoundIssue?.localizedDescription, "Piano isn’t tuned for Exploratory yet.")
        XCTAssertEqual(engine.currentVariant, .base, "The model is never switched for the sound.")

        XCTAssertThrowsError(try engine.selectSound(SoundSelection(id: UUID(), name: "Empty", versions: [])))
    }

    @MainActor func testGeneratingWithASoundNotTunedForTheModelThrowsTheTypedReason() async throws {
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let settings = SettingsViewModel(defaults: defaults)
        settings.ditVariant = .sft
        let engine = NativeInferenceEngine(settings: settings, modelDirectory: root)
        try engine.selectSound(SoundSelection(id: UUID(), name: "Piano", url: root.appendingPathComponent("v"), model: .turbo))
        let request = GenerationParameters(prompt: "Keys", lyrics: "", tags: [], duration: 10, variance: 0.5, seed: 1, variant: .sft)
        do {
            for try await _ in engine.generate(request: request, outputDirectory: root) {}
            XCTFail("Rendered without the sound.")
        } catch let error as SoundAdapterError {
            XCTAssertEqual(error, .notTuned(sound: "Piano", model: .sft))
        }
        XCTAssertFalse(engine.isGenerating)
    }

    @MainActor func testPreviewEngineRendersTheVersionsOwnModel() {
        let engine = NativeInferenceEngine(preview: .init(model: .base, directory: root))
        XCTAssertEqual(engine.currentVariant, .base)
        XCTAssertEqual(engine.mlxModelDirectory(for: .base), root)
        let turbo = SoundSelection.Version(id: UUID(), name: "Fast", model: .turbo, url: root)
        let wide = SoundSelection.Version(id: UUID(), name: "Wide", model: .base, url: root)
        XCTAssertEqual(SoundTrainingService.comparisonModel(.original, .init(title: "Wide", sound: .init(
            id: UUID(), name: "S", versions: [turbo, wide], chosenVersionID: wide.id))), .base)
        XCTAssertEqual(SoundTrainingService.comparisonModel(.original, .original), .turbo)
    }

    @MainActor func testComparingASoundOnAModelItIsNotTunedForThrowsBeforeRendering() async throws {
        let engine = NativeInferenceEngine(modelDirectory: root)
        let service = SoundTrainingService(engine: engine)
        let take = SoundTrainingService.ListeningTake(title: "V", sound: .init(id: UUID(), name: "Keys", url: root, model: .turbo))
        do {
            _ = try await service.compare(.original, take, model: .sft, caption: "x", seed: 1)
            XCTFail("Compared on a model the sound isn't tuned for.")
        } catch let error as SoundAdapterError {
            XCTAssertEqual(error, .notTuned(sound: "Keys", model: .sft))
        }
        XCTAssertNil(engine.modelWork)
    }

    func testPausedJobRemembersItsModelAndResumesOnlyForIt() throws {
        let output = root.appendingPathComponent("Adapter")
        let workspace = try SoundTrainingWorkspace(output: output)
        let job = try workspace.begin(output: output, recipe: "r", steps: 10, exampleKeys: [], resume: false, model: .sft)
        XCTAssertEqual(job.tunedModel, .sft)
        XCTAssertEqual(SoundTrainingRun.resumeInfo(in: output)?.model, .sft)
        XCTAssertThrowsError(try workspace.begin(output: output, recipe: "r", steps: 10, exampleKeys: [], resume: true, model: .base))
        XCTAssertEqual(try workspace.begin(output: output, recipe: "r", steps: 10, exampleKeys: [], resume: true, model: .sft).id, job.id)
        // A marker from before models were recorded is a Fast run.
        let legacy = SoundTrainingWorkspace.Job(id: UUID(), recipe: "r", totalSteps: 10, seed: 1, completedSteps: 0)
        try JSONEncoder().encode(legacy).write(to: output.appendingPathComponent("Training/job.json"))
        XCTAssertEqual(SoundTrainingRun.resumeInfo(in: output)?.model, .turbo)
        // Each model's recipe differs, and Fast's is unchanged so paused runs from earlier builds resume.
        let keys = ["k"]
        XCTAssertEqual(try SoundTrainingRun.recipe(keys: keys, learningRate: 1e-4, startingVersionID: nil),
                       try SoundTrainingWorkspace.digest(["turbo-r8-alpha16-dropout0.1-adamw-v1"] + keys))
        let recipes = try SoundAdapter.tunableModels.map { try SoundTrainingRun.recipe(keys: keys, learningRate: 1e-4, startingVersionID: nil, model: $0) }
        XCTAssertEqual(Set(recipes).count, 3)
    }

    /// A version that can't be bound fails as the sound's problem: the model stays usable and its pack is never marked
    /// as failed. Uses a stand-in model folder whose pack manifests exist, so loading reaches the version check.
    @MainActor func testUnusableVersionLeavesTheModelAndPackUsable() async throws {
        let models = root.appendingPathComponent("Models"), support = root.appendingPathComponent("Support")
        let weights = models.appendingPathComponent(DiTVariant.sft.mlxDirectoryName)
        for path in ModelDownloader.requiredWeightPaths {
            let file = weights.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("stand-in".utf8).write(to: file)
        }
        for package in MusicRenderer.packages {
            let folder = weights.appendingPathComponent(package)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: folder.appendingPathComponent("manifest.json"))
        }
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let settings = SettingsViewModel(defaults: defaults)
        settings.ditVariant = .sft
        settings.lowMemoryMode = false
        let engine = NativeInferenceEngine(settings: settings, modelDirectory: models, supportDirectory: support)
        await engine.checkStatus()
        guard MusicRenderer.isAvailable else { throw XCTSkip("Rendering needs Core AI.") }
        let missing = root.appendingPathComponent("not-downloaded-yet.safetensors")
        try engine.selectSound(SoundSelection(id: UUID(), name: "Keys", url: missing, versionName: "Version 2", model: .sft))
        let request = GenerationParameters(prompt: "Keys", lyrics: "", tags: [], duration: 5, variance: 0.5, seed: 1, variant: .sft)
        do {
            for try await _ in engine.generate(request: request, outputDirectory: root) {}
            XCTFail("Rendered without the version.")
        } catch let error as SoundAdapterError {
            XCTAssertEqual(error, .unavailable(sound: "Keys", version: "Version 2"))
        }
        await engine.drainPreview()
        if case .error = engine.modelState { XCTFail("The model was marked broken for a sound's problem.") }
        XCTAssertTrue(engine.packLoadFailures.isEmpty, "The pack isn't offered for repair.")
        XCTAssertEqual(engine.lastSoundError, .unavailable(sound: "Keys", version: "Version 2"))
    }

}
