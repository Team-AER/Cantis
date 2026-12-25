import Foundation
import XCTest
@testable import Cantis

/// The Mac Sounds page's choices about models and iCloud, without views: which model a run tunes, how a sound's
/// models and sync state read, what the draft card reports, and that deleting a version keeps the other models'
/// choices.
@MainActor
final class SoundTuningUITests: XCTestCase {
    private func version(_ number: Int, _ model: DiTVariant) -> SoundVersion {
        SoundVersion(id: UUID(), name: SoundVersion.defaultName(number), number: number, createdAt: .now, steps: 40,
                     learningRate: 1e-4, rank: 8, alpha: 16, model: model)
    }

    private func project(_ versions: [SoundVersion]) -> SoundProject {
        SoundProject(id: UUID(), name: "Tape keys", versions: versions.sorted { $0.number > $1.number })
    }

    func testTheRunTunesTheContinuedVersionsModelThenTheChoiceThenTheStudioModel() {
        let fast = version(1, .turbo), detailed = version(2, .sft)
        let sound = project([fast, detailed])
        let plan = SoundTrainingPlan()
        XCTAssertEqual(plan.model(for: sound, studio: .sft, advanced: false), .sft, "The studio's model is the default")
        XCTAssertEqual(plan.model(for: sound, studio: .sft, advanced: false, paused: .base), .base,
                       "A paused run's model comes before the studio's, so Start fresh restarts that run")
        XCTAssertEqual(plan.model(for: sound, studio: .xlTurbo, advanced: false), .turbo, "A model a sound can't tune falls back to Fast")
        plan.model = .base
        XCTAssertEqual(plan.model(for: sound, studio: .sft, advanced: true), .base)
        plan.startingFromID = fast.id
        XCTAssertEqual(plan.model(for: sound, studio: .sft, advanced: true), .turbo, "Continuing a version keeps its model")
        XCTAssertEqual(plan.continuing(in: sound, advanced: true)?.id, fast.id)
        // Easy always starts fresh, so a continuation chosen in Advanced neither runs nor locks the model there.
        XCTAssertNil(plan.continuing(in: sound, advanced: false))
        XCTAssertEqual(plan.model(for: sound, studio: .sft, advanced: false), .base)
        plan.reset(model: .sft)
        XCTAssertNil(plan.startingFromID)
        XCTAssertEqual(plan.model, .sft, "A tuning request from Compose survives the reset that opening a sound does")
        plan.reset()
        XCTAssertNil(plan.model)
    }

    func testTunedModelsReadInThePickersOrder() {
        XCTAssertNil(project([]).tunedModelNames)
        let sound = project([version(1, .turbo), version(2, .base), version(3, .sft)])
        XCTAssertEqual(sound.tunedModelsInOrder, [.sft, .turbo, .base])
        XCTAssertEqual(sound.tunedModelNames, "Detailed, Fast, and Exploratory")
        XCTAssertEqual(project([version(1, .turbo), version(2, .sft)]).tunedModelNames, "Detailed and Fast")
    }

    func testASoundsCloudSummaryNamesWhatItIsDoing() {
        XCTAssertNil(SoundCloudSummary().note)
        XCTAssertNil(SoundCloudSummary().badge)
        XCTAssertEqual(SoundCloudSummary(inCloud: true).badge, .inCloud)
        XCTAssertEqual(SoundCloudSummary(keepOnThisMac: true, inCloud: false).note, "only on this Mac")
        XCTAssertEqual(SoundCloudSummary(sending: 2, inCloud: true).note, "sending 2")
        XCTAssertEqual(SoundCloudSummary(receiving: 1, inCloud: true).badge, .receiving(fraction: nil))
        let full = SoundCloudSummary(failure: .storageFull)
        XCTAssertEqual(full.note, "waiting for room in iCloud")
        XCTAssertEqual(full.badge, .issue(.storageFull))
        XCTAssertFalse(SoundCloudBadge.issue(.storageFull).canDownload, "It's here, waiting to go up")
        XCTAssertTrue(SoundCloudBadge.issue(.damaged("Damaged.")).canDownload)
        XCTAssertEqual(SoundCloudBadge.tooLarge.title, "Too large for iCloud, so it stays on this Mac")
        XCTAssertFalse(SoundCloudBadge.tooLarge.canDownload)
        XCTAssertEqual(SoundCloudSummary(tooLarge: 1, inCloud: true).note, "1 too large for iCloud")
        XCTAssertNil(SoundCloudSummary(tooLarge: 1, inCloud: true).failure, "Too large is settled, not a fault")
        let held = SoundCloudSummary(failure: .network, held: .fromAnotherAccount)
        XCTAssertEqual(held.note, "from your previous iCloud account")
        XCTAssertEqual(held.badge, .onlyHere)
        XCTAssertEqual(SoundHeldReason.keptAfterDeleteElsewhere.action, "Send to iCloud again")
        XCTAssertEqual(SoundCloudBadge.sending(bytes: 0).title, "Sending")
        XCTAssertEqual(SoundCloudBadge.notHere(bytes: nil).title, "In iCloud, not on this Mac")
        XCTAssertTrue(SoundCloudBadge.notHere(bytes: 10).canDownload)
        XCTAssertFalse(SoundCloudBadge.inCloud.canDownload)
    }

    func testSyncThatIsOffMarksNothing() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "Cantis-sync-ui-\(UUID())")
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: root)
        }
        let store = SoundLibraryStore(root: root.appending(path: "Sounds"))
        let created = try await store.create(name: "Tape keys")
        let sync = SoundSync(store: store, folder: root.appending(path: "Sync"), policy: .everything, defaults: defaults, makeTransport: nil)
        XCTAssertFalse(sync.isAvailableInThisBuild)
        XCTAssertFalse(sync.showsItemStates)
        XCTAssertNil(sync.summary(of: created))
        XCTAssertNil(sync.badge(for: UUID()))
        XCTAssertNil(sync.deletionNote(sound: created.id), "A sound iCloud never had: its delete never mentions iCloud")
    }

    func testTuningRequestOpensSounds() {
        let sidebar = SidebarViewModel()
        let id = UUID()
        sidebar.tune(id, for: .base)
        XCTAssertEqual(sidebar.selectedSection, .soundLibrary)
        XCTAssertEqual(sidebar.soundTuning, SoundTuningRequest(sound: id, model: .base))
    }

    func testStorageNamesSoundRecordingsPlainly() {
        XCTAssertEqual(StorageKind.soundTraining.title, "Sound recordings")
        XCTAssertEqual(StorageKind.soundVersions.title, "Sound versions")
    }

    func testDraftCardReportsAVersionFileThatIsNotOnThisMacAndStopsTheRender() throws {
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        let folder = FileManager.default.temporaryDirectory.appending(path: "Cantis-draft-\(UUID())", directoryHint: .isDirectory)
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: folder)
        }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let settings = SettingsViewModel(defaults: defaults)
        settings.ditVariant = .sft
        let engine = NativeInferenceEngine(settings: settings)
        let fast = version(1, .turbo), detailed = version(2, .sft)
        let sound = project([fast, detailed])
        let selection = SoundSelection(project: sound, chosen: detailed.id) { folder.appending(path: "\($0.uuidString).safetensors") }
        try engine.selectSound(selection)
        XCTAssertEqual(engine.soundIssue(selection, on: .xlTurbo), .customModel(sound: "Tape keys"))
        XCTAssertNil(engine.draftSoundIssue, "The engine checks files when it renders")
        XCTAssertEqual(engine.draftSoundProblem, .unavailable(sound: "Tape keys", version: "Version 2"))

        let draft = GenerationViewModel(engine: engine)
        draft.prompt = "Slow piano"
        XCTAssertEqual(draft.missingInput, "Version 2 of Tape keys isn’t on this device yet.")

        try Data([0]).write(to: folder.appending(path: "\(detailed.id.uuidString).safetensors"))
        XCTAssertNil(engine.draftSoundProblem)
        XCTAssertTrue(settings.selectModel(.base, engine: engine))
        XCTAssertEqual(engine.draftSoundProblem, .notTuned(sound: "Tape keys", model: .base))
        XCTAssertEqual(draft.missingInput, "Tape keys isn’t tuned for Exploratory yet.")
        draft.mode = .instrumentLayer
        XCTAssertNotEqual(draft.missingInput, "Tape keys isn’t tuned for Exploratory yet.", "An instrument layer renders without the sound")
    }

    func testDeletingTheActiveVersionKeepsAnotherModelsChoice() async throws {
        let root = FileManager.default.temporaryDirectory.appending(path: "Cantis-library-\(UUID())", directoryHint: .isDirectory)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = SoundLibraryStore(root: root)
        let sound = try await store.create(name: "Tape keys")
        try FileManager.default.createDirectory(at: store.versionsDirectory(sound.id), withIntermediateDirectories: true)
        func press(_ model: DiTVariant) async throws -> SoundVersion {
            let pressed = SoundVersion(id: UUID(), name: "", createdAt: .now, steps: 40, learningRate: 1e-4, rank: 8, alpha: 16, model: model)
            try Data([0]).write(to: store.versionURL(pressed.id, in: sound.id))
            return try await store.commitVersion(pressed, to: sound.id)
        }
        let first = try await press(.turbo)
        _ = try await press(.turbo)
        let detailed = try await press(.sft)
        try await store.setActiveVersion(first.id, in: sound.id)
        try await store.setActiveVersion(detailed.id, in: sound.id)
        var saved = try await store.project(sound.id)
        XCTAssertEqual(saved.activeVersion(for: .turbo)?.id, first.id)
        XCTAssertEqual(saved.activeVersionID, detailed.id)

        saved = try await store.deleteVersion(detailed.id, from: sound.id)
        XCTAssertEqual(saved.activeVersion(for: .turbo)?.id, first.id, "Fast keeps the version the musician made active")
        XCTAssertEqual(saved.activeVersionID, first.id)
        XCTAssertNil(saved.activeVersion(for: .sft))
        XCTAssertNil(saved.activeVersionIDs[DiTVariant.sft.rawValue])
    }

    // MARK: Review fixes

    private func temporary(_ name: String) -> URL {
        FileManager.default.temporaryDirectory.appending(path: "Cantis-\(name)-\(UUID())", directoryHint: .isDirectory)
    }

    /// A sound in the library with one recording and a valid version file for `model`.
    private func makeSound(in store: SoundLibraryStore, model: DiTVariant) async throws -> (SoundProject, SoundVersion) {
        let sound = try await store.create(name: "Tape keys")
        let clip = try AudioFixtures.sineWave()
        defer { try? FileManager.default.removeItem(at: clip) }
        _ = try await store.addClips([clip], to: sound.id)
        try FileManager.default.createDirectory(at: store.versionsDirectory(sound.id), withIntermediateDirectories: true)
        let id = UUID()
        try DemoSounds.writeVersionFile(to: store.versionURL(id, in: sound.id), name: "", model: model, steps: 40)
        let version = try await store.commitVersion(
            SoundVersion(id: id, name: "", createdAt: .now, steps: 40, learningRate: 1e-4, rank: 8, alpha: 16, model: model),
            to: sound.id)
        return (try await store.project(sound.id), version)
    }

    func testTheDraftFollowsTheLibraryAndLetsGoOfASoundDeletedElsewhere() async throws {
        let root = temporary("upkeep")
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: root)
        }
        let store = SoundLibraryStore(root: root)
        let (sound, fast) = try await makeSound(in: store, model: .turbo)
        let settings = SettingsViewModel(defaults: defaults)
        settings.ditVariant = .sft
        let engine = NativeInferenceEngine(settings: settings)
        try engine.selectSound(SoundSelection(project: sound, chosen: fast.id) { store.versionURL($0, in: sound.id) })
        var outcome = await DraftSoundUpkeep.refresh(engine: engine, store: store)
        XCTAssertEqual(outcome, .unchanged)
        XCTAssertEqual(engine.draftSoundIssue, .notTuned(sound: "Tape keys", model: .sft))

        // A Detailed version arrives (tuned here or on another Mac): the draft picks it up and can render on Detailed.
        let id = UUID()
        try DemoSounds.writeVersionFile(to: store.versionURL(id, in: sound.id), name: "", model: .sft, steps: 40)
        let detailed = try await store.commitVersion(
            SoundVersion(id: id, name: "", createdAt: .now, steps: 40, learningRate: 1e-4, rank: 8, alpha: 16, model: .sft), to: sound.id)
        outcome = await DraftSoundUpkeep.refresh(engine: engine, store: store)
        XCTAssertEqual(outcome, .reselected)
        XCTAssertEqual(engine.draftSound?.version(for: .sft)?.id, detailed.id)
        XCTAssertEqual(engine.draftSound?.chosenVersionID, fast.id, "The version the musician chose stays chosen")
        XCTAssertNil(engine.draftSoundBlocker)

        // Another active version for Fast is picked up too.
        try await store.setActiveVersion(fast.id, in: sound.id)
        _ = await DraftSoundUpkeep.refresh(engine: engine, store: store)
        XCTAssertEqual(engine.draftSound?.activeVersionIDs[DiTVariant.turbo.rawValue], fast.id)

        // Deleted on another device: the sound's folder goes, and the draft lets go of it with a reason.
        try FileManager.default.removeItem(at: store.directory(sound.id))
        outcome = await DraftSoundUpkeep.refresh(engine: engine, store: store)
        XCTAssertEqual(outcome, .removed("“Tape keys” was deleted, so this draft no longer uses it."))
        XCTAssertNil(engine.draftSound)
        let draft = GenerationViewModel(engine: engine)
        draft.prompt = "Slow piano"
        XCTAssertNil(draft.missingInput, "Nothing stale is left to block a render")
    }

    func testDeletingSomethingInICloudSaysItLeavesTheOtherDevicesEvenWithSyncOff() async throws {
        let root = temporary("deletion-note")
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: root)
        }
        let store = SoundLibraryStore(root: root.appending(path: "Sounds"))
        let (sound, version) = try await makeSound(in: store, model: .turbo)
        let cloud = DemoSoundCloud(sendDelay: .zero)
        let sync = SoundSync(store: store, folder: root.appending(path: "Sync"), policy: .everything, defaults: defaults,
                             makeTransport: { DemoSoundTransport(cloud: cloud) })
        sync.start()
        XCTAssertNil(sync.deletionNote(sound: sound.id), "Only on this Mac while sync has never been on")
        sync.setEnabled(true)
        for _ in 0..<20 where sync.items[version.id] != .inCloudAndHere {
            sync.refresh()
            await sync.settle()
        }
        XCTAssertEqual(sync.items[version.id], .inCloudAndHere)
        XCTAssertEqual(sync.deletionNote(sound: sound.id), SoundCloudWording.removedEverywhere)
        XCTAssertEqual(sync.deletionNote(sound: sound.id, item: version.id), SoundCloudWording.removedEverywhere)

        sync.setEnabled(false)
        await sync.settle()
        XCTAssertEqual(sync.deletionNote(sound: sound.id), SoundCloudWording.removedWhenSyncIsNextOn)
        XCTAssertEqual(sync.deletionNote(sound: sound.id, item: version.id), SoundCloudWording.removedWhenSyncIsNextOn)
        let (fresh, freshVersion) = try await makeSound(in: store, model: .sft)
        await sync.settle()
        XCTAssertNil(sync.deletionNote(sound: fresh.id, item: freshVersion.id), "Made while sync is off: only here")
        sync.shutdown()
    }

    func testAVersionForAModelThisBuildDoesNotKnowIsNeverOfferedForARender() {
        let fast = version(1, .turbo)
        var newer = version(2, .turbo)
        newer.unknownModelName = "studio-xl"
        let sound = project([fast, newer])
        XCTAssertEqual(sound.tunedModelsInOrder, [.turbo], "It doesn't pass for Fast")
        XCTAssertEqual(sound.tunedModelNames, "Fast")
        XCTAssertEqual(sound.versions(for: .turbo).map(\.id), [fast.id])

        let plan = SoundTrainingPlan()
        plan.startingFromID = newer.id
        XCTAssertNil(plan.continuing(in: sound, advanced: true), "It can't be tuned further here")
        XCTAssertEqual(plan.model(for: sound, studio: .sft, advanced: true), .sft)

        let selection = SoundSelection(project: sound, chosen: newer.id) { _ in URL(filePath: "/dev/null") }
        XCTAssertEqual(selection.versions.map(\.id), [fast.id], "A draft never holds it")
        XCTAssertNil(selection.chosenVersion)
        XCTAssertNil(selection.version(for: .turbo).flatMap { $0.id == newer.id ? $0 : nil })
    }

    func testHeldSoundsSayWhyAndOfferToSyncWhileSyncIsOn() {
        let kept = SoundSyncSoundState(keepOnThisDevice: true, keptAfterDeleteElsewhere: true)
        XCTAssertNil(SoundHeldReason(kept, syncing: false), "Sync off says nothing")
        XCTAssertEqual(SoundHeldReason(kept, syncing: true), .keptAfterDeleteElsewhere)
        XCTAssertEqual(SoundHeldReason(SoundSyncSoundState(fromAnotherAccount: true), syncing: true), .fromAnotherAccount)
        XCTAssertNil(SoundHeldReason(SoundSyncSoundState(keepOnThisDevice: true), syncing: true), "The musician's own choice")
        XCTAssertEqual(SoundHeldReason.fromAnotherAccount.action, "Add to this iCloud account")
        XCTAssertFalse(SoundHeldReason.fromAnotherAccount.explanation.contains("device"), "Mac words on the Mac")
    }
}
