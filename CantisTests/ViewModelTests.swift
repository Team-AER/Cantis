import AVFoundation
import SwiftData
import XCTest
@testable import Cantis

@MainActor
final class ViewModelTests: XCTestCase {

    func testListeningPromptUsesComparisonCaptionAndKeepsBlankProjectsPlayable() {
        var project = SoundProject(id: UUID(), name: "Tape room")
        func clip(_ role: SoundSourceClip.Role, _ description: String) -> SoundSourceClip {
            SoundSourceClip(id: UUID(), originalName: "clip.wav", fileExtension: "wav", duration: 2,
                            checksum: "test", caption: description, role: role)
        }

        project.clips = [clip(.excluded, "Skipped"), clip(.training, "  Muted upright piano  "), clip(.holdout, "  ")]
        XCTAssertEqual(SoundComparisonSheet.suggestedPrompt(for: project, draft: "  A shuffle  "), "A shuffle")
        XCTAssertEqual(SoundComparisonSheet.suggestedPrompt(for: project, draft: ""), "Muted upright piano")
        project.clips.append(clip(.holdout, " Brushed snare "))
        XCTAssertEqual(SoundComparisonSheet.suggestedPrompt(for: project, draft: "Existing draft"), "Brushed snare")
        project.clips = []
        XCTAssertFalse(SoundComparisonSheet.suggestedPrompt(for: project, draft: " ").isEmpty)
    }

    // MARK: - GenerationViewModel Tags

    func testGenerationViewModelTagMutations() {
        let viewModel = GenerationViewModel(engine: NativeInferenceEngine())

        viewModel.addTag("Ambient")
        viewModel.addTag("ambient")
        viewModel.addTag("piano")

        XCTAssertEqual(viewModel.tags, ["ambient", "piano"])

        viewModel.removeTag("ambient")
        XCTAssertEqual(viewModel.tags, ["piano"])
    }

    func testAddEmptyTagIsIgnored() {
        let viewModel = GenerationViewModel(engine: NativeInferenceEngine())
        viewModel.addTag("")
        viewModel.addTag("   ")
        XCTAssertTrue(viewModel.tags.isEmpty)
    }

    func testRemoveNonexistentTagDoesNothing() {
        let viewModel = GenerationViewModel(engine: NativeInferenceEngine())
        viewModel.addTag("rock")
        viewModel.removeTag("jazz")
        XCTAssertEqual(viewModel.tags, ["rock"])
    }

    // MARK: - Preset brief typing

    func testPresetBriefTypesOnAndFinishesWithTheWholeBrief() async throws {
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.typeBrief("Warm tape piano", over: .milliseconds(120))
        XCTAssertEqual(draft.prompt, "W")
        XCTAssertEqual(draft.typingBrief, "Warm tape piano")
        XCTAssertNil(draft.missingInput, "The brief being typed counts, so Generate stays available.")
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertEqual(draft.prompt, "Warm tape piano")
        XCTAssertNil(draft.typingBrief)
    }

    func testEditingTheBriefStopsTypingWhereItStands() async throws {
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.typeBrief("Warm tape piano", over: .seconds(5))
        draft.prompt = "My own words"
        XCTAssertNil(draft.typingBrief)
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertEqual(draft.prompt, "My own words")
    }

    func testFinishingOrRestartingTypingLeavesOneWholeBrief() async throws {
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.typeBrief("First brief", over: .seconds(5))
        draft.typeBrief("Second brief", over: .seconds(5))
        draft.finishTypingBrief()
        XCTAssertEqual(draft.prompt, "Second brief")
        XCTAssertNil(draft.typingBrief)
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertEqual(draft.prompt, "Second brief")
    }

    func testDraftStartsBlank() {
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        XCTAssertTrue(draft.prompt.isEmpty && draft.lyrics.isEmpty && draft.tags.isEmpty)
    }

    func testAudioModeInputsAndClipLength() throws {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID()).caf")
        defer { try? FileManager.default.removeItem(at: url) }
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 8000, channels: 1))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8000))
        buffer.frameLength = buffer.frameCapacity
        try AVAudioFile(forWriting: url, settings: format.settings).write(from: buffer)
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.prompt = "A quiet waltz"
        draft.mode = .cover
        XCTAssertNotNil(draft.missingInput)
        draft.sourceAudioURL = url
        XCTAssertNil(draft.missingInput)
        XCTAssertEqual(draft.trackLength, 1)
        draft.mode = .repaint
        XCTAssertNotNil(draft.missingInput)
        draft.repaintRanges = [RepaintRange(start: 0, end: 0.5)]
        XCTAssertNil(draft.missingInput)
        draft.mode = .extract
        XCTAssertNotNil(draft.missingInput)
        draft.referAudioURL = url
        XCTAssertNil(draft.missingInput)
        XCTAssertEqual(draft.trackLength, draft.duration)
    }

    // MARK: - GenerationViewModel Preset

    func testApplyingASoundToAnEmptyAudioDraftCanGenerateFromTheComparisonPrompt() {
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.mode = .cover
        draft.useSoundDescription("Solo piano")
        XCTAssertEqual(draft.mode, .text2music)
        XCTAssertEqual(draft.prompt, "Solo piano")
        XCTAssertNil(draft.missingInput)
    }

    func testApplyingASoundPreservesAnExistingReferenceOrWrittenPrompt() {
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.mode = .extract
        draft.referAudioURL = URL(fileURLWithPath: "/example/reference.wav")
        draft.useSoundDescription("Quiet piano")
        XCTAssertEqual(draft.mode, .extract)
        XCTAssertEqual(draft.prompt, "Quiet piano")
        draft.useSoundDescription("Louder piano")
        XCTAssertEqual(draft.prompt, "Quiet piano")
    }

    func testApplyingPresetUpdatesParameters() {
        let viewModel = GenerationViewModel(engine: NativeInferenceEngine())
        let preset = Preset(
            name: "Test",
            summary: "Summary",
            prompt: "Prompt",
            lyricTemplate: "Lyrics",
            tags: ["a", "b"],
            duration: 55,
            variance: 0.66
        )

        viewModel.applyPreset(preset)

        XCTAssertEqual(viewModel.prompt, "Prompt")
        XCTAssertEqual(viewModel.lyrics, "Lyrics")
        XCTAssertEqual(viewModel.tags, ["a", "b"])
        XCTAssertEqual(viewModel.duration, 55)
        XCTAssertEqual(viewModel.variance, 0.66)
    }

    // MARK: - GenerationViewModel State

    func testInitialStateIsIdle() {
        let viewModel = GenerationViewModel(engine: NativeInferenceEngine())
        XCTAssertEqual(viewModel.state, .idle)
        XCTAssertEqual(viewModel.progress, 0)
        XCTAssertNil(viewModel.currentJobID)
        XCTAssertNil(viewModel.lastTrack)
    }

    func testGenerateWithEmptyPromptFails() throws {
        let engine = NativeInferenceEngine()
        let viewModel = GenerationViewModel(engine: engine)
        viewModel.prompt = "   "

        let config = ModelConfiguration(isStoredInMemoryOnly: true)
        let container = try ModelContainer(for: GeneratedTrack.self, Preset.self, Tag.self, configurations: config)
        viewModel.generate(in: container.mainContext)

        XCTAssertEqual(viewModel.state, .failed("Describe your music to get started."))
    }

    func testCancelResetsState() {
        let viewModel = GenerationViewModel(engine: NativeInferenceEngine())
        viewModel.prompt = "test song"
        viewModel.cancel()

        XCTAssertEqual(viewModel.state, .idle)
        XCTAssertEqual(viewModel.progress, 0)
        XCTAssertNil(viewModel.currentJobID)
    }

    func testGenerateWithEmptyPromptLeavesTaskNil() throws {
        let engine = NativeInferenceEngine()
        let viewModel = GenerationViewModel(engine: engine)
        viewModel.prompt = ""

        let config = ModelConfiguration(isStoredInMemoryOnly: true)
        let container = try ModelContainer(for: GeneratedTrack.self, Preset.self, Tag.self, configurations: config)
        viewModel.generate(in: container.mainContext)

        // Empty-prompt guard returns before assigning generationTask.
        // Cancelling immediately should not throw or crash.
        viewModel.cancel()
        XCTAssertEqual(viewModel.state, .idle)
    }

    // MARK: - GenerationState

    func testGenerationStateIsBusy() {
        XCTAssertFalse(GenerationState.idle.isBusy)
        XCTAssertTrue(GenerationState.preparing.isBusy)
        XCTAssertTrue(GenerationState.generating.isBusy)
        XCTAssertFalse(GenerationState.completed.isBusy)
        XCTAssertFalse(GenerationState.failed("error").isBusy)
    }

    // MARK: - SettingsViewModel

    func testSettingsDefaultValues() {
        let defaults = UserDefaults(suiteName: "test-\(UUID().uuidString)")!
        let vm = SettingsViewModel(defaults: defaults)

        XCTAssertEqual(vm.quantizationMode, .fp16)
        // First-launch default tracks the machine class: ≤ 16 GiB Macs opt in.
        XCTAssertEqual(vm.lowMemoryMode, AppConstants.isLowMemoryMachine)
        XCTAssertEqual(vm.defaultExportFormat, .stored, "Takes export as stored unless the musician picks a format")
        XCTAssertFalse(vm.advancedStudio)
    }

    func testSettingsPersistenceRoundTrip() {
        let suiteName = "test-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!

        let vm1 = SettingsViewModel(defaults: defaults)
        vm1.quantizationMode = .fp16
        vm1.advancedStudio = true
        vm1.lowMemoryMode = true
        vm1.defaultExportFormat = .alac  // .flac is unavailable, use .alac

        let vm2 = SettingsViewModel(defaults: defaults)
        XCTAssertEqual(vm2.quantizationMode, .fp16)
        XCTAssertTrue(vm2.advancedStudio)
        XCTAssertTrue(vm2.lowMemoryMode)
        XCTAssertEqual(vm2.defaultExportFormat, .alac)

        defaults.removePersistentDomain(forName: suiteName)
    }

    func testFreshStudioAndEditorDraftsUseTheDefaultModelsQualityAndRestoreExplicitChoices() throws {
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let settings = SettingsViewModel(defaults: defaults)
        let engine = NativeInferenceEngine(settings: settings)
        let studio = GenerationViewModel(engine: engine)
        let editor = MixGenerationDraft(mixID: UUID(), source: nil, redraw: false, engine: engine, settings: settings).generation
        let fresh = DiTVariant.defaultGenerationVariant
        XCTAssertEqual(fresh, .flash)
        XCTAssertEqual(settings.defaultNumSteps, 15)
        XCTAssertEqual(engine.currentVariant, fresh)
        XCTAssertEqual(engine.activeModelDirectory, engine.mlxModelDirectory(for: fresh))
        for draft in [studio, editor] {
            XCTAssertEqual(draft.numSteps, fresh.defaultNumSteps)
            XCTAssertEqual(draft.cfgScale, fresh.defaultCfgScale)
        }

        XCTAssertTrue(settings.selectModel(.turbo, engine: engine))
        XCTAssertEqual(engine.currentVariant, .turbo)
        XCTAssertEqual(settings.defaultNumSteps, 8)
        XCTAssertEqual(settings.defaultCfgScale, 1)
        settings.defaultNumSteps = 12
        XCTAssertTrue(settings.selectModel(.turbo, engine: engine))
        let reopened = SettingsViewModel(defaults: defaults)
        XCTAssertEqual(reopened.ditVariant, .turbo)
        XCTAssertEqual(reopened.defaultNumSteps, 12)

        XCTAssertTrue(settings.selectModel(.sft, engine: engine))
        settings.defaultNumSteps = 48
        settings.defaultCfgScale = 7.5
        settings.defaultScheduleShift = 2
        let restored = SettingsViewModel(defaults: defaults)
        let restoredDraft = GenerationViewModel(engine: NativeInferenceEngine(settings: restored))
        XCTAssertEqual(restoredDraft.numSteps, 48)
        XCTAssertEqual(restoredDraft.cfgScale, 7.5)
        XCTAssertEqual(restoredDraft.scheduleShift, 2)
        restored.resetToDefaults()
        XCTAssertEqual(restored.ditVariant, .defaultGenerationVariant)
        XCTAssertEqual(restored.defaultNumSteps, DiTVariant.defaultGenerationVariant.defaultNumSteps)
        XCTAssertEqual(restored.defaultCfgScale, DiTVariant.defaultGenerationVariant.defaultCfgScale)
    }

    func testImportedModelKeepsItsCheckpointAndAMissingImportCannotLoadAnotherModel() async throws {
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        let root = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: root)
        }
        let registryURL = root.appending(path: "registry.json")
        let registry = CustomModelRegistry(storeURL: registryURL)
        let model = CustomModel(id: UUID().uuidString, displayName: "My base checkpoint",
                                source: .localFolder(absolutePath: root.appending(path: "weights").path),
                                baseVariant: .base, addedAt: .now)
        registry.add(model)
        let settings = SettingsViewModel(defaults: defaults)
        let engine = NativeInferenceEngine(settings: settings, customModels: registry)
        XCTAssertTrue(settings.selectModel(model.baseVariant, customModelID: model.id, engine: engine))
        settings.defaultNumSteps = 44
        settings.defaultCfgScale = 9
        let restored = SettingsViewModel(defaults: defaults)
        let reopened = NativeInferenceEngine(settings: restored, customModels: CustomModelRegistry(storeURL: registryURL))
        XCTAssertEqual(reopened.activeCustomModel?.id, model.id)
        XCTAssertEqual(reopened.currentVariant, .base)
        XCTAssertEqual(reopened.activeModelDirectory, model.localDirectory)
        XCTAssertEqual(restored.defaultNumSteps, 44)
        XCTAssertEqual(restored.defaultCfgScale, 9)
        reopened.customModels.remove(id: model.id)
        await reopened.checkStatus()
        XCTAssertTrue(reopened.selectedCustomModelMissing)
        XCTAssertFalse(reopened.weightsExist)
        XCTAssertFalse(reopened.hasCoreAIPack)
        guard case .error = reopened.modelState else { return XCTFail("A missing import needs a recovery action") }
        XCTAssertTrue(restored.selectModel(.sft, engine: reopened))
        XCTAssertFalse(reopened.selectedCustomModelMissing)
    }

    func testPersonalSoundStaysInTheDraftAcrossModelsAndPreviewKeepsItsModel() throws {
        let suite = "Cantis-tests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        let adapter = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        defer {
            defaults.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: adapter)
        }
        try Data([0]).write(to: adapter)
        let settings = SettingsViewModel(defaults: defaults)
        settings.ditVariant = .sft
        let engine = NativeInferenceEngine(settings: settings)
        let sound = NativeInferenceEngine.DraftSound(id: UUID(), name: "Piano", url: adapter)
        let preview = NativeInferenceEngine(settings: settings, turboPreviewDirectory: adapter.deletingLastPathComponent())
        XCTAssertEqual(preview.currentVariant, .turbo)
        XCTAssertNoThrow(try preview.selectSound(sound))
        XCTAssertNil(preview.draftSoundIssue)
        XCTAssertNoThrow(try engine.selectSound(sound))
        XCTAssertEqual(engine.draftSoundIssue, .notTuned(sound: "Piano", model: .sft))
        XCTAssertEqual(engine.currentVariant, .sft)

        XCTAssertTrue(engine.beginTraining())
        XCTAssertFalse(settings.selectModel(.turbo, engine: engine))
        XCTAssertEqual(settings.ditVariant, .sft)
        engine.endTraining()
        XCTAssertTrue(settings.selectModel(.turbo, engine: engine))
        XCTAssertEqual(engine.draftSound?.id, sound.id)
        XCTAssertNil(engine.draftSoundIssue)
        XCTAssertTrue(settings.selectModel(.sft, engine: engine))
        XCTAssertEqual(engine.draftSound?.id, sound.id)
        XCTAssertEqual(engine.draftSoundIssue, .notTuned(sound: "Piano", model: .sft))
    }

    func testSettingsUnavailableExportFormatFallsBackToWAV() {
        let suiteName = "test-unavailable-\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Manually persist an unavailable format value as if it was saved by an older build.
        defaults.set(AudioExportFormat.flac.rawValue, forKey: "settings.defaultExportFormat")

        let vm = SettingsViewModel(defaults: defaults)
        XCTAssertEqual(vm.defaultExportFormat, .stored, "Unavailable format should fall back to exporting as stored")
    }

    func testSettingsResetToDefaults() {
        let defaults = UserDefaults(suiteName: "test-\(UUID().uuidString)")!
        let vm = SettingsViewModel(defaults: defaults)
        vm.quantizationMode = .fp16
        vm.lowMemoryMode = !AppConstants.isLowMemoryMachine  // flip away from the machine default so reset is observable

        vm.resetToDefaults()

        XCTAssertEqual(vm.quantizationMode, .fp16)
        XCTAssertEqual(vm.lowMemoryMode, AppConstants.isLowMemoryMachine)
    }

    // MARK: - PlayerViewModel

    func testPlayerViewModelInitialState() {
        let vm = PlayerViewModel()
        XCTAssertNil(vm.loadedPath)
        XCTAssertNil(vm.errorMessage)
        XCTAssertFalse(vm.isPlaying)
        XCTAssertEqual(vm.progress, 0)
        XCTAssertTrue(vm.waveformSamples.isEmpty)
    }

    func testPlayerViewModelLoadInvalidPath() {
        let vm = PlayerViewModel()
        vm.load(path: "/nonexistent/audio.wav")
        XCTAssertNotNil(vm.errorMessage)
    }

    func testPlayerViewModelLoadNilPath() {
        let vm = PlayerViewModel()
        vm.load(path: nil)
        XCTAssertNil(vm.loadedPath)
        XCTAssertNil(vm.errorMessage)
    }

    func testPlayerViewModelClearError() {
        let vm = PlayerViewModel()
        vm.load(path: "/nonexistent/audio.wav")
        XCTAssertNotNil(vm.errorMessage)
        vm.clearError()
        XCTAssertNil(vm.errorMessage)
    }

    // MARK: - SidebarViewModel

    func testRailDestinationsPreserveTheDraftWhileSwitchingStudios() {
        let sidebar = SidebarViewModel()
        let draft = GenerationViewModel(engine: NativeInferenceEngine())
        draft.prompt = "A quiet waltz"

        sidebar.open(.audioToAudio, in: draft)
        XCTAssertEqual(draft.mode, .cover)
        draft.mode = .repaint
        sidebar.open(.soundLibrary, in: draft)
        sidebar.open(.audioToAudio, in: draft)
        XCTAssertEqual(draft.mode, .repaint)
        sidebar.open(.history, in: draft)
        // Compose keeps the starting point chosen in its own menu.
        sidebar.open(.generate, in: draft)
        XCTAssertEqual(sidebar.selectedSection, .audioToAudio)
        XCTAssertEqual(draft.mode, .repaint)
        draft.mode = .text2music
        sidebar.open(.history, in: draft)
        sidebar.open(.generate, in: draft)
        XCTAssertEqual(sidebar.selectedSection, .generate)
        XCTAssertEqual(draft.mode, .text2music)
        XCTAssertEqual(draft.prompt, "A quiet waltz")
    }

    func testToolbarOffersFiveDestinationsWithOneNameEach() {
        XCTAssertEqual(SidebarSection.destinations, [.generate, .record, .soundLibrary, .history, .musicEditor])
        XCTAssertEqual(SidebarSection.destinations.map(\.title), ["Compose", "Record", "Sounds", "Library", "Mix"])
        XCTAssertEqual(SidebarSection.audioToAudio.destination, .generate)
        XCTAssertEqual(SidebarSection.audioToAudio.title, "Compose")
    }

    func testActiveLibraryPlayerCompactsAcrossScreensAndRestoresAtItsOrigin() {
        let sidebar = SidebarViewModel()
        sidebar.selectedSection = .history
        sidebar.showPlayer = true
        sidebar.hasLibraryActivity = { true }
        sidebar.selectedSection = .soundLibrary
        XCTAssertFalse(sidebar.showPlayer)
        sidebar.selectedSection = .musicEditor
        XCTAssertFalse(sidebar.showPlayer)
        sidebar.selectedSection = .history
        XCTAssertTrue(sidebar.showPlayer)

        sidebar.selectedSection = .generate
        sidebar.showPlayer = true
        sidebar.selectedSection = .musicEditor
        sidebar.selectedSection = .generate
        XCTAssertTrue(sidebar.showPlayer)

        sidebar.selectedSection = .musicEditor
        sidebar.hasLibraryActivity = { false }
        sidebar.selectedSection = .generate
        XCTAssertFalse(sidebar.showPlayer)
    }

    func testComposeModesShareOnePlayerOrigin() {
        let sidebar = SidebarViewModel()
        sidebar.hasLibraryActivity = { true }
        sidebar.selectedSection = .generate
        sidebar.showPlayer = true

        // Choosing a clip mode stays on Compose, so the player stays open.
        sidebar.selectedSection = .audioToAudio
        XCTAssertTrue(sidebar.showPlayer)

        // Leaving from a clip mode and returning in text mode restores it.
        sidebar.selectedSection = .soundLibrary
        XCTAssertFalse(sidebar.showPlayer)
        sidebar.selectedSection = .generate
        XCTAssertTrue(sidebar.showPlayer)

        // And the other way round: leave in text mode, return in a clip mode.
        sidebar.selectedSection = .musicEditor
        XCTAssertFalse(sidebar.showPlayer)
        sidebar.selectedSection = .audioToAudio
        XCTAssertTrue(sidebar.showPlayer)
    }

    func testIdleLibraryPanelRetainsItsOrdinaryWorkspaceBehavior() {
        let sidebar = SidebarViewModel()
        sidebar.showPlayer = true
        sidebar.selectedSection = .history
        XCTAssertTrue(sidebar.showPlayer)
    }

    func testSidebarViewModelDefaultSection() {
        let vm = SidebarViewModel()
        XCTAssertEqual(vm.selectedSection, .generate)
    }
}
