import XCTest
@testable import CantisMobile

/// The Sounds page's state: where a sound and its files are, what the page says about it, what helps when a sound
/// can't render on the chosen model, and how choices made from the library follow it.
@MainActor
final class MobileSoundsTests: XCTestCase {
    private func version(_ number: Int, _ model: DiTVariant, name: String? = nil) -> SoundVersion {
        SoundVersion(id: UUID(), name: name ?? SoundVersion.defaultName(number), number: number, createdAt: .now, steps: 40,
                     learningRate: 1e-4, rank: 8, alpha: 16, model: model)
    }

    private func clip(_ name: String) -> SoundSourceClip {
        SoundSourceClip(id: UUID(), originalName: name + ".wav", fileExtension: "wav", duration: 12,
                        checksum: String(repeating: "a", count: 64), caption: "", role: .training)
    }

    private func project(_ versions: [SoundVersion], clips: Int = 2) -> SoundProject {
        var value = SoundProject(id: UUID(), name: "Midnight tape", clips: (0..<clips).map { clip("Take \($0)") })
        value.versions = versions
        if let first = versions.first { value.activate(first.id) }
        return value
    }

    // MARK: Where a sound is

    func testASoundIsHereOnceEveryActiveVersionIs() {
        let detailed = version(2, .sft), fast = version(1, .turbo)
        var sound = project([detailed, fast])
        sound.activate(fast.id)
        sound.activate(detailed.id)
        let files: [UUID: Int64] = [detailed.id: 100, fast.id: 100]
        let items: [UUID: SoundSyncItemState] = [detailed.id: .inCloudAndHere, fast.id: .inCloudAndHere]
        XCTAssertEqual(MobileSoundShelf.place(of: sound, items: items, files: files), .here)
        XCTAssertEqual(MobileSoundShelf.place(of: sound, items: [:], files: files), .here, "With sync off the files are simply here.")
    }

    func testADownloadNamesTheVersionOnItsWay() {
        let detailed = version(3, .sft)
        let sound = project([detailed])
        let items: [UUID: SoundSyncItemState] = [detailed.id: .downloading(received: 15, total: 24),
                                                 sound.clips[0].id: .downloading(received: 1, total: 4)]
        let place = MobileSoundShelf.place(of: sound, items: items, files: [:])
        XCTAssertEqual(place, .getting(version: "Version 3", received: 16, total: 28))
        XCTAssertEqual(place.fraction, 16.0 / 28, accuracy: 0.001)
        XCTAssertEqual(MobileSoundShelf.summary(of: sound, place: place), "2 recordings · getting Version 3")
        XCTAssertEqual(MobileSoundGrid.caption(sound, place: .getting(version: nil, received: 15_000_000, total: 24_000_000)),
                       "\(StorageMeter.format(15_000_000)) of \(StorageMeter.format(24_000_000))")
    }

    func testASoundOnlyInICloudSaysWhatItWouldTake() {
        let fast = version(1, .turbo)
        let sound = project([fast], clips: 3)
        let place = MobileSoundShelf.place(of: sound, items: [fast.id: .inCloudOnly(size: 26_000_000)], files: [:])
        XCTAssertEqual(place, .inCloud(bytes: 26_000_000))
        XCTAssertEqual(MobileSoundShelf.summary(of: sound, place: place), "3 recordings · tuned for Fast · in iCloud")
        XCTAssertEqual(MobileSoundShelf.place(of: sound, items: [fast.id: .inCloudOnly(size: nil)], files: [:]), .inCloud(bytes: nil))
    }

    func testAMissingOrFailedVersionIsSaidPlainly() {
        let fast = version(1, .turbo)
        let sound = project([fast])
        XCTAssertEqual(MobileSoundShelf.place(of: sound, items: [:], files: [:]), .failed(SoundSyncItemFailure.missing.message))
        XCTAssertEqual(MobileSoundShelf.place(of: sound, items: [fast.id: .failed(.notUploadedYet)], files: [:]),
                       .failed("Still uploading from another device."))
        XCTAssertEqual(MobileSoundShelf.summary(of: sound, place: .failed("Waiting for a connection.")),
                       "2 recordings · waiting for a connection")
    }

    func testItemPlacesFollowSync() {
        XCTAssertEqual(MobileSoundShelf.itemPlace(.inCloudAndHere, present: false), .here)
        XCTAssertEqual(MobileSoundShelf.itemPlace(.onThisDeviceOnly, present: true), .here)
        XCTAssertEqual(MobileSoundShelf.itemPlace(.onThisDeviceOnly, present: false), .missing)
        XCTAssertEqual(MobileSoundShelf.itemPlace(.sending(sent: 0, total: 9), present: true), .sending)
        XCTAssertEqual(MobileSoundShelf.itemPlace(.inCloudOnly(size: 4), present: false), .inCloud(bytes: 4))
        XCTAssertEqual(MobileSoundShelf.itemPlace(.failed(.storageFull), present: true), .here,
                       "A file iCloud had no room for is still on this device.")
        XCTAssertEqual(MobileSoundShelf.itemPlace(.failed(.damaged("Bad file.")), present: false), .failed("Bad file."))
        XCTAssertEqual(MobileSoundShelf.itemPlace(nil, present: true), .here)
        XCTAssertTrue(MobileSoundItemPlace.sending.isHere)
        XCTAssertEqual(MobileSoundItemPlace.downloading(received: 1, total: 4).fraction, 0.25)
    }

    // MARK: Words

    func testTheSoundSpeaksMusic() {
        let both = project([version(2, .sft), version(1, .turbo)], clips: 6)
        XCTAssertEqual(MobileSoundShelf.tunedLine(both), "tuned for Fast, Detailed")
        XCTAssertEqual(MobileSoundShelf.tunedSentence(both), "Tuned for Detailed and Fast. Cantis uses the version that fits the model you pick.")
        XCTAssertEqual(MobileSoundShelf.summary(of: both, place: .here), "6 recordings · tuned for Fast, Detailed")
        let one = project([version(1, .base)], clips: 1)
        XCTAssertEqual(MobileSoundShelf.tunedSentence(one), "Tuned for Exploratory. Tune it for another model in Cantis on a Mac.")
        XCTAssertEqual(MobileSoundShelf.summary(of: one, place: .here), "1 recording · tuned for Exploratory")
        XCTAssertNil(MobileSoundShelf.tunedLine(project([])))
        for text in [MobileSoundShelf.tunedSentence(both), MobileSoundShelf.tunedSentence(project([]))] {
            for jargon in ["Turbo", "SFT", "LoRA", "adapter", "CloudKit"] { XCTAssertFalse(text.contains(jargon), text) }
        }
    }

    func testAVersionsFacts() throws {
        let calendar = Calendar(identifier: .gregorian)
        let now = try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 12, day: 10, hour: 12)))
        var value = version(4, .sft)
        value.steps = 80
        value.clips = (0..<6).map { SoundVersion.TrainingClip(id: UUID(), name: "\($0)", caption: "") }
        value = SoundVersion(id: value.id, name: value.name, number: 4, createdAt: now.addingTimeInterval(-3600), steps: 80,
                             learningRate: 1e-4, rank: 8, alpha: 16, clips: value.clips, model: .sft)
        XCTAssertEqual(MobileSoundDetail.facts(value, now: now, calendar: calendar), "Today · 80 updates · 6 recordings")
        let older = SoundVersion(id: UUID(), name: "Version 1", number: 1,
                                 createdAt: try XCTUnwrap(calendar.date(from: DateComponents(year: 2026, month: 11, day: 30))),
                                 steps: 0, learningRate: 1e-4, rank: 8, alpha: 16, origin: .imported, model: .turbo)
        let facts = MobileSoundDetail.facts(older, now: now, calendar: calendar)
        XCTAssertTrue(facts.hasSuffix(" · imported"), facts)
        XCTAssertEqual(MobileSoundDetail.title(of: clip("Upright, lid open")), "Upright, lid open")
    }

    func testEveryReasonSyncCantRunHasItsWordsAndAction() {
        for reason in [SoundSyncUnavailable.notSignedIn, .restricted, .notInThisBuild, .storageFull, .network,
                       .temporarilyUnavailable, .accountChanged, .iCloudDataRemoved] {
            let problem = MobileSoundProblem(reason, device: "iPhone")
            XCTAssertFalse(problem.title.isEmpty)
            XCTAssertTrue(problem.detail.hasSuffix("."), problem.detail)
            XCTAssertNotNil(problem.actionTitle, "\(reason) offers a way through.")
            XCTAssertFalse(problem.detail.contains("CloudKit"))
        }
        XCTAssertEqual(MobileSoundProblem(.notSignedIn, device: "iPhone").action, .openSettings)
        XCTAssertEqual(MobileSoundProblem(.storageFull, device: "iPhone").action, .openSettings)
        XCTAssertEqual(MobileSoundProblem(.accountChanged, device: "iPad").action, .useThisAccount)
        XCTAssertEqual(MobileSoundProblem(.notInThisBuild, device: "iPhone").action, .importFile)
        XCTAssertEqual(MobileSoundProblem(.iCloudDataRemoved, device: "iPhone").action, .sendAgain)
        XCTAssertTrue(MobileSoundProblem(.accountChanged, device: "iPad").detail.contains("this iPad"))
    }

    func testSyncActivityInWords() {
        XCTAssertEqual(MobileSoundsStatus.activity(SoundSyncProgress(downloads: 1)), "Getting 1 file from iCloud")
        XCTAssertEqual(MobileSoundsStatus.activity(SoundSyncProgress(downloads: 3)), "Getting 3 files from iCloud")
        XCTAssertEqual(MobileSoundsStatus.activity(SoundSyncProgress(changesToSend: 2)), "Sending changes to iCloud")
        XCTAssertEqual(MobileSoundsStatus.activity(SoundSyncProgress()), "Syncing with iCloud")
    }

    // MARK: Using a sound

    private func selection(_ versions: [(DiTVariant, String)], present: Bool = true) throws -> SoundSelection {
        let folder = FileManager.default.temporaryDirectory.appending(path: "MobileSoundsTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        let entries = try versions.map { model, name in
            let url = folder.appending(path: "\(UUID().uuidString).safetensors")
            if present { try Data("v".utf8).write(to: url) }
            return SoundSelection.Version(id: UUID(), name: name, model: model, url: url)
        }
        return SoundSelection(id: UUID(), name: "Felt piano", versions: entries)
    }

    func testANotTunedSoundOffersTheModelItIsTunedFor() throws {
        let sound = try selection([(.sft, "Version 1")])
        let issue = try XCTUnwrap(MobileStudio.soundIssue(sound, profile: .turbo))
        XCTAssertEqual(issue, .notTuned(sound: "Felt piano", model: .turbo))
        XCTAssertEqual(MobileSoundRemedy.remedy(for: issue, sound: sound, profile: .turbo, installed: { _ in true }, place: { _ in .here }),
                       .switchModel(.sft))
        XCTAssertEqual(MobileSoundRemedy.remedy(for: issue, sound: sound, profile: .turbo, installed: { $0 == .turbo },
                                                place: { _ in .here }), .installModel(.sft),
                       "The model it is tuned for isn't installed: Cantis never switches to a model that can't render.")
        let exploratory = try selection([(.base, "Version 1")])
        let elsewhere = try XCTUnwrap(MobileStudio.soundIssue(exploratory, profile: .sft))
        XCTAssertEqual(MobileSoundRemedy.remedy(for: elsewhere, sound: exploratory, profile: .sft, installed: { _ in true },
                                                place: { _ in .here }), .tuneOnMac)
    }

    func testAVersionNotHereOffersItsDownload() throws {
        let sound = try selection([(.sft, "Version 4")], present: false)
        let issue = try XCTUnwrap(MobileStudio.soundIssue(sound, profile: .sft))
        XCTAssertEqual(issue, .unavailable(sound: "Felt piano", version: "Version 4"))
        let id = try XCTUnwrap(sound.version(for: .sft)?.id)
        XCTAssertEqual(MobileSoundRemedy.remedy(for: issue, sound: sound, profile: .sft, installed: { _ in true },
                                                place: { _ in .inCloud(bytes: 4) }), .download(version: id))
        XCTAssertEqual(MobileSoundRemedy.remedy(for: issue, sound: sound, profile: .sft, installed: { _ in true },
                                                place: { _ in .missing }), .unreachable)
        XCTAssertNil(MobileStudio.soundIssue(try selection([(.sft, "Version 4")]), profile: .sft))
        XCTAssertNil(MobileStudio.soundIssue(nil, profile: .sft))
    }

    func testTheRecordRoomRendersInItsOwnSound() throws {
        let suite = "MobileSoundsTests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = MobileStudio(defaults: defaults)
        let room = MobileRecordRoom(studio: studio, player: MobilePlayer(), defaults: defaults)
        studio.profile = .sft
        room.sound = try selection([(.turbo, "Version 2")])
        XCTAssertEqual(room.soundIssue, .notTuned(sound: "Felt piano", model: .sft))
        XCTAssertNil(studio.sound, "Use in Record leaves Compose's sound alone.")
        studio.profile = .turbo
        XCTAssertNil(room.soundIssue)
    }

    // MARK: Following the library

    private func library() throws -> (SoundLibraryStore, SoundSync, MobileSoundShelf) {
        let folder = FileManager.default.temporaryDirectory.appending(path: "MobileSoundsTests-\(UUID().uuidString)")
        let suite = "MobileSoundsTests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        addTeardownBlock {
            try? FileManager.default.removeItem(at: folder)
            UserDefaults().removePersistentDomain(forName: suite)
        }
        let store = SoundLibraryStore(root: folder.appending(path: "Sounds"))
        let sync = SoundSync(store: store, folder: folder.appending(path: "Sync"), policy: .activeVersions, defaults: defaults,
                             makeTransport: nil)
        return (store, sync, MobileSoundShelf(sync: sync))
    }

    func testChoicesFollowTheLibraryAsItChanges() async throws {
        let (store, sync, shelf) = try library()
        XCTAssertFalse(sync.isAvailableInThisBuild)
        XCTAssertFalse(sync.isEnabled, "Sync is off until the musician turns it on.")
        let made = try await store.create(name: "Choir in the stairwell")
        await shelf.reload()
        XCTAssertTrue(shelf.loaded)
        XCTAssertEqual(shelf.sounds.map(\.name), ["Choir in the stairwell"])
        let chosen = shelf.selection(try XCTUnwrap(shelf.sound(made.id)))
        let renamed = await shelf.rename(made.id, to: "Choir, top floor")
        XCTAssertNil(renamed)
        XCTAssertEqual(shelf.refreshed(chosen)?.name, "Choir, top floor")
        XCTAssertEqual(shelf.onDevice.sounds, 0, "A sound without versions isn't counted as one on this device.")
        let deleted = await shelf.delete(made.id)
        XCTAssertNil(deleted)
        XCTAssertTrue(shelf.sounds.isEmpty)
        XCTAssertNil(shelf.refreshed(chosen), "A deleted sound is no longer offered to Compose or Record.")
    }

    func testComposeAndRecordLetGoOfADeletedSound() async throws {
        let (store, _, shelf) = try library()
        let suite = "MobileSoundsTests-" + UUID().uuidString
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let studio = MobileStudio(defaults: defaults)
        let record = MobileRecordRoom(studio: studio, player: MobilePlayer(), defaults: defaults)
        let made = try await store.create(name: "Felt piano")
        await shelf.reload()
        let chosen = shelf.selection(try XCTUnwrap(shelf.sound(made.id)))
        studio.useSound(chosen)
        record.sound = chosen
        await shelf.rename(made.id, to: "Felt piano, far mic")
        shelf.follow(studio: studio, record: record)
        XCTAssertEqual(studio.sound?.name, "Felt piano, far mic")
        XCTAssertEqual(record.sound?.name, "Felt piano, far mic")
        await shelf.delete(made.id)
        shelf.follow(studio: studio, record: record)
        XCTAssertNil(studio.sound, "Compose stops offering a sound that was deleted, rather than a download that fails.")
        XCTAssertNil(record.sound)
    }

    func testFailuresComeBackToThePageThatAsked() async throws {
        let (store, _, shelf) = try library()
        let made = try await store.create(name: "Tape keys")
        await shelf.reload()
        let removed = await shelf.evict(UUID(), in: made.id)
        let reason = try XCTUnwrap(removed, "Removing a file with iCloud off says why it can't.")
        XCTAssertTrue(reason.hasPrefix("Couldn’t remove a file."), reason)
        let nothing = await shelf.evictEverything()
        XCTAssertNil(nothing, "With nothing to remove, nothing went wrong.")
        let junk = FileManager.default.temporaryDirectory.appending(path: "MobileSoundsTests-\(UUID().uuidString).safetensors")
        try Data("not a version".utf8).write(to: junk)
        defer { try? FileManager.default.removeItem(at: junk) }
        guard case .failure(let problem) = await shelf.importVersion(from: junk, into: nil) else {
            return XCTFail("A file that isn't a version is refused.")
        }
        XCTAssertTrue(problem.message.hasPrefix("Couldn’t import that file."), problem.message)
    }

    // MARK: iCloud off

    func testFilesOnlyInICloudWaitForICloudRatherThanFail() {
        XCTAssertEqual(MobileSoundShelf.itemPlace(.inCloudOnly(size: 9), present: false, syncOn: false), .away(bytes: 9))
        XCTAssertEqual(MobileSoundShelf.itemPlace(.inCloudAndHere, present: true, syncOn: false), .here)
        let fast = version(1, .turbo)
        let sound = project([fast], clips: 3)
        let place = MobileSoundShelf.place(of: sound, items: [fast.id: .inCloudOnly(size: 26)], files: [:], syncOn: false)
        XCTAssertEqual(place, .away(bytes: 26))
        XCTAssertEqual(MobileSoundShelf.summary(of: sound, place: place),
                       "3 recordings · tuned for Fast · in iCloud, turn iCloud on to get it")
        XCTAssertEqual(MobileSoundGrid.caption(sound, place: place), "\(StorageMeter.format(26)) in iCloud")
        XCTAssertEqual(MobileSoundInUse.downloadTitle(.away(bytes: 26)), "Turn on iCloud and download")
    }

    func testTurningICloudOffSaysWhatStaysAndWhatDoesnt() throws {
        XCTAssertNil(MobileSoundShelf.turningOffWarning(versions: 0, recordings: 0, device: "iPhone"),
                     "With everything here, iCloud turns off without asking.")
        let one = try XCTUnwrap(MobileSoundShelf.turningOffWarning(versions: 1, recordings: 0, device: "iPhone"))
        XCTAssertEqual(one, "Everything on this iPhone stays usable. 1 version isn’t on this iPhone and can’t be used or played until you turn iCloud on again. Nothing is deleted from iCloud.")
        let many = try XCTUnwrap(MobileSoundShelf.turningOffWarning(versions: 2, recordings: 5, device: "iPad"))
        XCTAssertTrue(many.contains("2 versions and 5 recordings aren’t on this iPad"), many)
    }

    func testAVersionAwayInICloudOffersTurningItOn() throws {
        let sound = try selection([(.sft, "Version 4")], present: false)
        let issue = try XCTUnwrap(MobileStudio.soundIssue(sound, profile: .sft))
        let id = try XCTUnwrap(sound.version(for: .sft)?.id)
        XCTAssertEqual(MobileSoundRemedy.remedy(for: issue, sound: sound, profile: .sft, installed: { _ in true },
                                                place: { _ in .away(bytes: nil) }), .turnOnICloud(version: id))
    }

    // MARK: Download, then play

    func testARecordingWaitingToPlayStopsWaitingWhenItCantCome() {
        XCTAssertEqual(MobileSoundDetail.pendingOutcome(.downloading(received: 1, total: 2)), .waiting)
        XCTAssertEqual(MobileSoundDetail.pendingOutcome(.inCloud(bytes: nil)), .waiting)
        XCTAssertEqual(MobileSoundDetail.pendingOutcome(.here), .play)
        XCTAssertEqual(MobileSoundDetail.pendingOutcome(.failed("Waiting for a connection.")),
                       .stop("Couldn’t download the recording. Waiting for a connection."))
        if case .stop = MobileSoundDetail.pendingOutcome(.missing) {} else { XCTFail("A missing recording stops waiting.") }
        if case .stop = MobileSoundDetail.pendingOutcome(.away(bytes: nil)) {} else { XCTFail("iCloud off stops waiting.") }
    }

    func testTheComposeRowSaysWhyADownloadFailed() {
        XCTAssertNil(MobileSoundInUse.failureLine(place: .inCloud(bytes: 4), thrown: nil))
        XCTAssertEqual(MobileSoundInUse.failureLine(place: .failed("Waiting for a connection."), thrown: nil),
                       "Couldn’t download it. Waiting for a connection.")
        XCTAssertEqual(MobileSoundInUse.failureLine(place: .inCloud(bytes: 4), thrown: "Couldn’t download it. Offline."),
                       "Couldn’t download it. Offline.")
        XCTAssertEqual(MobileSoundInUse.downloadTitle(.failed("x")), "Try again")
        XCTAssertEqual(MobileSoundInUse.downloadTitle(.inCloud(bytes: 4_000_000)), "Download · \(StorageMeter.format(4_000_000))")
    }

    // MARK: Versions for a model this build doesn't know

    func testAVersionForAnUnknownModelIsShownButNeverUsed() async throws {
        let detailed = version(2, .sft)
        var newer = version(3, .turbo)
        newer.unknownModelName = "xl-turbo"
        XCTAssertNil(newer.knownModel)
        var sound = project([newer, detailed], clips: 2)
        sound.activate(newer.id)
        XCTAssertEqual(sound.tunedModels, [.sft], "Its placeholder model isn't counted.")
        XCTAssertEqual(MobileSoundShelf.tunedLine(sound), "tuned for Detailed")
        XCTAssertNil(sound.activeVersion(for: .turbo), "Never used for Fast.")
        XCTAssertEqual(MobileSoundShelf.keptVersions(of: sound).map(\.id), [detailed.id],
                       "Not downloaded without being asked.")
        let selection = SoundSelection(project: sound, chosen: newer.id) { _ in URL(filePath: "/dev/null") }
        XCTAssertNil(selection.versions.first { $0.id == newer.id }, "Compose and Record never render with it.")
        let spoken = MobileSoundVersionRow.spoken(newer, active: false, facts: "Today")
        XCTAssertFalse(spoken.contains("Fast"), spoken)
        XCTAssertTrue(spoken.contains("Update Cantis to use it."), spoken)

        var onlyUnknown = project([newer])
        onlyUnknown.activate(newer.id)
        XCTAssertTrue(onlyUnknown.tunedModels.isEmpty)
        XCTAssertNil(MobileSoundShelf.tunedLine(onlyUnknown))
        XCTAssertEqual(MobileSoundShelf.tunedSentence(onlyUnknown),
                       "Its versions were made for a model this version of Cantis doesn’t know. Update Cantis to use them.")
        XCTAssertTrue(MobileSoundShelf.keptVersions(of: onlyUnknown).isEmpty)
        // Still downloadable and removable: where it is reads like any other file.
        XCTAssertEqual(MobileSoundShelf.itemPlace(.inCloudOnly(size: 8), present: false), .inCloud(bytes: 8))

        let (_, _, shelf) = try library()
        let refused = await shelf.setActive(newer, in: sound.id)
        XCTAssertEqual(refused, MobileSoundShelf.unknownModelSentence, "It can't be made active.")
    }

    // MARK: What sync decided about a sound

    func testHeldAndKeptSoundsSayWhyWithTheirWayThrough() throws {
        XCTAssertNil(MobileSoundNote(SoundSyncSoundState()))
        var held = SoundSyncSoundState()
        held.fromAnotherAccount = true
        XCTAssertEqual(MobileSoundNote(held), .fromAnotherAccount)
        var kept = SoundSyncSoundState()
        kept.keptAfterDeleteElsewhere = true
        XCTAssertEqual(MobileSoundNote(kept), .keptAfterDeleteElsewhere)

        let sound = project([version(1, .sft)], clips: 3)
        XCTAssertEqual(MobileSoundShelf.summary(of: sound, place: .here, note: .fromAnotherAccount),
                       "3 recordings · from your previous iCloud account")
        XCTAssertEqual(MobileSoundShelf.summary(of: sound, place: .here, note: .keptAfterDeleteElsewhere),
                       "3 recordings · deleted on another device, kept here")
        XCTAssertEqual(MobileSoundGrid.caption(sound, place: .here, note: .fromAnotherAccount), "From your previous iCloud account")
        let sentence = MobileSoundNote.fromAnotherAccount.sentence(device: "iPhone")
        XCTAssertTrue(sentence.contains("nothing of it is deleted from either"), sentence)
        XCTAssertTrue(sentence.contains("signs back in"), sentence)
        XCTAssertEqual(MobileSoundNote.fromAnotherAccount.actionTitle, "Add to This iCloud Account")
        XCTAssertTrue(MobileSoundNote.keptAfterDeleteElsewhere.sentence(device: "iPad").contains("only here now"))
        let account = MobileSoundProblem(.accountChanged, device: "iPhone").detail
        XCTAssertTrue(account.hasPrefix("Nothing is deleted from either account."), account)
        XCTAssertTrue(account.contains("Add to This iCloud Account"), "The problem card names the action the sound page offers.")
    }

    func testAFileTooLargeForICloudIsHereAndSaysSo() {
        let place = MobileSoundShelf.itemPlace(.failed(.tooLarge), present: true)
        XCTAssertEqual(place, .onlyHere("Too large for iCloud, so it stays on this device."))
        XCTAssertTrue(place.isHere, "It plays and renders like any file here.")
        XCTAssertEqual(MobileSoundDetail.pendingOutcome(place), .play)
    }

    func testAHeldSoundsMissingFilesAreInThePreviousAccount() {
        XCTAssertEqual(MobileSoundShelf.itemPlace(.failed(.missing), present: false, held: true), .otherAccount)
        XCTAssertEqual(MobileSoundShelf.itemPlace(nil, present: false, held: true), .otherAccount)
        XCTAssertEqual(MobileSoundShelf.itemPlace(.onThisDeviceOnly, present: true, held: true), .here)
        if case .stop(let reason) = MobileSoundDetail.pendingOutcome(.otherAccount) {
            XCTAssertTrue(reason.contains("signed in before"), reason)
        } else {
            XCTFail("A recording in the other account can't be fetched now.")
        }
    }
}
