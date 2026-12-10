import AppKit
import CloudKit
import Foundation
import Synchronization

#if DEBUG

/// Debug only: `--ui-render-check --ui-sync-check <role> --ui-sync-check-exchange <folder>` proves Sounds sync end to
/// end against the real iCloud account this build is signed for, one role per launch, in the render check's isolated
/// home (see `RenderCheck`). Two homes act as two devices on one account; the exchange folder carries JSON and audio
/// between launches.
///
/// The session uses the real `SoundSync` with `CloudKitSoundTransport` (the entitlement check included) over a
/// sound library and sync folder that stay put between launches of one home (`<home>/RenderCheck/SyncCheck`).
/// Roles: `make`, `make-plain`, `receive`, `confirm`, `watch`, `rename`, `delete`, `gone` and `survey`
/// (docs/DEVELOPMENT.md has the order). `make-plain` makes a sound with recordings and no version, so it needs no model:
/// enough for `watch`, `rename`, `delete` and `gone`, which only follow the sound. Every result is a `RENDER CHECK SYNC` line with `ok`, `FAIL` or `note`; the last line is
/// `SYNC CHECK PASSED` or `SYNC CHECK FAILED: …`, and the app exits 0 or 1. Every wait gives up after
/// `--ui-sync-check-timeout` seconds (default 300) and then prints the sync status, every item state, the engine's
/// counters and the last raw CloudKit error.
///
/// Other flags: `--ui-sync-check-policy everything|active` (active is what iPhone and iPad use),
/// `--ui-sync-check-name <text>` for `rename`, `--ui-sync-check-expect-name <text>` for `watch`,
/// `--ui-sync-check-purge` for `survey`, and SoundCheck's `--ui-sound-check-steps` / `--ui-sound-check-seconds`.
@MainActor
enum SoundSyncCheck {
    enum Role: String, CaseIterable { case make, makePlain = "make-plain", receive, confirm, watch, rename, delete, gone, survey }

    nonisolated static var isEnabled: Bool {
        RenderCheck.isEnabled && ProcessInfo.processInfo.arguments.contains("--ui-sync-check")
    }

    nonisolated static var role: Role? { value(after: "--ui-sync-check").flatMap(Role.init(rawValue:)) }

    nonisolated private static func value(after flag: String) -> String? {
        let arguments = ProcessInfo.processInfo.arguments
        guard let index = arguments.firstIndex(of: flag), arguments.indices.contains(index + 1) else { return nil }
        return arguments[index + 1]
    }

    nonisolated private static func flagged(_ flag: String) -> Bool { ProcessInfo.processInfo.arguments.contains(flag) }

    /// The home's sync check folder: its sound library and sync state survive relaunches of that home.
    nonisolated static var folder: URL { RenderCheck.home.appending(path: "RenderCheck/SyncCheck", directoryHint: .isDirectory) }
    nonisolated static var soundsRoot: URL { folder.appending(path: "Sounds", directoryHint: .isDirectory) }
    nonisolated static var syncFolder: URL { folder.appending(path: "Sync", directoryHint: .isDirectory) }

    nonisolated static var policy: SoundSyncEngine.DownloadPolicy {
        value(after: "--ui-sync-check-policy") == "active" ? .activeVersions : .everything
    }

    private static var timeout: TimeInterval { value(after: "--ui-sync-check-timeout").flatMap(TimeInterval.init) ?? 300 }

    /// The session's real sync, or nil outside the sync check.
    static func makeSync(store: SoundLibraryStore) -> SoundSync? {
        guard isEnabled else { return nil }
        return SoundSync.standard(store: store, defaults: RenderCheck.defaults, folder: syncFolder, policy: policy)
    }

    /// The watch role measures what arrives by itself: the app doesn't refresh when it becomes active.
    nonisolated static var suppressesRefresh: Bool { isEnabled && role == .watch }

    // MARK: - Pushes and registration (from the app delegate)

    private static var pushes: [Date] = []
    /// The session's sync, for the app delegate's push handler: a check never opens the window that hands it over.
    static var activeSync: SoundSync?
    private static var registration: String?

    static func notePush() {
        guard isEnabled else { return }
        pushes.append(Date())
        say("note a push reached the app (\(pushes.count) so far)")
    }

    static func noteRegistration(_ result: Result<Data, Error>) {
        guard isEnabled else { return }
        switch result {
        case .success(let token): registration = "registered for remote notifications (token \(token.count) bytes)"
        case .failure(let error):
            let nsError = error as NSError
            registration = "registration for remote notifications failed: \(nsError.domain) \(nsError.code) \(nsError.localizedDescription)"
        }
        say("note " + (registration ?? ""))
    }

    // MARK: - Reporting

    private static let start = Date()
    private static var failures: [String] = []

    private static func say(_ line: String) {
        let stamp = String(format: "%.3f %8.2f s  ", Date().timeIntervalSince1970, Date().timeIntervalSince(start))
        RenderCheck.say("SYNC " + stamp + line)
    }

    private static func expect(_ condition: Bool, _ what: String) {
        say((condition ? "ok   " : "FAIL ") + what)
        if !condition { failures.append(what) }
    }

    private static func note(_ what: String) { say("note " + what) }

    private struct CheckError: LocalizedError {
        let errorDescription: String?
        init(_ text: String) { errorDescription = text }
    }

    // MARK: - Exchange

    struct FileFact: Codable, Equatable {
        var id: UUID
        var name: String
        var sha256: String
        var size: Int64
    }

    struct RenderSettings: Codable {
        var prompt: String
        var tags: [String]
        var seconds: Double
        var seed: Int
        var variance: Double
        var model: String

        var parameters: GenerationParameters {
            GenerationParameters(prompt: prompt, lyrics: "", tags: tags, duration: seconds, variance: variance, seed: seed,
                                 variant: DiTVariant(rawValue: model) ?? .turbo)
        }
    }

    /// The part of `made.json` that `watch`, `rename`, `delete` and `gone` need, written alone by `make-plain`.
    struct MadeSound: Codable {
        var soundID: UUID
        var soundName: String
    }

    struct Made: Codable {
        var soundID: UUID
        var soundName: String
        var versionID: UUID
        var version: FileFact
        var recordings: [FileFact]
        var render: RenderSettings
        var renderFile: String
        var uploadSeconds: Double
        var uploadBytes: Int64
    }

    struct Received: Codable {
        var soundID: UUID
        var name: String
        var clipID: UUID
        var caption: String
        var policy: String
    }

    struct Confirmed: Codable {
        var soundID: UUID
        var name: String
        var caption: String
        var recordsSentThisLaunch: Int
        var filesUploadedThisLaunch: Int
        var downloadsThisLaunch: Int
    }

    private static var exchange: URL {
        get throws {
            guard let path = value(after: "--ui-sync-check-exchange") else { throw CheckError("--ui-sync-check-exchange <folder> is required") }
            let url = URL(fileURLWithPath: path, isDirectory: true)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            return url
        }
    }

    private static func write<T: Encodable>(_ value: T, _ name: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let url = try exchange.appending(path: name)
        try encoder.encode(value).write(to: url, options: .atomic)
        say("wrote \(url.path)")
    }

    private static func read<T: Decodable>(_ type: T.Type, _ name: String) throws -> T {
        let url = try exchange.appending(path: name)
        guard let data = try? Data(contentsOf: url) else { throw CheckError("\(url.path) is missing: run the role that writes it first") }
        return try JSONDecoder().decode(T.self, from: data)
    }

    // MARK: - Run

    static func run(engine: NativeInferenceEngine, training: SoundTrainingService, store: SoundLibraryStore,
                    settings: SettingsViewModel, sync: SoundSync) async {
        guard isEnabled else { return }
        activeSync = sync
        let awake = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical], reason: "Sync check")
        defer { ProcessInfo.processInfo.endActivity(awake) }
        do {
            guard let role else {
                throw CheckError("--ui-sync-check needs one of \(Role.allCases.map(\.rawValue).joined(separator: ", "))")
            }
            say("role \(role.rawValue), policy \(policy == .everything ? "everything" : "active"), timeout \(Int(timeout)) s")
            say("library \(soundsRoot.path), sync state \(syncFolder.path)")
            if role != .survey { say("exchange \(try exchange.path)") }
            await reportAvailability(sync)
            switch role {
            case .make: try await make(engine: engine, training: training, store: store, settings: settings, sync: sync)
            case .makePlain: try await makePlain(store: store, sync: sync)
            case .receive: try await receive(engine: engine, store: store, settings: settings, sync: sync)
            case .confirm: try await confirm(store: store, sync: sync)
            case .watch: try await watch(store: store, sync: sync)
            case .rename: try await rename(store: store, sync: sync)
            case .delete: try await delete(store: store, sync: sync)
            case .gone: try await gone(store: store, sync: sync)
            case .survey: try await survey(sync: sync)
            }
        } catch {
            failures.append(error.localizedDescription)
            say("FAIL error \(String(reflecting: error)): \(error.localizedDescription)")
        }
        let diagnostics = await sync.diagnostics()
        say("this launch: \(diagnostics.recordsSaved) records sent (\(diagnostics.filesUploaded) files, \(diagnostics.bytesUploaded) bytes), \(diagnostics.recordsDeleted) deleted, \(diagnostics.downloadsCompleted) downloads (\(diagnostics.bytesDownloaded) bytes)")
        for line in CloudKitSoundTransport.fetchLog.withLock({ $0 }) { say("fetch log: " + line) }
        say(failures.isEmpty ? "SYNC CHECK PASSED" : "SYNC CHECK FAILED: " + failures.joined(separator: " | "))
        sync.shutdown()
        try? await Task.sleep(for: .seconds(1))
        exit(failures.isEmpty ? 0 : 1)
    }

    private static func reportAvailability(_ sync: SoundSync) async {
        let container = CloudKitSoundTransport.containerIdentifier
        let entitlements = CloudEntitlement.current()
        let keys = entitlements.keys.filter { $0.contains("icloud") || $0.contains("aps-environment") || $0.contains("app-sandbox") }.sorted()
        for key in keys { say("entitlement \(key) = \(entitlements[key].map { "\($0)" } ?? "-")") }
        expect(CloudEntitlement.hasCloudKit(container: container), "this build is entitled to CloudKit container \(container)")
        expect(sync.isAvailableInThisBuild, "sync uses the real CloudKit transport in this session")
        guard sync.isAvailableInThisBuild else { blocked = CheckError("iCloud isn't available in this build"); return }
        let ck = CKContainer(identifier: container)
        do {
            let status = try await ck.accountStatus()
            let names: [CKAccountStatus: String] = [.available: "available", .noAccount: "no account", .restricted: "restricted",
                                                    .couldNotDetermine: "could not determine", .temporarilyUnavailable: "temporarily unavailable"]
            expect(status == .available, "iCloud account status: \(names[status] ?? "\(status.rawValue)")")
            if status == .available {
                let user = try await ck.userRecordID()
                say("account \(CloudKitSoundTransport.hash(user.recordName)) (hash of the user record name)")
            }
        } catch {
            let nsError = error as NSError
            expect(false, "iCloud account status: \(nsError.domain) \(nsError.code) \(nsError.localizedDescription)")
        }
    }

    /// Set when a role can't go on at all; `run` reports it.
    private static var blocked: CheckError?

    private static func begin(_ sync: SoundSync) throws {
        if let blocked = blocked { throw blocked }
        sync.start()
        NSApplication.shared.registerForRemoteNotifications()
    }

    // MARK: - Waiting

    /// Wait for `condition`, refreshing every 15 s unless `refresh` is false. On timeout, print everything that
    /// explains why and throw (or, with `quiet`, return nil).
    @discardableResult
    private static func wait(_ what: String, sync: SoundSync, refresh: Bool = true, quiet: Bool = false,
                             timeout limit: TimeInterval? = nil, _ condition: () async throws -> Bool) async throws -> TimeInterval? {
        let began = Date()
        var lastRefresh = Date()
        let limit = limit ?? timeout
        say("waiting for \(what)")
        while true {
            if try await condition() {
                let seconds = Date().timeIntervalSince(began)
                say(String(format: "ok   %@ (%.1f s)", what, seconds))
                return seconds
            }
            if Date().timeIntervalSince(began) > limit {
                await dump(sync)
                if quiet { return nil }
                throw CheckError("timed out after \(Int(limit)) s waiting for \(what)")
            }
            if refresh, Date().timeIntervalSince(lastRefresh) > 15 {
                sync.refresh()
                lastRefresh = Date()
            }
            try await Task.sleep(for: .milliseconds(500))
        }
    }

    private static func dump(_ sync: SoundSync) async {
        say("status \(sync.status)")
        for (id, state) in sync.sounds.sorted(by: { $0.key.uuidString < $1.key.uuidString }) { say("sound \(id) \(state)") }
        for (id, state) in sync.items.sorted(by: { $0.key.uuidString < $1.key.uuidString }) { say("item \(id) \(state)") }
        let diagnostics = await sync.diagnostics()
        say("engine \(diagnostics)")
        say("last CloudKit error: \(CloudKitSoundTransport.lastRawError.withLock { $0 } ?? "none")")
        for line in CloudKitSoundTransport.fetchLog.withLock({ $0 }) { say("fetch log: " + line) }
    }

    /// The first sync of this launch has finished, whatever it found.
    private static func firstSync(_ sync: SoundSync, refresh: Bool = true) async throws {
        try await wait("the first sync of this launch", sync: sync, refresh: refresh) {
            switch sync.status {
            case .upToDate: true
            case .unavailable(let reason): throw CheckError("sync is unavailable: \(reason)")
            default: false
            }
        }
    }

    /// Everything this device changed has been sent and confirmed.
    private static func allSent(_ sync: SoundSync) async -> Bool {
        guard case .upToDate = sync.status else { return false }
        let diagnostics = await sync.diagnostics()
        return diagnostics.pendingChanges == 0 && diagnostics.dirtyRecords == 0 && diagnostics.awaitingDelete == 0
            && diagnostics.unconfirmed == 0
    }

    private static func waitUntilSent(_ what: String, sync: SoundSync) async throws {
        sync.refresh()
        try await wait(what, sync: sync) { await allSent(sync) }
    }

    // MARK: - Files

    private static func fact(_ url: URL, id: UUID, name: String) throws -> FileFact {
        let size = Int64(try url.resourceValues(forKeys: [.fileSizeKey]).fileSize ?? -1)
        return FileFact(id: id, name: name, sha256: try SoundLibraryStore.sha256(of: url), size: size)
    }

    private static func render(_ label: String, engine: NativeInferenceEngine, parameters: GenerationParameters,
                               sound: SoundSelection?, into folder: URL) async throws -> URL {
        try engine.selectSound(sound)
        say("PHASE render-start \(label)")
        let began = Date()
        var output: URL?
        for try await event in engine.generate(request: parameters, outputDirectory: folder, format: .uncompressed) {
            if case .completed(let url) = event { output = url }
        }
        guard let output else { throw CheckError("\(label) produced no audio") }
        await engine.drainPreview()
        say("PHASE render-end \(label) \(String(format: "%.1f", Date().timeIntervalSince(began))) s → \(output.lastPathComponent)")
        try engine.selectSound(nil)
        return output
    }

    private static func prepareFast(engine: NativeInferenceEngine, settings: SettingsViewModel) async throws {
        settings.lowMemoryMode = false
        guard settings.selectModel(.turbo, engine: engine) else { throw CheckError("couldn’t select Fast") }
        await engine.checkStatus()
        say("model turbo (Fast) at \(engine.activeModelDirectory.path), state \(engine.modelState)")
        expect(engine.canRenderSound(on: .turbo), "the Fast model and its Core AI pack are installed")
    }

    // MARK: - make

    private static func make(engine: NativeInferenceEngine, training: SoundTrainingService, store: SoundLibraryStore,
                             settings: SettingsViewModel, sync: SoundSync) async throws {
        try begin(sync)
        let steps = value(after: "--ui-sound-check-steps").flatMap(Int.init) ?? 6
        let seconds = value(after: "--ui-sound-check-seconds").flatMap(Double.init) ?? 15
        try await prepareFast(engine: engine, settings: settings)

        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd HH.mm.ss"
        let stamp = formatter.string(from: Date())
        let work = try TemporaryWork.folder("sync-check")
        let clips = try [("Bright plucked arpeggio", 220.0), ("Low warm pad", 110.0), ("Glassy bell melody", 440.0)]
            .enumerated().map { index, item in
                (try SoundCheck.writeRecording(to: work.appending(path: "recording-\(index + 1).wav"), root: item.1, seed: index), item.0)
            }
        var sound = try await store.create(name: "Sync check \(stamp)")
        let issues = try await store.addClips(clips.map(\.0), to: sound.id)
        expect(issues.isEmpty, "three recordings added to “\(sound.name)” \(issues)")
        sound = try await store.project(sound.id)
        for (clip, caption) in zip(sound.clips, clips.map(\.1)) {
            try await store.edit(clip.id, in: sound.id, caption: caption, role: .training)
        }
        sound = try await store.project(sound.id)
        let request = SoundTrainingService.Request(
            projectID: sound.id, soundName: sound.name,
            clips: sound.trainingClips.map { SoundTrainingClip(url: store.clipURL($0, in: sound.id), caption: $0.caption,
                                                                excerptStart: $0.trainingStart) },
            clipRecords: sound.trainingClips.map { .init(id: $0.id, name: $0.originalName, caption: $0.caption) },
            outputDirectory: store.adapterDirectory(sound.id), model: .turbo, steps: steps)
        say("PHASE tune-start \(steps) updates on Fast")
        let tuneStart = Date()
        training.start(request, store: store)
        while training.isBusy { try await Task.sleep(for: .milliseconds(100)) }
        say("PHASE tune-end \(String(format: "%.1f", Date().timeIntervalSince(tuneStart))) s: \(training.message)")
        guard let pressed = training.lastPressing?.version else { throw CheckError("no version was pressed: \(training.message)") }
        sound = try await store.project(sound.id)
        expect(sound.activeVersion(for: .turbo)?.id == pressed.id, "the new version is the sound's active Fast version")

        let renderSettings = RenderSettings(prompt: "Bright plucked arpeggio over a low warm pad", tags: ["ambient"],
                                            seconds: seconds, seed: 424_242, variance: 0.5, model: DiTVariant.turbo.rawValue)
        let selection = SoundSelection(project: sound, chosen: pressed.id) { store.versionURL($0, in: sound.id) }
        let take = try await render("maker", engine: engine, parameters: renderSettings.parameters, sound: selection, into: work)
        let renderFile = "made.wav"
        let copy = try exchange.appending(path: renderFile)
        try? FileManager.default.removeItem(at: copy)
        try FileManager.default.copyItem(at: take, to: copy)
        say("render settings: \(renderSettings.parameters.numSteps) steps, seed \(renderSettings.seed), \(seconds) s → \(copy.path)")

        // Sync on, and wait until iCloud has all of it.
        say("PHASE upload-start")
        let uploadStart = Date()
        sync.setEnabled(true)
        let items = sound.clips.map(\.id) + sound.versions.map(\.id)
        let id = sound.id
        try await wait("the sound, its \(sound.clips.count) recordings and its version in iCloud", sync: sync) {
            sync.sounds[id]?.inCloud == true && items.allSatisfy { sync.items[$0] == .inCloudAndHere }
        }
        try await waitUntilSent("every change sent", sync: sync)
        let uploadSeconds = Date().timeIntervalSince(uploadStart)
        let diagnostics = await sync.diagnostics()
        say(String(format: "PHASE upload-end %.1f s, %d records, %d files, %lld bytes", uploadSeconds,
                   diagnostics.recordsSaved, diagnostics.filesUploaded, diagnostics.bytesUploaded))
        expect(diagnostics.filesUploaded == items.count, "\(diagnostics.filesUploaded) files uploaded for \(items.count) items")

        let version = try fact(store.versionURL(pressed.id, in: id), id: pressed.id, name: pressed.name)
        let recordings = try sound.clips.map { try fact(store.clipURL($0, in: id), id: $0.id, name: $0.originalName) }
        try write(Made(soundID: id, soundName: sound.name, versionID: pressed.id, version: version, recordings: recordings,
                       render: renderSettings, renderFile: renderFile, uploadSeconds: uploadSeconds,
                       uploadBytes: diagnostics.bytesUploaded), "made.json")
        try? FileManager.default.removeItem(at: work)
    }

    // MARK: - receive

    @MainActor private final class ArrivalCount { var seen = 0 }

    private static func receive(engine: NativeInferenceEngine, store: SoundLibraryStore, settings: SettingsViewModel,
                                sync: SoundSync) async throws {
        try begin(sync)
        let made = try read(Made.self, "made.json")
        let id = made.soundID
        say("expecting “\(made.soundName)” \(id) with version \(made.versionID)")
        expect((try? await store.project(id)) == nil, "this home doesn't have the sound yet (use a fresh home)")

        // Watch the arrival the way the Sounds page does: animate it once, then consume it.
        let arrivals = ArrivalCount()
        let monitor = Task { @MainActor in
            while !Task.isCancelled {
                if sync.arrivals.contains(where: { $0.id == made.versionID }) {
                    arrivals.seen += 1
                    say("note the version's arrival was announced (\(arrivals.seen))")
                    sync.consumeArrival(made.versionID)
                }
                try? await Task.sleep(for: .milliseconds(100))
            }
        }
        defer { monitor.cancel() }

        say("PHASE download-start")
        let began = Date()
        sync.setEnabled(true)
        try await wait("the sound to arrive", sync: sync) {
            guard let project = try? await store.project(id) else { return false }
            return project.version(made.versionID) != nil && project.clips.count == made.recordings.count
        }
        let recordingIDs = made.recordings.map(\.id)
        switch policy {
        case .everything:
            try await wait("every file to download", sync: sync) {
                ([made.versionID] + recordingIDs).allSatisfy { sync.items[$0] == .inCloudAndHere }
            }
        case .activeVersions:
            try await wait("the active version to download by itself", sync: sync) { sync.items[made.versionID] == .inCloudAndHere }
            await sync.settle()
            try await Task.sleep(for: .seconds(5))
            await sync.settle()
            let project = try await store.project(id)
            for clip in project.clips {
                let here = FileManager.default.fileExists(atPath: store.clipURL(clip, in: id).path)
                let state = sync.items[clip.id]
                var inCloudOnly = false
                if case .inCloudOnly = state { inCloudOnly = true }
                expect(inCloudOnly && !here, "recording \(clip.originalName) stays in iCloud (\(state.map { "\($0)" } ?? "no state"))")
            }
            guard let first = project.clips.first else { throw CheckError("the sound has no recordings") }
            say("asking for recording \(first.originalName)")
            try await sync.download(first.id, in: id)
            try await wait("the requested recording to download", sync: sync) { sync.items[first.id] == .inCloudAndHere }
            let reports = await sync.diagnostics().progressReports[first.id] ?? 0
            if reports > 0 { say("ok   \(reports) progress callbacks for the requested recording") }
            else { note("no progress callbacks for the requested recording (a small file can arrive in one piece)") }
        }
        let downloadSeconds = Date().timeIntervalSince(began)
        let diagnostics = await sync.diagnostics()
        say(String(format: "PHASE download-end %.1f s, %d downloads, %lld bytes", downloadSeconds,
                   diagnostics.downloadsCompleted, diagnostics.bytesDownloaded))

        // Every downloaded file is the maker's, byte for byte.
        let project = try await store.project(id)
        let versionURL = store.versionURL(made.versionID, in: id)
        let version = try fact(versionURL, id: made.versionID, name: made.version.name)
        expect(version.sha256 == made.version.sha256 && version.size == made.version.size,
               "the version file matches the maker's (\(version.size) bytes, SHA-256 \(version.sha256.prefix(12))…)")
        for recording in made.recordings {
            guard let clip = project.clips.first(where: { $0.id == recording.id }) else {
                expect(false, "recording \(recording.name) is on the shelf")
                continue
            }
            let url = store.clipURL(clip, in: id)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            let here = try fact(url, id: recording.id, name: recording.name)
            expect(here.sha256 == recording.sha256 && here.size == recording.size,
                   "recording \(recording.name) matches the maker's (\(here.size) bytes)")
        }
        do {
            let reader = try SoundVersionArchive.validate(versionURL)
            expect(SoundAdapter.model(in: reader.metadata) == .turbo, "the version passes validation and is for Fast")
        } catch {
            expect(false, "the version passes validation: \(error.localizedDescription)")
        }
        expect(project.version(made.versionID)?.knownModel == .turbo, "the version's record says Fast")

        // The same render as the maker's.
        try await prepareFast(engine: engine, settings: settings)
        let work = try TemporaryWork.folder("sync-check")
        let selection = SoundSelection(project: project, chosen: made.versionID) { store.versionURL($0, in: id) }
        let take = try await render("receiver", engine: engine, parameters: made.render.parameters, sound: selection, into: work)
        let mine = try SoundCheck.samples(take)
        let theirs = try SoundCheck.samples(try exchange.appending(path: made.renderFile))
        let maxDifference = SoundCheck.maxDifference(mine, theirs)
        let rms = mine.count == theirs.count ? SoundCheck.rmsDifference(mine, theirs) : .infinity
        expect(mine.count == theirs.count && maxDifference <= 1e-4,
               "the render with the downloaded version matches the maker's (max difference \(maxDifference), RMS \(rms))")
        try? FileManager.default.removeItem(at: work)

        // Announced once, even after more syncs.
        sync.refresh()
        await sync.settle()
        try await Task.sleep(for: .seconds(2))
        expect(arrivals.seen == 1, "the version's arrival was announced exactly once (\(arrivals.seen))")

        // Edits to send back.
        let name = made.soundName + " renamed"
        guard let clip = project.clips.first else { throw CheckError("the sound has no recordings") }
        let caption = "Edited on the receiver"
        try await store.rename(id, to: name)
        try await store.edit(clip.id, in: id, caption: caption, role: clip.role)
        try await waitUntilSent("the rename and caption edit to be sent", sync: sync)
        try write(Received(soundID: id, name: name, clipID: clip.id, caption: caption,
                           policy: policy == .everything ? "everything" : "active"), "received.json")
    }

    // MARK: - confirm

    private static func confirm(store: SoundLibraryStore, sync: SoundSync) async throws {
        let made = try read(Made.self, "made.json")
        let received = try read(Received.self, "received.json")
        let id = made.soundID
        expect((try? await store.project(id)) != nil, "the maker's home still has the sound after the relaunch")
        expect(sync.isEnabled, "sync is still on from the earlier launch")
        try begin(sync)
        try await wait("the receiver's rename and caption edit", sync: sync) {
            guard let project = try? await store.project(id) else { return false }
            return project.name == received.name && project.clips.first { $0.id == received.clipID }?.caption == received.caption
        }
        try await waitUntilSent("this home to settle", sync: sync)
        let diagnostics = await sync.diagnostics()
        say("records sent this launch: \(diagnostics.recordsSaved) (\(diagnostics.filesUploaded) files)")
        expect(diagnostics.filesUploaded == 0, "no file was uploaded again (\(diagnostics.filesUploaded))")
        expect(diagnostics.downloadsCompleted == 0, "nothing was downloaded again (\(diagnostics.downloadsCompleted))")
        let project = try await store.project(id)
        let items = project.clips.map(\.id) + project.versions.map(\.id)
        expect(items.allSatisfy { sync.items[$0] == .inCloudAndHere }, "every recording and version is in iCloud and here")
        if project.versions.count < 2 {
            note("skipped the active-version change: the sound has one version, and training another isn't part of this role")
        }
        try write(Confirmed(soundID: id, name: project.name, caption: received.caption,
                            recordsSentThisLaunch: diagnostics.recordsSaved, filesUploadedThisLaunch: diagnostics.filesUploaded,
                            downloadsThisLaunch: diagnostics.downloadsCompleted), "confirmed.json")
    }

    // MARK: - make-plain

    private static func makePlain(store: SoundLibraryStore, sync: SoundSync) async throws {
        try begin(sync)
        let name = value(after: "--ui-sync-check-name") ?? "Sync check plain"
        let work = try TemporaryWork.folder("sync-check")
        let clips = try [220.0, 110.0, 440.0].enumerated().map { index, root in
            try SoundCheck.writeRecording(to: work.appending(path: "recording-\(index + 1).wav"), root: root, seed: index)
        }
        var sound = try await store.create(name: name)
        let issues = try await store.addClips(clips, to: sound.id)
        expect(issues.isEmpty, "three recordings added to “\(sound.name)” \(issues)")
        sound = try await store.project(sound.id)
        sync.setEnabled(true)
        let id = sound.id
        let items = sound.clips.map(\.id)
        try await wait("the sound and its \(items.count) recordings in iCloud", sync: sync) {
            sync.sounds[id]?.inCloud == true && items.allSatisfy { sync.items[$0] == .inCloudAndHere }
        }
        try await waitUntilSent("every change sent", sync: sync)
        try write(MadeSound(soundID: id, soundName: sound.name), "made.json")
    }

    // MARK: - watch

    private static func watch(store: SoundLibraryStore, sync: SoundSync) async throws {
        guard let expected = value(after: "--ui-sync-check-expect-name") else { throw CheckError("--ui-sync-check-expect-name <text> is required") }
        let made = try read(MadeSound.self, "made.json")
        let id = made.soundID
        try begin(sync)
        if !sync.isEnabled { sync.setEnabled(true) }
        try await firstSync(sync, refresh: false)
        for _ in 0..<20 where registration == nil { try await Task.sleep(for: .milliseconds(500)) }
        if registration == nil { note("no answer to the remote-notification registration within 10 s") }
        let current = (try? await store.project(id))?.name ?? "missing"
        say("watching “\(current)” for the name “\(expected)”, without refreshing; run the rename role now")
        let pushesBefore = pushes.count
        let began = Date()
        let arrived = try await wait("the name “\(expected)” to arrive by itself", sync: sync, refresh: false, quiet: true) {
            (try? await store.project(id))?.name == expected
        }
        let pushed = pushes.dropFirst(pushesBefore)
        if let arrived {
            if let first = pushed.first {
                say(String(format: "ok   delivered after %.1f s; %d push(es) reached the app, the first after %.1f s", arrived,
                           pushed.count, first.timeIntervalSince(began)))
            } else {
                note(String(format: "delivered after %.1f s, but no push reached the app delegate: CKSyncEngine fetched on its own", arrived))
            }
        } else {
            note("no push delivered the change within \(Int(timeout)) s (\(pushed.count) push(es) reached the app); refreshing once")
            sync.refresh()
            try await wait("the name “\(expected)” after a refresh", sync: sync) { (try? await store.project(id))?.name == expected }
        }
    }

    // MARK: - rename, delete, gone

    private static func rename(store: SoundLibraryStore, sync: SoundSync) async throws {
        guard let name = value(after: "--ui-sync-check-name") else { throw CheckError("--ui-sync-check-name <text> is required") }
        let made = try read(MadeSound.self, "made.json")
        try begin(sync)
        if !sync.isEnabled { sync.setEnabled(true) }
        try await firstSync(sync)
        try await store.rename(made.soundID, to: name)
        try await waitUntilSent("the rename to “\(name)” to be sent", sync: sync)
    }

    private static func delete(store: SoundLibraryStore, sync: SoundSync) async throws {
        let made = try read(MadeSound.self, "made.json")
        let id = made.soundID
        try begin(sync)
        if !sync.isEnabled { sync.setEnabled(true) }
        try await firstSync(sync)
        let before = await sync.diagnostics().onServer[id] ?? 0
        say("iCloud holds \(before) records of the sound, as this home knows")
        try await store.delete(id)
        sync.refresh()
        try await wait("the deletes to be sent and confirmed", sync: sync) {
            let diagnostics = await sync.diagnostics()
            return (diagnostics.onServer[id] ?? 0) == 0 && diagnostics.awaitingDelete == 0 && diagnostics.pendingChanges == 0
        }
        let diagnostics = await sync.diagnostics()
        expect(diagnostics.recordsDeleted >= before, "\(diagnostics.recordsDeleted) records deleted from iCloud (\(before) known)")
        expect((try? await store.project(id)) == nil, "the sound is gone from this home")
    }

    private static func gone(store: SoundLibraryStore, sync: SoundSync) async throws {
        let made = try read(MadeSound.self, "made.json")
        let id = made.soundID
        let others = try await store.list().projects.filter { $0.id != id }
        func signature(_ project: SoundProject) -> String {
            "\(project.name)|\(project.clips.map(\.id))|\(project.versions.map(\.id))"
        }
        let before = Dictionary(uniqueKeysWithValues: others.map { ($0.id, signature($0)) })
        say("this home has the sound: \((try? await store.project(id)) != nil); \(others.count) other sound(s)")
        try begin(sync)
        if !sync.isEnabled { sync.setEnabled(true) }
        let folder = store.directory(id)
        try await wait("the sound to leave the shelf and its files to be removed", sync: sync) {
            (try? await store.project(id)) == nil && !FileManager.default.fileExists(atPath: folder.path)
        }
        let after = try await store.list().projects
        let now = Dictionary(uniqueKeysWithValues: after.map { ($0.id, signature($0)) })
        expect(now == before, "no other sound was touched (\(before.count) before, \(now.count) after)")
        expect(sync.items.keys.allSatisfy { item in after.contains { $0.clips.contains { $0.id == item } || $0.version(item) != nil } },
               "no item state is left for the deleted sound")
    }

    // MARK: - survey

    private static func survey(sync: SoundSync) async throws {
        if let blocked = blocked { throw blocked }
        let transport = CloudKitSoundTransport()
        let found = try await transport.survey()
        say("zones: \(found.zones.sorted().joined(separator: ", "))")
        report(found.records)
        guard flagged("--ui-sync-check-purge") else { return }
        let checkSounds = Set(found.records.compactMap { record -> UUID? in
            guard record.type == SoundSyncRecordKind.sound.recordType, let name = record.soundName,
                  name.hasPrefix("Sync check") else { return nil }
            return record.sound
        })
        let targets = found.records.filter { record in record.sound.map(checkSounds.contains) ?? false }
        say("purging \(targets.count) records of \(checkSounds.count) “Sync check” sound(s); nothing else")
        let deleted = try await transport.deleteDirectly(targets)
        expect(deleted == targets.count, "deleted \(deleted) of \(targets.count) records")
        let after = try await transport.survey()
        report(after.records)
        expect(!after.records.contains { $0.sound.map(checkSounds.contains) ?? false }, "no “Sync check” record is left")
    }

    private static func report(_ records: [CloudKitSoundTransport.SurveyRecord]) {
        for record in records {
            let name = record.soundName.map { " “\($0)”" } ?? ""
            say("record \(record.zone) \(record.type) \(record.name) sound \(record.sound?.uuidString ?? "-")\(name) size \(record.size.map(String.init) ?? "-")")
        }
        let byType = Dictionary(grouping: records, by: \.type).mapValues(\.count)
        let bytes = records.filter { $0.zone == SoundSyncZone.files.rawValue }.compactMap(\.size).reduce(0, +)
        say("totals: \(records.count) records \(byType.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")); \(bytes) asset bytes")
    }
}

#endif
