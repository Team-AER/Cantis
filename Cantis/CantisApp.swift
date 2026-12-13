import AppKit
import SwiftData
import SwiftUI

/// Ensures the SPM-built executable is promoted to a regular GUI application
/// so macOS gives it a menu bar, Dock icon, and keyboard focus.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    var onTerminate: (() -> Void)?
    /// Work that must finish before Cantis quits, such as keeping a recording in Library, and whether there is any.
    /// Quitting waits for it, so the quit-time sweep of scratch folders (`onTerminate`) never removes it.
    var finishBeforeQuit: (needed: () -> Bool, run: () async -> Void)?
    /// Sound sync, told when Cantis comes forward and when iCloud pushes a change from another device.
    var soundSync: SoundSync?
    private var finishingBeforeQuit = false

    func applicationWillFinishLaunching(_ notification: Notification) {
        applyApplicationIcon()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.regular)
        applyApplicationIcon()
        if !CantisApp.isLayoutAudit { NSApplication.shared.activate(ignoringOtherApps: true) }
        #if DEBUG
        openStudioWindowForAudit()
        #endif
    }

    func applicationDidBecomeActive(_ notification: Notification) {
        #if DEBUG
        // The sync check's watch role measures what arrives by itself.
        if SoundSyncCheck.suppressesRefresh { return }
        #endif
        soundSync?.refreshIfStale()
    }

    #if DEBUG
    func application(_ application: NSApplication, didRegisterForRemoteNotificationsWithDeviceToken deviceToken: Data) {
        SoundSyncCheck.noteRegistration(.success(deviceToken))
    }

    func application(_ application: NSApplication, didFailToRegisterForRemoteNotificationsWithError error: Error) {
        SoundSyncCheck.noteRegistration(.failure(error))
    }
    #endif

    func application(_ application: NSApplication, didReceiveRemoteNotification userInfo: [String: Any]) {
        #if DEBUG
        SoundSyncCheck.notePush()
        #endif
        // On the Mac `CKSyncEngine` doesn't sync by itself (see `CloudKitSoundTransport`), so this is what brings in
        // another device's change. Fetch only: what this Mac has to send goes on the transport's scheduled send.
        var target = soundSync
        #if DEBUG
        if target == nil { target = SoundSyncCheck.activeSync }
        #endif
        guard let target else { return }
        Task { _ = await target.fetchForPush() }
    }

    #if DEBUG
    /// The layout audit never activates the app, so it never takes the musician's focus. On macOS 27 a launch that
    /// isn't activated restores no state and opens no untitled window, so the studio window is opened here as AppKit
    /// would on an ordinary launch, behind whatever the musician is using.
    private func openStudioWindowForAudit() {
        guard CantisApp.isLayoutAudit else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 1) {
            let app = NSApplication.shared
            guard !app.windows.contains(where: { $0.isVisible && $0.canBecomeMain }) else { return }
            _ = app.delegate?.applicationOpenUntitledFile?(app)
            app.windows.first { $0.canBecomeMain }?.orderBack(nil)
        }
    }
    #endif

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let finish = finishBeforeQuit, finish.needed() else { return .terminateNow }
        // A second quit while the first is still waiting leaves the first to answer.
        guard !finishingBeforeQuit else { return .terminateCancel }
        finishingBeforeQuit = true
        Task { @MainActor in
            await finish.run()
            finishingBeforeQuit = false
            sender.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    func applicationWillTerminate(_ notification: Notification) {
        onTerminate?()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    private func applyApplicationIcon() {
        let iconURLs = [
            Bundle.main.url(forResource: "AppIcon", withExtension: "icns"),
            Bundle.main.url(forResource: "AppIconSource", withExtension: "png")
        ].compactMap(\.self)

        guard let icon = iconURLs.lazy.compactMap({ NSImage(contentsOf: $0) }).first else {
            return
        }

        NSApplication.shared.applicationIconImage = icon
        NSApplication.shared.dockTile.display()
    }
}

@main
struct CantisApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) var appDelegate

    @State private var sidebarViewModel: SidebarViewModel
    @State private var generationViewModel: GenerationViewModel
    @State private var historyViewModel = HistoryViewModel()
    @State private var playerViewModel: PlayerViewModel
    @State private var editor: MusicEditorViewModel
    @State private var settingsViewModel: SettingsViewModel
    @State private var soundTraining: SoundTrainingService
    private let soundLibrary: SoundLibraryStore
    @State private var recordings: RecordingLibraryViewModel
    @State private var recordRoom: RecordRoomViewModel
    @State private var engine: NativeInferenceEngine
    @State private var intelligence = StudioIntelligence()
    @State private var storage: StorageCenter
    @State private var soundSync: SoundSync

    private let modelContainer: ModelContainer?
    private let modelContainerError: Error?

    init() {
        #if DEBUG
        RenderCheck.refuseUnlessIsolated()
        #endif
        ErrorMonitoring.start()
        // Debug sessions keep settings and `@AppStorage` apart from the musician's preferences.
        let settings = Self.usesTemporaryStorage ? SettingsViewModel(defaults: Self.demoDefaults) : SettingsViewModel()
        // A debug session that must leave the real library alone gets temporary stores. Add any new
        // store created here to the same `usesTemporaryStorage` choice.
        // The render check loads the real engine from its isolated home's Models folder.
        let engine = Self.usesTemporaryStorage && !Self.isRenderCheck
            ? NativeInferenceEngine(settings: settings, modelDirectory: Self.temporaryFolder("Models"))
            : NativeInferenceEngine(settings: settings)
        let mixRoot = Self.usesTemporaryStorage ? Self.temporaryFolder("Mix") : nil
        let recordingsRoot = Self.usesTemporaryStorage ? Self.temporaryFolder("Recordings") : nil
        let editor = MusicEditorViewModel(store: MixSessionStore(root: mixRoot))
        let player = PlayerViewModel()
        let sidebar = SidebarViewModel()
        sidebar.hasLibraryActivity = { [weak player] in
            player?.hasActivePlayback == true || player?.exportingTrack != nil
        }
        _editor = State(initialValue: editor)
        _playerViewModel = State(initialValue: player)
        _sidebarViewModel = State(initialValue: sidebar)
        let training = SoundTrainingService(engine: engine)
        _soundTraining = State(initialValue: training)
        let sounds: SoundLibraryStore
        if let demo = Self.demoSoundsRoot {
            sounds = SoundLibraryStore(root: demo)
            sidebar.selectedSection = .soundLibrary
        } else {
            sounds = Self.usesTemporaryStorage ? SoundLibraryStore(root: Self.syncCheckSounds ?? Self.temporaryFolder("Sounds")) : SoundLibraryStore()
        }
        soundLibrary = sounds
        // Sounds sync through the musician's private iCloud when they turn it on. Debug sessions with temporary
        // stores never reach iCloud.
        var sync = Self.usesTemporaryStorage
            ? SoundSync(store: sounds, folder: Self.temporaryFolder("Sync"), policy: .everything, defaults: Self.demoDefaults, makeTransport: nil)
            : SoundSync.standard(store: sounds)
        #if DEBUG
        // `--ui-demo-sync`: the sound demo syncs with an in-memory stand-in for iCloud. See `DemoSync`.
        if let demo = DemoSync.makeSync(store: sounds, folder: Self.temporaryFolder("Sync"), defaults: Self.demoDefaults) { sync = demo }
        // `--ui-render-check --ui-sync-check`: the real iCloud sync over the isolated home's lasting library.
        if let check = SoundSyncCheck.makeSync(store: sounds) { sync = check }
        #endif
        _soundSync = State(initialValue: sync)
        let recordingLibrary = RecordingLibraryViewModel(store: recordingsRoot
            .map { RecordingLibraryStore(root: $0) } ?? RecordingLibraryStore())
        _recordings = State(initialValue: recordingLibrary)
        // Record keeps its own draft, so its brief never replaces Compose's.
        let room = RecordRoomViewModel(recorder: ClipRecorder(limit: AppConstants.macRecordingLimit,
                                                              minimum: AppConstants.recordingMinimum),
                                       draft: GenerationViewModel(engine: engine), recordings: recordingLibrary)
        // One thing plays at a time: Record, the library player or the mix.
        room.willPlay = { [weak player, weak editor] in
            player?.yieldPlayback()
            editor?.yieldPlayback()
        }
        editor.willPlay = { [weak player, weak room] in
            player?.yieldPlayback()
            room?.audition.yieldPlayback()
        }
        player.willPlay = { [weak editor, weak room] in
            editor?.yieldPlayback()
            room?.audition.yieldPlayback()
        }
        _recordRoom = State(initialValue: room)
        // Storage reads and cleans only the folders this session's stores use.
        let locations = Self.usesTemporaryStorage
            ? Self.temporaryLocations(mixes: mixRoot, recordings: recordingsRoot, sounds: sounds.root)
            : StorageLocations.standard
        let storageCenter = StorageCenter(locations: locations,
                                          defaults: Self.usesTemporaryStorage ? Self.demoDefaults : .standard)
        _storage = State(initialValue: storageCenter)
        _engine = State(initialValue: engine)
        let draft = GenerationViewModel(engine: engine)
        _settingsViewModel = State(initialValue: settings)
        _generationViewModel = State(initialValue: draft)
        // Clean-up waits while a render or training writes files.
        storageCenter.workInProgress = { engine.isGenerating || draft.state.isBusy || room.isBusy || training.isBusy }

        do {
            let container = try ModelContainer(
                for: GeneratedTrack.self,
                Preset.self,
                Tag.self,
                // The Library stays on this Mac. Without `.none`, SwiftData mirrors to the first CloudKit container in the
                // entitlements (the one sound sync uses), and the store fails to load because its models aren't CloudKit-shaped.
                configurations: ModelConfiguration(isStoredInMemoryOnly: Self.usesTemporaryStorage, cloudKitDatabase: .none)
            )
            editor.trackTitle = { HistoryService(context: container.mainContext).track(forAudioAt: $0)?.title }
            let generated = locations.generated
            storageCenter.takeOrphans = {
                (try? await HistoryService(context: container.mainContext).orphans(in: generated)) ?? []
            }
            modelContainer = container
            modelContainerError = nil
        } catch {
            modelContainer = nil
            modelContainerError = error
            AppLogger.shared.error("Failed to initialize SwiftData container: \(error)", category: .app)
        }

        AppLogger.shared.info("Cantis launched", category: .app)
        #if DEBUG
        // `--ui-sound-check` tunes and renders with the session's own services, whether or not a window is on screen.
        if SoundCheck.model != nil {
            Task { await SoundCheck.run(engine: engine, training: training, store: sounds, settings: settings) }
        }
        // `--ui-sync-check <role>` proves Sounds sync against real iCloud, one role per launch. See `SoundSyncCheck`.
        if SoundSyncCheck.isEnabled {
            let check = sync
            Task { await SoundSyncCheck.run(engine: engine, training: training, store: sounds, settings: settings, sync: check) }
        }
        #endif
    }

    /// The studio window's scene ID. AppKit names its windows with this prefix.
    static let studioWindowID = "studio"

    nonisolated static var isLayoutAudit: Bool {
        #if DEBUG
        ProcessInfo.processInfo.arguments.contains("--ui-layout-audit")
        #else
        false
        #endif
    }

    /// Debug sessions that keep every store, the track library and launch-time maintenance away from
    /// the musician's real files: the layout audit, the sound demo and the render check.
    nonisolated static var usesTemporaryStorage: Bool { isLayoutAudit || isSoundDemo || isRenderCheck }

    /// `--ui-render-check` (Debug only): a real-model render in an isolated home. See `RenderCheck`.
    nonisolated static var isRenderCheck: Bool {
        #if DEBUG
        RenderCheck.isEnabled
        #else
        false
        #endif
    }

    /// The sync check's sound library, which lasts between launches of its isolated home; nil otherwise.
    private static var syncCheckSounds: URL? {
        #if DEBUG
        SoundSyncCheck.isEnabled ? SoundSyncCheck.soundsRoot : nil
        #else
        nil
        #endif
    }

    /// A fresh folder for one debug session's store.
    private static func temporaryFolder(_ name: String) -> URL {
        #if DEBUG
        // The render check keeps everything it writes inside its isolated home.
        if isRenderCheck { return RenderCheck.folder(name) }
        #endif
        // The demo's folders share its prefix, so quitting or the next demo launch removes them.
        return FileManager.default.temporaryDirectory.appending(path: "Cantis-\(isSoundDemo ? "Demo-Sounds" : "Audit")-\(name)-\(UUID())",
                                                                directoryHint: .isDirectory)
    }

    /// A debug session's storage folders: its own temporary stores, and empty temporary folders for the rest.
    private static func temporaryLocations(mixes: URL?, recordings: URL?, sounds: URL) -> StorageLocations {
        let base = temporaryFolder("Storage")
        func folder(_ name: String) -> URL {
            let url = base.appending(path: name, directoryHint: .isDirectory)
            try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            return url
        }
        #if DEBUG
        let musiciansTakes = (FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.temporaryDirectory)
            .appending(path: "\(AppConstants.appName)/\(AppConstants.generatedDirectoryName)", directoryHint: .isDirectory)
        let generated = sessionTakes(demoTakes: DemoRender.takes, musiciansTakes: musiciansTakes) { folder("Generated") }
        #else
        let generated = folder("Generated")
        #endif
        return StorageLocations(generated: generated, mixes: mixes ?? folder("Mixes"), recordings: recordings ?? folder("Recordings"),
                                sounds: sounds, models: folder("Models"), packs: folder("CoreAIPacks"), caches: folder("Caches"),
                                diagnostics: folder("Diagnostics"), temporary: folder("Temporary"))
    }

    /// The take folder a debug session's Storage settings measure and sweep. Remove leftovers offers every file
    /// there that the session's temporary, empty track library doesn't know, so this is the demo's own temporary
    /// takes folder, or an empty one: never the folder the musician's takes are in.
    nonisolated static func sessionTakes(demoTakes: URL, musiciansTakes: URL, empty: () -> URL) -> URL {
        demoTakes.standardizedFileURL.path == musiciansTakes.standardizedFileURL.path ? empty() : demoTakes
    }

    /// `--ui-demo-sounds` (Debug only) seeds a temporary sound library. See `DemoSounds`.
    nonisolated static var isSoundDemo: Bool {
        #if DEBUG
        DemoSounds.isEnabled
        #else
        false
        #endif
    }

    /// Settings and `@AppStorage` for a debug session, apart from the real ones. The layout audit and the
    /// render check name their suite by absolute path, which keeps its file in that folder rather than in the
    /// musician's Preferences.
    private static let demoDefaults: UserDefaults = {
        #if DEBUG
        if isSoundDemo { return DemoSounds.defaults }
        if isRenderCheck { return RenderCheck.defaults }
        let folder = FileManager.default.temporaryDirectory.appending(path: "Cantis-Audit-Preferences-\(UUID())",
                                                                      directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return UserDefaults(suiteName: folder.appending(path: "Cantis").path) ?? .standard
        #else
        .standard
        #endif
    }()

    /// The seeded demo library, or nil outside the demo.
    private static var demoSoundsRoot: URL? {
        #if DEBUG
        guard DemoSounds.isEnabled else { return nil }
        do { try DemoSounds.seed() }
        catch { AppLogger.shared.error("Couldn’t seed the demo sound library: \(error)", category: .app) }
        return DemoSounds.root
        #else
        nil
        #endif
    }

    private static var modelCredit: NSAttributedString {
        let credit = NSMutableAttributedString(string: "Flash model by ")
        credit.append(NSAttributedString(string: "ACE Music", attributes: [.link: FlashCheckpoint.website]))
        return credit
    }

    var body: some Scene {
        WindowGroup(id: Self.studioWindowID) {
            if let modelContainer {
                ContentView(soundLibrary: soundLibrary)
                    .frame(minWidth: AppConstants.minimumWindowWidth, minHeight: AppConstants.minimumWindowHeight)
                    .environment(sidebarViewModel)
                    .environment(generationViewModel)
                    .environment(historyViewModel)
                    .environment(recordings)
                    .environment(recordRoom)
                    .environment(playerViewModel)
                    .environment(editor)
                    .environment(settingsViewModel)
                    .environment(engine)
                    .environment(intelligence)
                    // Removing a take's cover runs its develop backwards.
                    .environment(\.coverRemoval, .undevelop)
                    .environment(soundTraining)
                    .environment(storage)
                    .environment(\.soundLibrary, soundLibrary)
                    .environment(soundSync)
                    .defaultAppStorage(Self.usesTemporaryStorage ? Self.demoDefaults : .standard)
                    .studioDemoEnvironment()
                    .studioDemoWindowGuard()
                    .modelContainer(modelContainer)
                    .onAppear {
                        storage.maintainAtLaunch()
                        soundSync.start()
                        appDelegate.soundSync = soundSync
                        // Only a build entitled to iCloud registers; CKSyncEngine then hears of other devices' changes.
                        if soundSync.isAvailableInThisBuild && !Self.usesTemporaryStorage {
                            NSApplication.shared.registerForRemoteNotifications()
                        }
                        #if DEBUG
                        Task {
                            await DemoSync.drive(soundSync, store: soundLibrary, engine: engine, settings: settingsViewModel,
                                                 sidebar: sidebarViewModel)
                        }
                        #endif
                        // A recording being made or kept is in Library before Cantis quits.
                        appDelegate.finishBeforeQuit = (needed: { recordRoom.needsToFinishBeforeQuit },
                                                        run: { await recordRoom.finishBeforeQuit() })
                        appDelegate.onTerminate = {
                            soundSync.shutdown()
                            storage.cleanUpAtQuit()
                            soundTraining.cancel()
                            editor.stopPlayback()
                            recordRoom.shutDown()
                            playerViewModel.playerService.shutdown()
                            engine.shutdown()
                            #if DEBUG
                            if Self.isSoundDemo { DemoSounds.cleanUp() }
                            #endif
                        }
                    }
            } else {
                StorageInitErrorView(error: modelContainerError)
                    .frame(minWidth: AppConstants.minimumWindowWidth, minHeight: AppConstants.minimumWindowHeight)
            }
        }
        .windowToolbarStyle(.unified(showsTitle: false))
        .windowBackgroundDragBehavior(.enabled)
        .defaultSize(width: 1280, height: 840)
        .commands {
            CommandGroup(replacing: .appInfo) {
                Button("About Cantis") {
                    NSApplication.shared.orderFrontStandardAboutPanel(options: [
                        NSApplication.AboutPanelOptionKey.credits: Self.modelCredit,
                        NSApplication.AboutPanelOptionKey.applicationName: AppConstants.appName,
                        NSApplication.AboutPanelOptionKey.applicationVersion: AppConstants.appVersion,
                    ])
                }
            }
            CommandGroup(replacing: .newItem) {}
            CommandGroup(after: .help) {
                Button("Welcome to Cantis…") { engine.isOnboarding = true }
                    .disabled(engine.isOnboarding)
            }
        }

        Settings {
            SettingsView()
                .environment(settingsViewModel)
                .environment(storage)
                .environment(soundSync)
                .environment(engine)
                .environment(intelligence)
                .defaultAppStorage(Self.usesTemporaryStorage ? Self.demoDefaults : .standard)
                .studioDemoEnvironment()
                .studioDemoWindowGuard()
        }
    }
}

private struct StorageInitErrorView: View {
    let error: Error?

    var body: some View {
        VStack(spacing: 16) {
            Image(systemName: "exclamationmark.triangle.fill")
                .font(.system(size: 48))
                .foregroundStyle(.orange)
            Text("Cantis can't start")
                .font(.title2.bold())
            Text("The on-disk library couldn't be opened. Quit Cantis and try again, or remove the app's container if the problem persists.")
                .multilineTextAlignment(.center)
                .foregroundStyle(.secondary)
                .frame(maxWidth: 480)
            if let error {
                Text(String(describing: error))
                    .font(.caption.monospaced())
                    .foregroundStyle(.tertiary)
                    .textSelection(.enabled)
                    .padding(.top, 8)
            }
            Button("Quit") { NSApp.terminate(nil) }
                .padding(.top, 8)
        }
        .padding(40)
    }
}
