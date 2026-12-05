import AppKit
import SwiftData
import SwiftUI

/// Ensures the SPM-built executable is promoted to a regular GUI application
/// so macOS gives it a menu bar, Dock icon, and keyboard focus.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    var onTerminate: (() -> Void)?

    func applicationWillFinishLaunching(_ notification: Notification) {
        applyApplicationIcon()
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.regular)
        applyApplicationIcon()
        if !CantisApp.isLayoutAudit { NSApplication.shared.activate(ignoringOtherApps: true) }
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
    @State private var engine: NativeInferenceEngine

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
        let editor = MusicEditorViewModel(store: MixSessionStore(root: mixRoot))
        let player = PlayerViewModel()
        let sidebar = SidebarViewModel()
        editor.willPlay = { [weak player] in player?.yieldPlayback() }
        player.willPlay = { [weak editor] in editor?.yieldPlayback() }
        sidebar.hasLibraryActivity = { [weak player] in
            player?.hasActivePlayback == true || player?.exportingTrack != nil
        }
        _editor = State(initialValue: editor)
        _playerViewModel = State(initialValue: player)
        _sidebarViewModel = State(initialValue: sidebar)
        _soundTraining = State(initialValue: SoundTrainingService(engine: engine))
        if let demo = Self.demoSoundsRoot {
            soundLibrary = SoundLibraryStore(root: demo)
            sidebar.selectedSection = .soundLibrary
        } else {
            soundLibrary = Self.usesTemporaryStorage ? SoundLibraryStore(root: Self.temporaryFolder("Sounds")) : SoundLibraryStore()
        }
        _recordings = State(initialValue: RecordingLibraryViewModel(store: Self.usesTemporaryStorage
            ? RecordingLibraryStore(root: Self.temporaryFolder("Recordings"))
            : RecordingLibraryStore()))
        _engine = State(initialValue: engine)
        let draft = GenerationViewModel(engine: engine)
        _settingsViewModel = State(initialValue: settings)
        _generationViewModel = State(initialValue: draft)

        do {
            let container = try ModelContainer(
                for: GeneratedTrack.self,
                Preset.self,
                Tag.self,
                configurations: ModelConfiguration(isStoredInMemoryOnly: Self.usesTemporaryStorage)
            )
            editor.trackTitle = { HistoryService(context: container.mainContext).track(forAudioAt: $0)?.title }
            modelContainer = container
            modelContainerError = nil
        } catch {
            modelContainer = nil
            modelContainerError = error
            AppLogger.shared.error("Failed to initialize SwiftData container: \(error)", category: .app)
        }

        AppLogger.shared.info("Cantis launched", category: .app)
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
    static var usesTemporaryStorage: Bool { isLayoutAudit || isSoundDemo || isRenderCheck }

    /// `--ui-render-check` (Debug only): a real-model render in an isolated home. See `RenderCheck`.
    nonisolated static var isRenderCheck: Bool {
        #if DEBUG
        RenderCheck.isEnabled
        #else
        false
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

    /// `--ui-demo-sounds` (Debug only) seeds a temporary sound library. See `DemoSounds`.
    static var isSoundDemo: Bool {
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

    var body: some Scene {
        WindowGroup(id: Self.studioWindowID) {
            if let modelContainer {
                ContentView(soundLibrary: soundLibrary)
                    .frame(minWidth: AppConstants.minimumWindowWidth, minHeight: AppConstants.minimumWindowHeight)
                    .environment(sidebarViewModel)
                    .environment(generationViewModel)
                    .environment(historyViewModel)
                    .environment(recordings)
                    .environment(playerViewModel)
                    .environment(editor)
                    .environment(settingsViewModel)
                    .environment(engine)
                    .environment(soundTraining)
                    .environment(\.soundLibrary, soundLibrary)
                    .defaultAppStorage(Self.usesTemporaryStorage ? Self.demoDefaults : .standard)
                    .studioDemoEnvironment()
                    .studioDemoWindowGuard()
                    .modelContainer(modelContainer)
                    .onAppear {
                        appDelegate.onTerminate = {
                            soundTraining.cancel()
                            editor.stopPlayback()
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

        #if DEBUG
        // `--ui-layout-audit --ui-intelligence-preview`: a temporary window for the Apple Intelligence pieces.
        Window("Apple Intelligence Preview", id: IntelligencePreview.windowID) {
            IntelligencePreview()
                .studioDemoEnvironment()
                .studioDemoWindowGuard()
        }
        .defaultSize(width: 1000, height: 860)
        .defaultLaunchBehavior(IntelligencePreview.isEnabled ? .presented : .suppressed)
        #endif

        Settings {
            SettingsView()
                .environment(settingsViewModel)
                .environment(engine)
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
