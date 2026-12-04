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
    @State private var engine: NativeInferenceEngine

    private let modelContainer: ModelContainer?
    private let modelContainerError: Error?

    init() {
        ErrorMonitoring.start()
        let settings = Self.isSoundDemo ? SettingsViewModel(defaults: Self.demoDefaults) : SettingsViewModel()
        let engine = NativeInferenceEngine(settings: settings)
        let mixRoot = Self.isLayoutAudit
            ? FileManager.default.temporaryDirectory.appending(path: "Cantis-Mix-Audit-\(UUID())")
            : nil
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
            soundLibrary = Self.isLayoutAudit
                ? SoundLibraryStore(root: FileManager.default.temporaryDirectory.appendingPathComponent("Cantis-Audit-\(UUID())"))
                : SoundLibraryStore()
        }
        _engine = State(initialValue: engine)
        let draft = GenerationViewModel(engine: engine)
        _settingsViewModel = State(initialValue: settings)
        _generationViewModel = State(initialValue: draft)

        do {
            modelContainer = try ModelContainer(
                for: GeneratedTrack.self,
                Preset.self,
                Tag.self,
                configurations: ModelConfiguration(isStoredInMemoryOnly: Self.isLayoutAudit || Self.isSoundDemo)
            )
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

    static var isLayoutAudit: Bool {
        #if DEBUG
        ProcessInfo.processInfo.arguments.contains("--ui-layout-audit")
        #else
        false
        #endif
    }

    /// `--ui-demo-sounds` (Debug only) seeds a temporary sound library. See `DemoSounds`.
    static var isSoundDemo: Bool {
        #if DEBUG
        DemoSounds.isEnabled
        #else
        false
        #endif
    }

    private static var demoDefaults: UserDefaults {
        #if DEBUG
        DemoSounds.defaults
        #else
        .standard
        #endif
    }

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
                    .environment(playerViewModel)
                    .environment(editor)
                    .environment(settingsViewModel)
                    .environment(engine)
                    .environment(soundTraining)
                    .environment(\.soundLibrary, soundLibrary)
                    .modelContainer(modelContainer)
                    .onAppear {
                        appDelegate.onTerminate = {
                            soundTraining.cancel()
                            editor.stopPlayback()
                            playerViewModel.playerService.shutdown()
                            engine.shutdown()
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

        Settings {
            SettingsView()
                .environment(settingsViewModel)
                .environment(engine)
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
