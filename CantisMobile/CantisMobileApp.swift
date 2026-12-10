import SwiftUI
import UIKit

/// Hears iCloud's pushes for sound sync. Everything else in the app runs through SwiftUI.
@MainActor
final class MobileAppDelegate: NSObject, UIApplicationDelegate {
    var soundSync: SoundSync?

    func application(_ application: UIApplication, didReceiveRemoteNotification userInfo: [AnyHashable: Any]) async -> UIBackgroundFetchResult {
        guard let soundSync, soundSync.isEnabled else { return .noData }
        // CKSyncEngine follows its own pushes; fetching here also covers a launch the push woke. Fetch only, within
        // the background time limit; files download when the app comes forward.
        switch await soundSync.fetchForPush() {
        case true?: return .newData
        case false?: return .noData
        case nil: return .failed
        }
    }
}

@main
struct CantisMobileApp: App {
    @UIApplicationDelegateAdaptor(MobileAppDelegate.self) private var appDelegate
    @State private var studio: MobileStudio
    @State private var intelligence: MobileIntelligence
    @State private var player: MobilePlayer
    @State private var mix: MobileMixStudio
    @State private var record: MobileRecordRoom
    @State private var installer = MobilePackInstaller()
    /// A Detailed or Fast model shared from a Mac, opened in Cantis through AirDrop, Files or the share sheet.
    @State private var handoff = MobileModelHandoff()
    @State private var storage = StorageCenter(locations: MobileStorageLocations.standard, defaults: .standard)
    /// Personal sounds, synced through the musician's private iCloud when they turn it on. The library itself is
    /// `soundSync.store`.
    @State private var soundSync: SoundSync
    /// The sound library as the pages see it, listed from `soundSync.store`.
    @State private var soundShelf: MobileSoundShelf
    private let audio: MobileAudioSession
    @Environment(\.scenePhase) private var phase

    init() {
        let studio = MobileStudio()
        _studio = State(initialValue: studio)
        _intelligence = State(initialValue: MobileIntelligence(studio: studio))
        let player = MobilePlayer()
        let mix = MobileMixStudio()
        _player = State(initialValue: player)
        _mix = State(initialValue: mix)
        let record = MobileRecordRoom(studio: studio, player: player)
        // Recording starts in silence: a playing take or mix stops first.
        record.silence = {
            player.stop()
            mix.stop()
        }
        record.isAudible = { player.isPlaying || mix.isPlaying }
        _record = State(initialValue: record)
        audio = MobileAudioSession(player: player, mix: mix)
        var sync = SoundSync.standard(store: SoundLibraryStore())
        #if DEBUG
        // `--ui-demo-sounds` (see `MobileSoundsDemo`): a temporary library synced with an in-memory iCloud.
        if let demo = MobileSoundsDemo.makeSync() { sync = demo }
        #endif
        _soundSync = State(initialValue: sync)
        _soundShelf = State(initialValue: MobileSoundShelf(sync: sync))
    }

    var body: some Scene {
        WindowGroup {
            MobileWorkspace(studio: studio, player: player, mix: mix, installer: installer, record: record)
                .environment(intelligence)
                .environment(storage)
                .environment(soundSync)
                .environment(soundShelf)
                .modifier(MobileModelHandoffReceiver(handoff: handoff, installer: installer, studio: studio))
                .preferredColorScheme(.dark)
                .task { await intelligence.prepare() }
                .onAppear {
                    studio.open()
                    soundSync.start()
                    appDelegate.soundSync = soundSync
                    // Only a build entitled to iCloud registers; CKSyncEngine then hears of other devices' changes.
                    if soundSync.isAvailableInThisBuild && !Self.demoSounds { UIApplication.shared.registerForRemoteNotifications() }
                    // Unfinished work from earlier sessions goes, and caches keep within their limit.
                    storage.maintainAtLaunch()
                    let rendering = studio
                    storage.workInProgress = { rendering.active != nil }
                    let store = studio.libraryStore
                    Task { await store.sweepDiscardedTakes(in: RenderMeasurement.renders) }
                    let studio = studio
                    let shelf = soundShelf
                    player.describe = { url in
                        guard let take = studio.history.first(where: { $0.audio == url }) else {
                            return (shelf.recordingTitle(at: url) ?? url.deletingPathExtension().lastPathComponent, [])
                        }
                        return (take.libraryTitle, take.libraryTags)
                    }
                    player.cover = { url in studio.history.first(where: { $0.audio == url })?.coverURL }
                    // A take's audio is a file named `track`; its lane takes the take's title instead.
                    mix.describe = { url in studio.history.first { $0.audio == url }?.libraryTitle ?? shelf.recordingTitle(at: url) }
                }
                // While Apple Intelligence is still downloading or readying Image Playground, its status is checked
                // again now and then, so the take pages and Models catch up without leaving Cantis.
                .task(id: intelligence.awaitsReadiness && phase == .active) {
                    guard phase == .active else { return }
                    await intelligence.followReadiness()
                }
                .onChange(of: phase) { _, next in
                    if next == .active {
                        studio.refreshModel()
                        soundSync.refreshIfStale()
                        audio.enterForeground()
                        // Apple Intelligence may have been turned on, or finished preparing, meanwhile.
                        Task { await intelligence.prepare() }
                    }
                    if next == .background {
                        // A render cannot continue in the background. A playing take or mix keeps going on the
                        // Lock Screen, and one a call paused stays there to resume. Anything the musician paused
                        // is released so Now Playing does not show stale controls.
                        studio.cancelForBackground()
                        // A recording stops and keeps what it has; the microphone closes.
                        record.enterBackground()
                        audio.enterBackground()
                    }
                }
                .onChange(of: studio.active?.id) { _, id in
                    if id != nil {
                        player.stop()
                        mix.stop()
                        // With "Make a cover for each new take" on, its cover is drawn while it renders.
                        if let take = studio.active { intelligence.renderStarted(take) }
                    }
                }
                .onChange(of: studio.latestResultID) { _, id in
                    if let id, let take = studio.history.first(where: { $0.id == id }) { intelligence.renderEnded(take) }
                }
                .onChange(of: mix.isPlaying) { _, playing in
                    if playing { player.stop() }
                }
                .onChange(of: player.isPlaying) { _, playing in
                    if playing { mix.stop() }
                }
                // A cover made for the playing take replaces its Lock Screen artwork.
                .onChange(of: studio.history.map(\.coverFileName)) { player.refreshNowPlaying() }
        }
        .commands { MobileWorkspaceCommands() }
        // Model downloads run in a background URLSession. The system wakes Cantis to hand over finished files.
        .backgroundTask(.urlSession(MobileModelDownloads.sessionIdentifier)) {
            await MobileModelDownloads.shared.handleBackgroundEvents()
        }
    }

    private static var demoSounds: Bool {
        #if DEBUG
        MobileSoundsDemo.isEnabled
        #else
        false
        #endif
    }
}
