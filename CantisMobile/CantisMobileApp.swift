import SwiftUI

@main
struct CantisMobileApp: App {
    @State private var studio: MobileStudio
    @State private var intelligence: MobileIntelligence
    @State private var player: MobilePlayer
    @State private var mix: MobileMixStudio
    @State private var installer = MobilePackInstaller()
    @State private var storage = StorageCenter(locations: MobileStorageLocations.standard, defaults: .standard)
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
        audio = MobileAudioSession(player: player, mix: mix)
    }

    var body: some Scene {
        WindowGroup {
            MobileWorkspace(studio: studio, player: player, mix: mix, installer: installer)
                .environment(intelligence)
                .environment(storage)
                .preferredColorScheme(.dark)
                .task { await intelligence.prepare() }
                .onAppear {
                    studio.open()
                    // Unfinished work from earlier sessions goes, and caches keep within their limit.
                    storage.maintainAtLaunch()
                    let rendering = studio
                    storage.workInProgress = { rendering.active != nil }
                    let store = studio.libraryStore
                    Task { await store.sweepDiscardedTakes(in: RenderMeasurement.renders) }
                    let studio = studio
                    player.describe = { url in
                        guard let take = studio.history.first(where: { $0.audio == url }) else {
                            return (url.deletingPathExtension().lastPathComponent, [])
                        }
                        return (take.libraryTitle, take.libraryTags)
                    }
                    player.cover = { url in studio.history.first(where: { $0.audio == url })?.coverURL }
                    // A take's audio is a file named `track`; its lane takes the take's title instead.
                    mix.describe = { url in studio.history.first { $0.audio == url }?.libraryTitle }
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
                        audio.enterForeground()
                        // Apple Intelligence may have been turned on, or finished preparing, meanwhile.
                        Task { await intelligence.prepare() }
                    }
                    if next == .background {
                        // A render cannot continue in the background. A playing take or mix keeps going on the
                        // Lock Screen, and one a call paused stays there to resume. Anything the musician paused
                        // is released so Now Playing does not show stale controls.
                        studio.cancelForBackground()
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
    }
}
