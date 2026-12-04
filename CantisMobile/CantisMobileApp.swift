import SwiftUI

@main
struct CantisMobileApp: App {
    @State private var studio = MobileStudio()
    @State private var player = MobilePlayer()
    @State private var mix = MobileMixStudio()
    @State private var installer = MobilePackInstaller()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            MobileWorkspace(studio: studio, player: player, mix: mix, installer: installer)
                .preferredColorScheme(.dark)
                .onAppear { studio.open() }
                .onChange(of: phase) { _, next in
                    if next == .active { studio.refreshModel() }
                    if next == .background {
                        studio.cancelForBackground()
                        player.stop()
                        mix.stop()
                    }
                }
                .onChange(of: studio.active?.id) { _, id in
                    if id != nil {
                        player.stop()
                        mix.stop()
                    }
                }
                .onChange(of: mix.isPlaying) { _, playing in
                    if playing { player.stop() }
                }
                .onChange(of: player.isPlaying) { _, playing in
                    if playing { mix.stop() }
                }
        }
    }
}
