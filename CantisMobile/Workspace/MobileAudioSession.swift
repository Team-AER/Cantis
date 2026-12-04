import AVFAudio
import Foundation
import Observation

/// What leaving the foreground does to each transport. A playing take or mix carries on, so the Lock Screen
/// and Control Centre keep its title, artwork and scrubber. A paused or merely loaded one is released so it
/// leaves no stale controls behind.
struct MobileBackgroundPlan: Equatable {
    let stopsTake: Bool
    let stopsMix: Bool

    init(takePlaying: Bool, mixPlaying: Bool) {
        stopsTake = !takePlaying
        stopsMix = !mixPlaying
    }

    /// Nothing will be audible, so the audio session is handed back to other apps.
    var deactivatesSession: Bool { stopsTake && stopsMix }
}

/// Keeps the shared `.playback` session in step with the take player and the mix transport: interruptions
/// such as a call pause both and publish the paused state, and once neither is audible in the background
/// the session is deactivated so other apps' audio can resume.
@MainActor
final class MobileAudioSession {
    private let player: MobilePlayer
    private let mix: MobileMixStudio
    private var observers: [NSObjectProtocol] = []
    private var inBackground = false

    init(player: MobilePlayer, mix: MobileMixStudio) {
        self.player = player
        self.mix = mix
        let center = NotificationCenter.default
        let session = AVAudioSession.sharedInstance()
        // A call or another app took the session. When Cantis deactivates it itself nothing is playing, so pausing
        // then is harmless. Playback does not resume on its own afterwards.
        observers.append(center.addObserver(forName: AVAudioSession.didBecomeInactiveNotification, object: session,
                                            queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.pauseAll() }
        })
        // Unplugged headphones or a disconnected speaker must not move playback to the built-in speaker.
        observers.append(center.addObserver(forName: AVAudioSession.routeChangeNotification, object: session,
                                            queue: .main) { [weak self] note in
            let raw = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
            guard raw.flatMap(AVAudioSession.RouteChangeReason.init) == .oldDeviceUnavailable else { return }
            MainActor.assumeIsolated { self?.pauseAll() }
        })
        observeTransports()
    }

    isolated deinit {
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
    }

    func enterBackground() {
        let plan = MobileBackgroundPlan(takePlaying: player.isPlaying, mixPlaying: mix.isPlaying)
        if plan.stopsTake { player.stop() }
        if plan.stopsMix { mix.stop() }
        inBackground = true
        if plan.deactivatesSession { deactivate() }
    }

    func enterForeground() {
        inBackground = false
    }

    private func pauseAll() {
        player.pause()
        mix.pause()
    }

    /// Playback that finishes or pauses while the app is in the background gives the session back.
    private func observeTransports() {
        withObservationTracking {
            _ = player.isPlaying
            _ = mix.isPlaying
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                guard let self else { return }
                if inBackground, !player.isPlaying, !mix.isPlaying { deactivate() }
                observeTransports()
            }
        }
    }

    private func deactivate() {
        // Fails harmlessly if the session is already inactive or another object still holds running I/O.
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
}
