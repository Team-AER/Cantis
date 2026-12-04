import AVFAudio
import Foundation
import Observation

/// What leaving the foreground does to each transport. A playing take or mix carries on, so the Lock Screen
/// and Control Centre keep its title, artwork and scrubber. One the system paused, for a call or a lost route,
/// keeps its paused entry so it can be resumed from the Lock Screen. Anything the musician paused or merely
/// loaded is released so it leaves no stale controls behind.
struct MobileBackgroundPlan: Equatable {
    let stopsTake: Bool
    let stopsMix: Bool
    /// Nothing will be audible, so the audio session is handed back to other apps.
    let deactivatesSession: Bool

    init(takePlaying: Bool, mixPlaying: Bool, takeInterrupted: Bool = false, mixInterrupted: Bool = false) {
        stopsTake = !takePlaying && !takeInterrupted
        stopsMix = !mixPlaying && !mixInterrupted
        deactivatesSession = !takePlaying && !mixPlaying
    }
}

/// The transports the system paused while they played. Each keeps its Lock Screen entry through the next trip to
/// the background, until something plays again or the musician comes back to the app; after that it is simply
/// paused, and leaving the app releases it like anything else that is not playing.
struct MobileInterruptions: Equatable {
    private(set) var take = false
    private(set) var mix = false

    mutating func interrupt(takePlaying: Bool, mixPlaying: Bool) {
        if takePlaying { take = true }
        if mixPlaying { mix = true }
    }

    mutating func clear() { self = Self() }

    func backgroundPlan(takePlaying: Bool, mixPlaying: Bool) -> MobileBackgroundPlan {
        MobileBackgroundPlan(takePlaying: takePlaying, mixPlaying: mixPlaying, takeInterrupted: take, mixInterrupted: mix)
    }
}

/// Keeps the shared `.playback` session in step with the take player and the mix transport: interruptions
/// such as a call pause both and publish the paused state, and once neither is audible in the background
/// the session is deactivated so other apps' audio can resume. Playback does not resume by itself.
@MainActor
final class MobileAudioSession {
    private let player: MobilePlayer
    private let mix: MobileMixStudio
    private var observers: [NSObjectProtocol] = []
    private var inBackground = false
    private var interruptions = MobileInterruptions()

    init(player: MobilePlayer, mix: MobileMixStudio) {
        self.player = player
        self.mix = mix
        let center = NotificationCenter.default
        let session = AVAudioSession.sharedInstance()
        // A call or another app took the session. Cantis's own deactivation is ignored.
        observers.append(center.addObserver(forName: AVAudioSession.didBecomeInactiveNotification, object: session,
                                            queue: .main) { [weak self] note in
            let context = note.userInfo?[AVAudioSession.deactivationContextKey] as? AVAudioSession.DeactivationContext
            guard context?.source != .app else { return }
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
        let plan = interruptions.backgroundPlan(takePlaying: player.isPlaying, mixPlaying: mix.isPlaying)
        if plan.stopsTake { player.stop() }
        if plan.stopsMix { mix.stop() }
        inBackground = true
        if plan.deactivatesSession { deactivate() }
    }

    func enterForeground() {
        inBackground = false
        interruptions.clear()
    }

    private func pauseAll() {
        interruptions.interrupt(takePlaying: player.isPlaying, mixPlaying: mix.isPlaying)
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
                if player.isPlaying || mix.isPlaying {
                    interruptions.clear()
                } else if inBackground {
                    deactivate()
                }
                observeTransports()
            }
        }
    }

    private func deactivate() {
        // Fails harmlessly if the session is already inactive or another object still holds running I/O.
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
}
