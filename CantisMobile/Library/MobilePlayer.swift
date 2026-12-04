import AVFAudio
import Foundation
import Observation

@MainActor @Observable
final class MobilePlayer: NSObject, AVAudioPlayerDelegate {
    private(set) var url: URL?
    private(set) var isPlaying = false
    private(set) var currentTime: TimeInterval = 0
    private(set) var duration: TimeInterval = 0

    @ObservationIgnored private var audio: AVAudioPlayer?
    @ObservationIgnored private var clock: Task<Void, Never>?

    func toggle(_ url: URL) throws {
        let audio = try load(url)
        if audio.isPlaying {
            audio.pause()
            updateTime()
            stopClock()
            return
        }

        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback)
        try session.setActive(true)
        if currentTime >= duration { audio.currentTime = 0 }
        guard audio.play() else { throw PlaybackError.couldNotPlay }
        updateTime()
        isPlaying = true
        clock?.cancel()
        clock = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(for: .milliseconds(125)) } catch { return }
                guard self?.tick() == true else { return }
            }
        }
    }

    func seek(to time: TimeInterval, in url: URL) throws {
        guard time.isFinite else { return }
        let audio = try load(url)
        let target = min(duration, max(0, time))
        if target == duration {
            audio.pause()
            stopClock()
        }
        audio.currentTime = target
        currentTime = target
    }

    func stop() {
        stopClock()
        audio?.stop()
        audio = nil
        url = nil
        currentTime = 0
        duration = 0
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        let finished = ObjectIdentifier(player)
        Task { @MainActor [weak self] in
            guard let self, let audio, ObjectIdentifier(audio) == finished, !audio.isPlaying else { return }
            if flag { currentTime = duration }
            stopClock()
        }
    }

    private func load(_ url: URL) throws -> AVAudioPlayer {
        if self.url == url, let audio { return audio }
        let next = try AVAudioPlayer(contentsOf: url)
        guard next.duration.isFinite, next.duration > 0 else { throw PlaybackError.couldNotPlay }
        stop()
        next.delegate = self
        self.audio = next
        self.url = url
        duration = next.duration
        return next
    }

    private func tick() -> Bool {
        guard audio?.isPlaying == true else {
            if let audio, audio.currentTime > 0 { updateTime() }
            stopClock()
            return false
        }
        updateTime()
        return true
    }

    private func updateTime() {
        if let audio { currentTime = min(duration, max(0, audio.currentTime)) }
    }

    private func stopClock() {
        clock?.cancel()
        clock = nil
        isPlaying = false
    }

    private enum PlaybackError: LocalizedError {
        case couldNotPlay

        var errorDescription: String? { "This audio file couldn’t be played." }
    }
}
