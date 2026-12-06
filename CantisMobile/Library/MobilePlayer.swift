import AVFAudio
import Foundation
import Observation
import SwiftUI

@MainActor @Observable
final class MobilePlayer: NSObject, AVAudioPlayerDelegate {
    private(set) var url: URL?
    private(set) var isPlaying = false
    private(set) var currentTime: TimeInterval = 0
    private(set) var duration: TimeInterval = 0

    @ObservationIgnored private var audio: AVAudioPlayer?
    @ObservationIgnored private var clock: Task<Void, Never>?
    /// Names a file for the system's Now Playing surfaces. Takes supply their brief and style tags so
    /// Control Centre and the Lock Screen show the same sleeve as Library. Playback continues in the
    /// background; a paused take is released when the app leaves the foreground.
    @ObservationIgnored var describe: @MainActor (URL) -> (title: String, tags: [String]) = {
        ($0.deletingPathExtension().lastPathComponent, [])
    }
    /// The generated cover of the take whose audio is at the URL, shown on the Lock Screen in place of its print.
    @ObservationIgnored var cover: @MainActor (URL) -> URL? = { _ in nil }
    @ObservationIgnored private var nowPlaying: NowPlayingSession!

    override init() {
        super.init()
        nowPlaying = NowPlayingSession(commands: .init(
            play: { [weak self] in
                guard let self, let url else { return false }
                return isPlaying || (try? toggle(url)) != nil
            },
            pause: { [weak self] in
                guard let self, let url else { return false }
                return !isPlaying || (try? toggle(url)) != nil
            },
            toggle: { [weak self] in
                guard let self, let url else { return false }
                return (try? toggle(url)) != nil
            },
            seek: { [weak self] time in
                guard let self, let url else { return false }
                return (try? seek(to: time, in: url)) != nil
            }))
    }

    func toggle(_ url: URL) throws {
        let audio = try load(url)
        if audio.isPlaying {
            audio.pause()
            updateTime()
            stopClock()
            publishNowPlaying()
            return
        }

        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback)
        try session.setActive(true)
        if currentTime >= duration { audio.currentTime = 0 }
        guard audio.play() else { throw PlaybackError.couldNotPlay }
        updateTime()
        isPlaying = true
        publishNowPlaying()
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
        publishNowPlaying()
    }

    /// Pauses in place, for example when a call interrupts playback. The system may already have paused the audio.
    func pause() {
        guard isPlaying else { return }
        audio?.pause()
        updateTime()
        stopClock()
        publishNowPlaying()
    }

    func stop() {
        stopClock()
        audio?.stop()
        audio = nil
        url = nil
        currentTime = 0
        duration = 0
        nowPlaying.clear()
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        let finished = ObjectIdentifier(player)
        Task { @MainActor [weak self] in
            guard let self, let audio, ObjectIdentifier(audio) == finished, !audio.isPlaying else { return }
            if flag { currentTime = duration }
            stopClock()
            publishNowPlaying()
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
            publishNowPlaying()
            return false
        }
        updateTime()
        return true
    }

    private func updateTime() {
        if let audio { currentTime = min(duration, max(0, audio.currentTime)) }
    }

    private func publishNowPlaying() {
        guard let url, duration > 0 else {
            nowPlaying.clear()
            return
        }
        let (title, tags) = describe(url)
        let cover = cover(url)
        nowPlaying.update(.init(title: title, artist: "Cantis", duration: duration, elapsed: currentTime, isPlaying: isPlaying),
                          artworkKey: url.absoluteString + "|" + title + "|" + (cover?.lastPathComponent ?? "print")) {
            if let cover, let artwork = NowPlayingSession.artwork(contentsOf: cover) { return artwork }
            return NowPlayingSession.artwork {
                ZStack {
                    StudioPalette.backdrop
                    RecordSleeve(name: title, tags: tags).padding(36)
                }
                .environment(\.colorScheme, .dark)
            }
        }
    }

    /// Publishes again, for example after the playing take's cover changed.
    func refreshNowPlaying() {
        guard url != nil else { return }
        publishNowPlaying()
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
