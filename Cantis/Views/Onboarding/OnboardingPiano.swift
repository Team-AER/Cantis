import AVFoundation
import Foundation
import Observation

/// The welcome sheet owns this transport so leaving the sheet releases the soundtrack.
@MainActor
@Observable
final class OnboardingPiano {
    private(set) var duration: TimeInterval = 0
    private(set) var currentTime: TimeInterval = 0
    private(set) var waveform: [Float] = []
    private var resonanceEnvelope: SampledPianoBands?
    private(set) var isPlaying = false
    private(set) var isAuditioning = false
    private(set) var isMuted = false
    private(set) var loopRange: ClosedRange<TimeInterval>?
    private(set) var errorMessage: String?

    @ObservationIgnored private var player: AVPlayer?
    @ObservationIgnored private var timeObserver: Any?
    @ObservationIgnored private var endObserver: NSObjectProtocol?
    @ObservationIgnored private var pendingSeek: UUID?
    @ObservationIgnored private var queuedAudition: TimeInterval?
    @ObservationIgnored private var grainHold: Task<Void, Never>?
    @ObservationIgnored private var preparation: UUID?
    /// Grains the audio device didn't start within the recovery window. Diagnostic only.
    @ObservationIgnored private(set) var stalledGrains = 0

    // Let each accepted seek speak before chasing the latest pointer position.
    private static let minimumGrain = 0.065
    private static let previewLength: TimeInterval = 0.28

    private static var resources: Bundle {
        #if SWIFT_PACKAGE
        .module
        #else
        .main
        #endif
    }

    static var sampleURL: URL? {
        resources.url(forResource: "PianoSonata", withExtension: "m4a")
    }

    func prepare() async {
        guard player == nil, preparation == nil else { return }
        guard let url = Self.sampleURL else {
            errorMessage = "The piano recording couldn’t be found."
            return
        }
        let id = UUID()
        preparation = id
        defer { if preparation == id { preparation = nil } }

        // This stereo RMS envelope was measured from the original recording in 1/12-second bins.
        // Loading it directly avoids decoding the whole song just to draw the opening screen.
        if let envelope = Self.resources.url(forResource: "PianoSonataEnvelope", withExtension: "json"),
           let data = try? Data(contentsOf: envelope),
           let bins = try? JSONDecoder().decode([UInt8].self, from: data) {
            waveform = bins.map { Float($0) / 255 }
        }

        if let spectrum = Self.resources.url(forResource: "PianoSonataSpectrum", withExtension: "json"),
           let data = try? Data(contentsOf: spectrum) {
            resonanceEnvelope = try? JSONDecoder().decode(SampledPianoBands.self, from: data)
        }

        let asset = AVURLAsset(url: url)
        do {
            let length = try await asset.load(.duration).seconds
            guard preparation == id, !Task.isCancelled else { return }
            guard length.isFinite, length > 0 else { throw CocoaError(.fileReadCorruptFile) }
            let item = AVPlayerItem(asset: asset)
            let transport = AVPlayer(playerItem: item)
            transport.automaticallyWaitsToMinimizeStalling = false
            transport.actionAtItemEnd = .pause
            transport.volume = 0.32
            transport.isMuted = isMuted
            player = transport
            duration = length
            errorMessage = nil
            timeObserver = transport.addPeriodicTimeObserver(
                forInterval: CMTime(value: 1, timescale: 24), queue: .main
            ) { [weak self, weak transport] _ in
                MainActor.assumeIsolated {
                    guard let self, let transport, self.player === transport, self.pendingSeek == nil else { return }
                    let seconds = transport.currentTime().seconds
                    if seconds.isFinite {
                        self.currentTime = max(0, min(self.duration, seconds))
                    }
                    if transport.currentItem?.status == .failed {
                        self.pause()
                        self.errorMessage = transport.currentItem?.error?.localizedDescription ?? "The piano couldn’t play."
                    }
                }
            }
            endObserver = NotificationCenter.default.addObserver(
                forName: AVPlayerItem.didPlayToEndTimeNotification, object: item, queue: .main
            ) { [weak self, weak transport] _ in
                MainActor.assumeIsolated {
                    guard let self, let transport, self.player === transport, self.pendingSeek == nil else { return }
                    self.reachedBoundary()
                }
            }
        } catch {
            guard preparation == id, !Task.isCancelled else { return }
            errorMessage = error.localizedDescription
        }
    }

    /// Lighting follows source time, including when a phrase loops, pauses or seeks.
    /// The trailing 30 Hz envelopes cover the piano bass, midrange, and upper harmonics.
    func resonance(at seconds: TimeInterval) -> (bass: Double, body: Double, air: Double) {
        guard let levels = resonanceEnvelope?.levels(at: seconds), levels.count == 3 else {
            return (0, 0, 0)
        }
        return (Double(levels[0]), Double(levels[1]), Double(levels[2]))
    }

    func play() {
        guard let player, player.currentItem?.status != .failed else { return }
        isPlaying = true
        isAuditioning = false
        setPlaybackEnd(range.upperBound)
        if pendingSeek != nil { return }
        if currentTime >= range.upperBound {
            seek(to: range.lowerBound)
        } else {
            player.playImmediately(atRate: 1)
        }
    }

    func pause() {
        cancelPendingAudio()
        player?.pause()
        isPlaying = false
    }

    func togglePlayback() {
        if isPlaying || isAuditioning { pause() } else { play() }
    }

    func setMuted(_ muted: Bool) {
        isMuted = muted
        player?.isMuted = muted
    }

    private var range: ClosedRange<TimeInterval> { loopRange ?? 0...duration }

    /// Position without starting an audition (for restoring or initializing a view).
    func seek(to time: TimeInterval) {
        guard player != nil, time.isFinite else { return }
        cancelPendingAudio()
        let seconds = min(range.upperBound, max(range.lowerBound, time))
        let target = isPlaying && seconds == range.upperBound ? range.lowerBound : seconds
        setPlaybackEnd(range.upperBound)
        if !isPlaying { currentTime = target }
        seekPlayer(to: target, interactive: false)
    }

    /// A paused gesture plays a short window of the real recording. Repeated pointer
    /// events replace a single queued position, so seeking cannot starve the audio.
    func audition(at time: TimeInterval) {
        guard player != nil, duration > 0, time.isFinite else { return }
        // At the right edge let the visitor hear the ending, even if the pointer is on its final frame.
        let latestStart = max(range.lowerBound, range.upperBound - (isPlaying ? 0 : 0.08))
        queuedAudition = min(latestStart, max(range.lowerBound, time))
        if !isPlaying { isAuditioning = true }
        drainAudition()
    }

    private func drainAudition() {
        guard pendingSeek == nil, grainHold == nil, let target = queuedAudition else { return }
        queuedAudition = nil
        let start = isPlaying && target >= range.upperBound ? range.lowerBound : target
        let end = isPlaying ? range.upperBound : min(range.upperBound, start + Self.previewLength)
        setPlaybackEnd(end)
        seekPlayer(to: start, interactive: true)
    }

    private func setPlaybackEnd(_ end: TimeInterval) {
        player?.currentItem?.forwardPlaybackEndTime = CMTime(seconds: end, preferredTimescale: 48_000)
    }

    private func seekPlayer(to seconds: TimeInterval, interactive: Bool) {
        guard let player else { return }
        let token = UUID()
        pendingSeek = token
        // AVPlayer can seek while rendering. Pausing an active player for every pointer
        // event would repeatedly drain its output and insert gaps on wireless devices.
        if !interactive { player.pause() }
        player.seek(to: CMTime(seconds: seconds, preferredTimescale: 48_000),
                    toleranceBefore: .zero, toleranceAfter: .zero) { [weak self] finished in
            Task { @MainActor in
                guard let self, self.pendingSeek == token, let player = self.player else { return }
                self.pendingSeek = nil
                if finished {
                    let landed = player.currentTime().seconds
                    if landed.isFinite { self.currentTime = max(0, min(self.duration, landed)) }
                    if player.rate == 0 && (self.isPlaying || (interactive && self.isAuditioning)) {
                        player.playImmediately(atRate: 1)
                    }
                }
                if finished && interactive {
                    self.holdGrain(startingAt: self.currentTime)
                } else {
                    self.drainAudition()
                }
            }
        }
    }

    private func holdGrain(startingAt start: TimeInterval) {
        guard let player else { return }
        let end = player.currentItem?.forwardPlaybackEndTime.seconds ?? duration
        let through = min(start + Self.minimumGrain, end)
        grainHold = Task { [weak self, weak player] in
            // Gate on elapsed media time: a wall-clock delay can expire before a cold
            // audio device delivers its first samples. Recover if the device stalls.
            let deadline = ContinuousClock.now + .milliseconds(400)
            var spoke = false
            repeat {
                try? await Task.sleep(for: .milliseconds(16))
                guard !Task.isCancelled, let player else { return }
                spoke = player.currentTime().seconds >= through - 0.002
            } while !spoke && ContinuousClock.now < deadline
            if !spoke { self?.stalledGrains += 1 }
            self?.grainHold = nil
            self?.drainAudition()
        }
    }

    private func reachedBoundary() {
        guard let player, let end = player.currentItem?.forwardPlaybackEndTime.seconds,
              !end.isFinite || player.currentTime().seconds >= end - 0.02 else { return }
        if queuedAudition != nil { drainAudition(); return }
        if isPlaying {
            seek(to: range.lowerBound)
        } else if isAuditioning {
            isAuditioning = false
            let time = player.currentTime().seconds
            if time.isFinite { currentTime = min(duration, max(0, time)) }
        }
    }

    private func cancelPendingAudio() {
        queuedAudition = nil
        grainHold?.cancel()
        grainHold = nil
        pendingSeek = nil
        player?.currentItem?.cancelPendingSeeks()
        if isAuditioning { player?.pause() }
        isAuditioning = false
    }

    func setLoop(_ selection: ClosedRange<TimeInterval>?, audition: Bool = false) {
        guard player != nil, duration > 0 else { return }
        var bounds: ClosedRange<TimeInterval>?
        if let selection {
            let lower = max(0, selection.lowerBound), upper = min(duration, selection.upperBound)
            guard selection.lowerBound.isFinite, selection.upperBound.isFinite, upper > lower else { return }
            bounds = lower...upper
        }
        let changed = bounds != loopRange
        loopRange = bounds
        if audition {
            self.audition(at: bounds?.lowerBound ?? currentTime)
        } else if changed {
            if let bounds { seek(to: bounds.lowerBound) }
            else { seek(to: currentTime) }
        }
    }

    func stop() {
        pause()
        preparation = nil
        pendingSeek = nil
        if let timeObserver { player?.removeTimeObserver(timeObserver) }
        if let endObserver { NotificationCenter.default.removeObserver(endObserver) }
        timeObserver = nil
        endObserver = nil
        player = nil
        currentTime = 0
        duration = 0
        loopRange = nil
    }
}

/// Trailing 4,096-sample Hann windows divide at 175 Hz and 1,760 Hz. Each register has a
/// separate attack/release envelope followed by a 110 ms smoothing stage. A one-frame
/// delay keeps interpolation causal, so the light rises after the note begins.
private struct SampledPianoBands: Decodable {
    let frameRate: Int
    let bandCount: Int
    let samples: Data

    func levels(at seconds: TimeInterval) -> [Float] {
        guard seconds.isFinite, frameRate > 0, bandCount > 0, samples.count >= bandCount else { return [] }
        let last = samples.count / bandCount - 1
        let frame = min(Double(last), max(0, seconds) * Double(frameRate))
        let left = Int(frame)
        let right = min(last, left + 1)
        let fraction = Float(frame - Double(left))
        return (0..<bandCount).map { band in
            let a = Float(samples[left * bandCount + band])
            let b = Float(samples[right * bandCount + band])
            return (a + (b - a) * fraction) / 255
        }
    }
}
