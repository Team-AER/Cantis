import Accelerate
import AVFAudio
import Foundation
import Observation

/// Short queued buffers keep mix changes audible during transport. Disk reads and channel
/// mixing run on the reader actor, outside both the main actor and the audio render callback.
@MainActor
@Observable
final class MixPlayback {
    private enum State { case idle, preparing, playing, paused }
    private var state = State.idle
    var isPlaying: Bool { state == .playing }
    var isPlaybackRequested: Bool { state == .preparing || state == .playing }
    var hasPlaybackSession: Bool { state != .idle }
    private(set) var isAuditioning = false
    private(set) var position = 0.0
    @ObservationIgnored var didFail: ((Error) -> Void)?
    private(set) var leftPeak = 0.0
    private(set) var rightPeak = 0.0

    @ObservationIgnored private var meterLeft = Float.zero
    @ObservationIgnored private var meterRight = Float.zero

    @ObservationIgnored private let store: MixSessionStore
    @ObservationIgnored private var current: MixSession?
    @ObservationIgnored private var graph: AVAudioEngine?
    @ObservationIgnored private var node: AVAudioPlayerNode?
    @ObservationIgnored private var feeder: Task<Void, Never>?
    @ObservationIgnored private var clock: Task<Void, Never>?
    @ObservationIgnored private var events: AsyncStream<MixPlaybackPeak>.Continuation?
    @ObservationIgnored private var run = UUID()
    @ObservationIgnored private var revision: UInt = 0
    @ObservationIgnored private var startPosition = 0.0
    @ObservationIgnored private var preparation: Task<Void, Never>?
    @ObservationIgnored private var configurationObserver: NSObjectProtocol?
    @ObservationIgnored private var resetObserver: NSObjectProtocol?

    init(store: MixSessionStore) {
        self.store = store
        #if os(iOS)
        // A media-services reset tears down every engine; stop claiming playback rather than play silence.
        resetObserver = NotificationCenter.default.addObserver(
            forName: AVAudioSession.mediaServicesWereResetNotification, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.pause() }
        }
        #endif
    }

    isolated deinit {
        for observer in [configurationObserver, resetObserver].compactMap(\.self) {
            NotificationCenter.default.removeObserver(observer)
        }
    }

    func play(_ session: MixSession, from seconds: Double = 0, through end: Double? = nil, inMono: Bool = false,
              comparison: MixSession? = nil) {
        releaseGraph()
        state = .preparing
        isAuditioning = end != nil
        current = session
        position = min(max(0, seconds), session.duration)
        if position >= session.duration { position = 0 }
        startPosition = position
        let ticket = run
        preparation = Task { [weak self] in
            await self?.start(session, ticket: ticket, end: end, inMono: inMono, comparison: comparison)
        }
    }

    private func start(_ session: MixSession, ticket: UUID, end: Double?, inMono: Bool, comparison: MixSession?) async {
        guard ticket == run else { return }
        let firstFrame = MixSessionStore.frame(startPosition)
        let preview = end.map { firstFrame..<max(firstFrame + 1, MixSessionStore.frame($0)) }
        let reader = MixPlaybackReader(store: store, preview: preview, inMono: inMono)
        let (stream, continuation) = AsyncStream<MixPlaybackPeak>.makeStream()
        events = continuation
        do {
            var next = firstFrame
            guard let first = try await reader.next(comparison ?? session, revision: revision, at: next) else { throw MixAudioError.emptyMix }
            guard ticket == run else { return }
            let graph = AVAudioEngine()
            let node = AVAudioPlayerNode()
            graph.attach(node)
            #if os(iOS)
            if #available(iOS 27.0, *) {
                try graph.connectNode(node, to: graph.mainMixerNode, format: first.buffer.format)
            } else {
                graph.connect(node, to: graph.mainMixerNode, format: first.buffer.format)
            }
            #else
            graph.connect(node, to: graph.mainMixerNode, format: first.buffer.format)
            #endif
            self.graph = graph
            self.node = node
            // A new route (AirPods, CarPlay) or format stops the engine. Pause and keep the playhead, so the
            // transport and Now Playing read paused instead of playing in silence.
            configurationObserver = NotificationCenter.default.addObserver(
                forName: .AVAudioEngineConfigurationChange, object: graph, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, ticket == self.run else { return }
                    self.pause()
                }
            }
            graph.prepare()
            try graph.start()
            Self.queue(first, on: node, finished: continuation)
            next += Int64(first.buffer.frameLength)
            var pending = 1
            // Keep ahead of device and UI scheduling by about 60 milliseconds at 48 kHz.
            for _ in 1..<3 {
                guard let audio = try await reader.next(comparison ?? current ?? session, revision: revision, at: next) else { break }
                guard ticket == run else { return }
                Self.queue(audio, on: node, finished: continuation)
                next += Int64(audio.buffer.frameLength)
                pending += 1
            }
            guard ticket == run else { return }
            try Task.checkCancellation()
            #if os(iOS) || canImport(CoreAI)
            if #available(macOS 27.0, iOS 27.0, *) { try node.playAudio() } else { node.play() }
            #else
            node.play()
            #endif
            state = .playing
            preparation = nil
            clock = Task { [weak self] in
                while !Task.isCancelled {
                    self?.readClock()
                    try? await Task.sleep(for: .milliseconds(35))
                }
            }
            feeder = Task { [weak self] in
                for await peak in stream {
                    guard let self, ticket == self.run, !Task.isCancelled else { return }
                    self.meterLeft = max(self.meterLeft, peak.left)
                    self.meterRight = max(self.meterRight, peak.right)
                    pending -= 1
                    do {
                        if let snapshot = comparison ?? self.current,
                           let audio = try await reader.next(snapshot, revision: self.revision, at: next) {
                            guard ticket == self.run else { return }
                            Self.queue(audio, on: node, finished: continuation)
                            next += Int64(audio.buffer.frameLength)
                            pending += 1
                        }
                        guard ticket == self.run else { return }
                        if pending == 0 {
                            self.yieldPlayback()
                            let duration = self.current?.duration ?? 0
                            self.position = min(duration, end ?? duration)
                            return
                        }
                    } catch {
                        guard ticket == self.run else { return }
                        self.yieldPlayback()
                        self.didFail?(error)
                        return
                    }
                }
            }
        } catch {
            guard ticket == run else { return }
            yieldPlayback()
            if !(error is CancellationError) { didFail?(error) }
        }
    }

    func update(_ session: MixSession) {
        if let current, current.id != session.id { stop() }
        if isAuditioning, current != session { pause() }
        current = session
        revision &+= 1
        if session.tracks.isEmpty { stop() }
        position = min(position, session.duration)
    }

    func seek(to seconds: Double) {
        if isAuditioning { pause() }
        let destination = max(0, min(seconds, current?.duration ?? seconds))
        if isPlaybackRequested, let current, destination < current.duration {
            play(current, from: destination)
        } else {
            if isPlaybackRequested { yieldPlayback() }
            position = destination
        }
    }

    func pause() {
        guard isPlaybackRequested else { return }
        releaseGraph()
        state = .paused
    }

    /// Another transport has taken the output. Keep the playhead for a later explicit resume.
    func yieldPlayback() {
        releaseGraph()
        state = .idle
    }

    private func releaseGraph() {
        if let configurationObserver { NotificationCenter.default.removeObserver(configurationObserver) }
        configurationObserver = nil
        readClock()
        isAuditioning = false
        run = UUID()
        preparation?.cancel()
        preparation = nil
        events?.finish()
        events = nil
        feeder?.cancel()
        clock?.cancel()
        feeder = nil
        clock = nil
        node?.stop()
        graph?.stop()
        node = nil
        graph = nil
        meterLeft = 0
        meterRight = 0
        leftPeak = 0
        rightPeak = 0
    }

    func stop() {
        yieldPlayback()
        position = 0
    }

    private func readClock() {
        guard isPlaying, let node, let rendered = node.lastRenderTime,
              let time = node.playerTime(forNodeTime: rendered), time.sampleRate > 0 else { return }
        // Fast attack and a short decay keep transients visible at the UI refresh rate.
        leftPeak = max(Double(meterLeft), leftPeak * 0.82)
        rightPeak = max(Double(meterRight), rightPeak * 0.82)
        meterLeft = 0
        meterRight = 0
        position = min(current?.duration ?? .greatestFiniteMagnitude,
                       max(startPosition, startPosition + Double(time.sampleTime) / time.sampleRate))
    }

    private static func queue(_ audio: MixPlaybackBuffer, on node: AVAudioPlayerNode,
                              finished: AsyncStream<MixPlaybackPeak>.Continuation) {
        let peak = audio.peak
        // Refill at render time so high-latency Bluetooth devices don't starve.
        // Only the final buffer waits for the device to finish its audible tail.
        let callback: AVAudioPlayerNodeCompletionCallbackType = audio.isLast ? .dataPlayedBack : .dataRendered
        node.scheduleBuffer(audio.buffer, completionCallbackType: callback) { _ in
            finished.yield(peak)
        }
    }
}

// Once the worker returns a filled buffer it never mutates it again. AVAudioPlayerNode
// retains that buffer until the scheduled audio has played.
private struct MixPlaybackBuffer: @unchecked Sendable {
    let buffer: AVAudioPCMBuffer
    let peak: MixPlaybackPeak
    let isLast: Bool
}

private struct MixPlaybackPeak: Sendable {
    let left: Float
    let right: Float
}

private actor MixPlaybackReader {
    private let store: MixSessionStore
    private let preview: Range<Int64>?
    private let inMono: Bool
    private var timeline: MixTimelineReader?
    private var lastRevision: UInt?

    init(store: MixSessionStore, preview: Range<Int64>?, inMono: Bool) {
        self.store = store
        self.preview = preview
        self.inMono = inMono
    }

    func next(_ session: MixSession, revision: UInt, at frame: Int64) throws -> MixPlaybackBuffer? {
        try Task.checkCancellation()
        let reader: MixTimelineReader
        if let timeline {
            reader = timeline
            if revision != lastRevision { try reader.update(session) }
        } else {
            reader = try MixTimelineReader(session: session, store: store)
            timeline = reader
        }
        lastRevision = revision
        let end = min(reader.length, preview?.upperBound ?? reader.length)
        guard frame < end else { return nil }
        let count = min(1_024, end - frame)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: reader.format, frameCapacity: AVAudioFrameCount(count)) else {
            throw MixAudioError.bufferAllocation
        }
        _ = try reader.read(into: buffer, at: frame, count: count)
        var peak = MixPlaybackPeak(left: reader.leftPeak, right: reader.rightPeak)
        if let channels = buffer.floatChannelData {
            let frames = vDSP_Length(count)
            if inMono {
                var monoGain: Float = 0.5
                vDSP_vadd(channels[0], 1, channels[1], 1, channels[0], 1, frames)
                vDSP_vsmul(channels[0], 1, &monoGain, channels[0], 1, frames)
                channels[1].update(from: channels[0], count: Int(count))
            }
            var faded = false
            if let preview {
                // Taper just the preview's edges so the Listen control doesn't add an audible click.
                let fade = MixSessionStore.frame(0.008)
                if frame < preview.lowerBound + fade || frame + count > end - fade {
                    for i in 0..<Int(count) {
                        let at = frame + Int64(i)
                        let gain = Float(min(fade, at - preview.lowerBound, end - 1 - at)) / Float(fade)
                        channels[0][i] *= gain
                        channels[1][i] *= gain
                    }
                    faded = true
                }
            }
            if inMono || faded {
                var left: Float = 0
                var right: Float = 0
                vDSP_maxmgv(channels[0], 1, &left, frames)
                vDSP_maxmgv(channels[1], 1, &right, frames)
                peak = MixPlaybackPeak(left: left, right: right)
            }
        }
        return MixPlaybackBuffer(buffer: buffer, peak: peak, isLast: frame + count == end)
    }
}
