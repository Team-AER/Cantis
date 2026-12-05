import AVFoundation
import Accelerate
import Foundation
import Observation
import SwiftData
import SwiftUI

/// Display metadata stays valid if the user deletes the history item during encoding.
@MainActor
struct ActiveTrackExport {
    let id: UUID
    let title: String
    let destination: URL
    private let source: GeneratedTrack

    init(_ track: GeneratedTrack, destination: URL) {
        id = track.id
        title = track.title
        self.destination = destination
        source = track
    }

    var availableTrack: GeneratedTrack? {
        source.modelContext != nil && !source.isDeleted ? source : nil
    }
}

@MainActor
@Observable
final class PlayerViewModel {
    let playerService: AudioPlayerService
    private(set) var loadedPath: String?
    private(set) var loadedTrack: GeneratedTrack?
    private(set) var exportingTrack: ActiveTrackExport?
    private(set) var exportProgress: Double?
    private(set) var lastExport: (trackID: UUID, result: Result<URL, Error>)?
    @ObservationIgnored var willPlay: (() -> Void)?
    private var exportID: UUID?
    var errorMessage: String?
    private var waveformTask: Task<Void, Never>?
    private let log = AppLogger.shared
    @ObservationIgnored private var nowPlaying: NowPlayingSession?

    var hasActivePlayback: Bool { playerService.hasActivePlayback }
    var isPlaying: Bool { playerService.isPlaying }
    var currentTime: TimeInterval { playerService.currentTime }
    var duration: TimeInterval { playerService.duration }
    var isLooping: Bool {
        get { playerService.isLooping }
        set { playerService.isLooping = newValue }
    }
    var volume: Float {
        get { playerService.volume }
        set { playerService.volume = max(0, min(1, newValue)) }
    }

    var progress: Double {
        guard duration > 0 else { return 0 }
        return currentTime / duration
    }

    var waveformSamples: [Float] = []
    private var spectrogram: [[Float]] = []
    private static let spectrogramFPS: Double = 20

    var spectrumBins: [Float] {
        guard isPlaying, !spectrogram.isEmpty, duration > 0 else { return [] }
        let idx = max(0, min(spectrogram.count - 1, Int(currentTime * Self.spectrogramFPS)))
        return spectrogram[idx]
    }

    init(playerService: AudioPlayerService = AudioPlayerService()) {
        self.playerService = playerService
        nowPlaying = NowPlayingSession(commands: .init(
            play: { [weak self] in
                guard let self, loadedPath != nil else { return false }
                if !isPlaying { playPause() }
                return true
            },
            pause: { [weak self] in
                guard let self, loadedPath != nil else { return false }
                if isPlaying { playPause() }
                return true
            },
            toggle: { [weak self] in
                guard let self, loadedPath != nil else { return false }
                playPause()
                return true
            },
            seek: { [weak self] time in
                guard let self, loadedPath != nil, duration > 0 else { return false }
                seek(to: time / duration)
                return true
            }))
        observePlayback()
    }

    /// Media keys, headphone controls and Control Centre follow the loaded take.
    private func observePlayback() {
        withObservationTracking {
            _ = playerService.isPlaying
            _ = playerService.hasActivePlayback
            _ = playerService.duration
            _ = loadedPath
            // A cover made while the take plays replaces the artwork.
            _ = loadedTrack?.coverFilePath
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                self?.publishNowPlaying()
                self?.observePlayback()
            }
        }
    }

    private func publishNowPlaying() {
        guard let nowPlaying else { return }
        guard let loadedPath, duration > 0 else {
            nowPlaying.clear()
            return
        }
        let title = loadedTrack?.title ?? URL(fileURLWithPath: loadedPath).deletingPathExtension().lastPathComponent
        let tags = loadedTrack?.tags ?? []
        let cover = loadedTrack?.coverURL
        nowPlaying.update(.init(title: title, artist: "Cantis", duration: duration, elapsed: currentTime, isPlaying: isPlaying),
                          artworkKey: loadedPath + "|" + title + "|" + (cover?.lastPathComponent ?? "print")) {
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

    func load(track: GeneratedTrack) {
        load(path: track.audioFilePath)
        loadedTrack = loadedPath != nil ? track : nil
    }

    func load(path: String?) {
        guard loadedPath != path else { return }
        stop()
        loadedTrack = nil
        loadedPath = nil
        errorMessage = nil
        waveformTask?.cancel()
        waveformSamples = []
        spectrogram = []
        guard let path else { return }
        log.info("PlayerViewModel load path=\(path)", category: .player)
        guard let url = FileUtilities.resolveAudioPath(path) else {
            loadedPath = nil
            errorMessage = "Audio file not found."
            log.warning("PlayerViewModel: audio file missing for path=\(path)", category: .player)
            return
        }
        do {
            try playerService.load(url: url)
            loadedPath = path
            waveformTask = Task {
                async let waveformResult = Self.extractWaveform(from: url, targetSampleCount: 200)
                async let spectrogramResult = Self.extractSpectrogram(from: url, fps: Self.spectrogramFPS)
                let (samples, spectro) = await (waveformResult, spectrogramResult)
                guard !Task.isCancelled else { return }
                waveformSamples = samples
                spectrogram = spectro
                await MainActor.run {
                    self.log.info("Extraction complete waveform=\(samples.count) spectrogram=\(spectro.count)", category: .player)
                }
            }
        } catch {
            loadedPath = nil
            errorMessage = "Failed to load audio: \(error.localizedDescription)"
            log.error("PlayerViewModel load failed: \(error.localizedDescription)", category: .player)
            _ = playerService.captureDiagnostics(reason: "load_failed_ui")
        }
    }

    func playPause() {
        errorMessage = nil
        if isPlaying {
            log.info("PlayerViewModel pause requested", category: .player)
            playerService.pause()
        } else {
            guard loadedPath != nil else { return }
            willPlay?()
            log.info("PlayerViewModel play requested", category: .player)
            playerService.play()
        }
    }

    func yieldPlayback() {
        playerService.yieldPlayback()
    }

    func export(_ track: GeneratedTrack, to destination: URL, format: AudioExportFormat) {
        guard exportingTrack == nil else { return }
        let trackID = track.id
        guard let path = track.audioFilePath, let source = FileUtilities.resolveAudioPath(path) else {
            lastExport = (trackID, .failure(AudioExportError.invalidSource))
            return
        }
        let job = UUID()
        let title = track.title
        let cover = track.coverURL
        exportID = job
        exportingTrack = ActiveTrackExport(track, destination: destination)
        exportProgress = format == .wav || format == .stored ? nil : 0
        lastExport = nil
        Task {
            defer {
                exportID = nil
                exportingTrack = nil
                exportProgress = nil
            }
            do {
                // AAC and Apple Lossless files carry the take's name and cover.
                let result = try await AudioExportService().export(sourceURL: source, destinationURL: destination, format: format,
                                                                   title: title, artwork: cover) { fraction in
                    Task { @MainActor in
                        guard self.exportID == job else { return }
                        self.exportProgress = max(self.exportProgress ?? 0, fraction)
                    }
                }
                lastExport = (trackID, .success(result))
            } catch {
                lastExport = (trackID, .failure(error))
            }
        }
    }

    func stop() {
        playerService.stop()
    }

    func seek(to fraction: Double) {
        let target = max(0, min(1, fraction)) * duration
        playerService.seek(to: target)
        publishNowPlaying()
    }

    func clearError() {
        errorMessage = nil
    }

    @discardableResult
    func capturePlaybackDiagnostics(reason: String = "manual_capture_ui") -> URL? {
        let snapshotURL = playerService.captureDiagnostics(reason: reason)
        if let snapshotURL {
            log.warning("Playback diagnostics snapshot saved: \(snapshotURL.path)", category: .player)
        } else {
            log.error("Failed to capture playback diagnostics snapshot", category: .player)
        }
        return snapshotURL
    }

    static func extractWaveform(from url: URL, targetSampleCount: Int) async -> [Float] {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .userInitiated).async {
                guard let file = try? AVAudioFile(forReading: url) else {
                    continuation.resume(returning: [])
                    return
                }
                let totalFrames = AVAudioFrameCount(file.length)
                guard totalFrames > 0,
                      let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: totalFrames)
                else {
                    continuation.resume(returning: [])
                    return
                }
                do { try file.read(into: buffer) } catch {
                    continuation.resume(returning: [])
                    return
                }
                guard let channelData = buffer.floatChannelData?[0] else {
                    continuation.resume(returning: [])
                    return
                }
                let frameCount = Int(buffer.frameLength)
                let samplesPerBin = max(1, frameCount / targetSampleCount)
                var result: [Float] = []
                result.reserveCapacity(targetSampleCount)
                for bin in 0..<targetSampleCount {
                    let start = bin * samplesPerBin
                    if start >= frameCount { break }
                    let end = min(frameCount, start + samplesPerBin)
                    var peak: Float = 0
                    for i in start..<end {
                        let s = abs(channelData[i])
                        if s > peak { peak = s }
                    }
                    result.append(peak)
                }
                if let maxVal = result.max(), maxVal > 0 {
                    let scale = 1.0 / maxVal
                    for i in result.indices { result[i] *= scale }
                }
                continuation.resume(returning: result)
            }
        }
    }

    static func extractSpectrogram(from url: URL, fps: Double = 20, binCount: Int = 36) async -> [[Float]] {
        await withCheckedContinuation { continuation in
            DispatchQueue.global(qos: .utility).async {
                guard let file = try? AVAudioFile(forReading: url) else {
                    continuation.resume(returning: [])
                    return
                }
                let sampleRate = file.processingFormat.sampleRate
                let framesPerSlice = AVAudioFrameCount(max(1, sampleRate / fps))
                let fftSize = 2048
                let halfSize = fftSize / 2
                let log2n = vDSP_Length(log2(Float(fftSize)))
                guard let fftSetup = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
                    continuation.resume(returning: [])
                    return
                }
                defer { vDSP_destroy_fftsetup(fftSetup) }

                var hannWindow = [Float](repeating: 0, count: fftSize)
                vDSP_hann_window(&hannWindow, vDSP_Length(fftSize), Int32(vDSP_HANN_NORM))
                var windowed = [Float](repeating: 0, count: fftSize)
                var realPart = [Float](repeating: 0, count: halfSize)
                var imagPart = [Float](repeating: 0, count: halfSize)

                let sliceCount = Int(Double(file.length) / Double(framesPerSlice)) + 1
                var result = [[Float]]()
                result.reserveCapacity(sliceCount)

                let format = file.processingFormat
                while file.framePosition < file.length {
                    guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: framesPerSlice),
                          (try? file.read(into: buffer, frameCount: framesPerSlice)) != nil,
                          buffer.frameLength > 0,
                          let ch = buffer.floatChannelData?[0]
                    else { break }

                    let n = min(Int(buffer.frameLength), fftSize)
                    vDSP_vmul(ch, 1, hannWindow, 1, &windowed, 1, vDSP_Length(n))
                    if n < fftSize { for i in n..<fftSize { windowed[i] = 0 } }

                    for i in 0..<halfSize {
                        realPart[i] = windowed[i << 1]
                        imagPart[i] = windowed[(i << 1) | 1]
                    }

                    realPart.withUnsafeMutableBufferPointer { rBuf in
                        imagPart.withUnsafeMutableBufferPointer { iBuf in
                            var split = DSPSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                            vDSP_fft_zrip(fftSetup, &split, 1, log2n, FFTDirection(FFT_FORWARD))
                        }
                    }

                    let scale = 1.0 / Double(fftSize)
                    var bins = [Float](repeating: 0, count: binCount)
                    for i in 0..<binCount {
                        let lo = Int(pow(Double(i)     / Double(binCount), 2.0) * Double(halfSize))
                        let hi = max(lo + 1, Int(pow(Double(i + 1) / Double(binCount), 2.0) * Double(halfSize)))
                        var peak: Double = 0
                        for k in lo..<min(hi, halfSize) {
                            let m = Double(realPart[k] * realPart[k] + imagPart[k] * imagPart[k]) * scale
                            if m > peak { peak = m }
                        }
                        let dB = peak > 1e-20 ? 10.0 * log10(peak) : -100.0
                        bins[i] = Float(max(0.0, min(1.0, (dB + 80.0) / 80.0)))
                    }
                    result.append(bins)
                }
                continuation.resume(returning: result)
            }
        }
    }
}
