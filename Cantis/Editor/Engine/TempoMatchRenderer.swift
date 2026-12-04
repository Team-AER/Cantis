import AVFAudio
import Foundation

extension MixSessionStore {
    /// Render just the chosen source channels and trim at a new tempo, with pitch left at zero cents.
    func renderTempoMatchedClip(_ track: MixTrack, in sessionID: UUID, rate: Double, to url: URL) throws {
        guard rate.isFinite, (0.25...4).contains(rate) else { throw MixAudioError.invalidTrack }
        let source = url.deletingLastPathComponent().appending(path: UUID().uuidString + ".caf")
        defer { try? FileManager.default.removeItem(at: source) }
        try renderClip(track, in: sessionID, to: source)
        let audio = try AVAudioFile(forReading: source, commonFormat: .pcmFormatFloat32, interleaved: false)
        let format = audio.processingFormat
        let engine = AVAudioEngine()
        let player = AVAudioPlayerNode()
        let stretch = AVAudioUnitTimePitch()
        stretch.rate = Float(rate)
        stretch.pitch = 0
        engine.attach(player)
        engine.attach(stretch)
        engine.connect(player, to: stretch, format: format)
        engine.connect(stretch, to: engine.mainMixerNode, format: format)
        try engine.enableManualRenderingMode(.offline, format: format, maximumFrameCount: Self.blockSize)
        guard let buffer = AVAudioPCMBuffer(pcmFormat: engine.manualRenderingFormat, frameCapacity: Self.blockSize)
        else { throw MixAudioError.bufferAllocation }

        stretch.auAudioUnit.isRenderingOffline = true
        player.scheduleFile(audio, at: nil)
        try engine.start()
        defer { player.stop(); engine.stop() }
        player.play()

        let target = Double(audio.length) / Double(stretch.rate)
        guard target >= 1, target < Double(Int64.max / 4) else { throw MixAudioError.invalidTrack }
        let targetFrames = Int64(target.rounded())
        let latency = stretch.auAudioUnit.latency * format.sampleRate
        let preroll = latency.isFinite ? Int64(max(0, latency).rounded()) : 0
        let writer = try Self.floatFile(at: url, format: format)
        var position = -preroll
        var retries = 0

        while position < targetFrames {
            try Task.checkCancellation()
            let remaining = position < 0 ? -position : targetFrames - position
            let count = AVAudioFrameCount(min(Int64(Self.blockSize), remaining))
            let status = try engine.renderOffline(count, to: buffer)
            if status == .success, buffer.frameLength > 0 {
                if position >= 0 { try writer.write(from: buffer) }
                position += Int64(buffer.frameLength)
                retries = 0
            } else if status == .cannotDoInCurrentContext, retries < 32 {
                retries += 1
            } else {
                throw MixAudioError.audioOperation("Matching tempo", Int32(status.rawValue))
            }
        }
    }
}
