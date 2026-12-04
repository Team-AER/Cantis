import Accelerate
import AVFAudio
import SwiftUI

struct MobilePreviewWaveform: View {
    let peaks: [Float]
    let progress: Double

    var body: some View {
        Canvas { context, size in
            let edge: CGFloat = 2
            let width = max(1, size.width - edge * 2)
            let base = size.height - 9
            let mid = base / 2
            var wave = Path()
            if peaks.isEmpty {
                wave.move(to: CGPoint(x: edge, y: mid))
                wave.addLine(to: CGPoint(x: edge + width, y: mid))
            } else {
                let bins = max(1, min(peaks.count, Int(width / 3.25)))
                let pitch = width / Double(bins)
                for bin in 0..<bins {
                    let start = bin * peaks.count / bins
                    let end = (bin + 1) * peaks.count / bins
                    let peak = CGFloat(peaks[start..<end].max() ?? 0)
                    let x = edge + (Double(bin) + 0.5) * pitch
                    let amplitude = max(0.8, peak * mid * 0.8)
                    wave.move(to: CGPoint(x: x, y: mid - amplitude))
                    wave.addLine(to: CGPoint(x: x, y: mid + amplitude))
                }
            }
            context.stroke(wave, with: .color(StudioPalette.ink.opacity(0.85)), style: StrokeStyle(lineWidth: 1.55, lineCap: .round))
            var ticks = Path()
            for tick in 0...24 {
                let x = edge + width * Double(tick) / 24
                ticks.move(to: CGPoint(x: x, y: base + 3))
                ticks.addLine(to: CGPoint(x: x, y: base + (tick.isMultiple(of: 4) ? 8 : 6)))
            }
            context.stroke(ticks, with: .color(.white.opacity(0.38)), lineWidth: 0.8)

            let head = edge + min(1, max(0, progress)) * width
            var marker = Path()
            marker.move(to: CGPoint(x: head, y: 2))
            marker.addLine(to: CGPoint(x: head, y: base + 2))
            context.stroke(marker, with: .color(StudioPalette.pink), lineWidth: 1.5)
            context.fill(Path(roundedRect: CGRect(x: head - 2.5, y: 2, width: 5, height: 4), cornerRadius: 0.8),
                         with: .color(StudioPalette.pink))
        }
    }

    @concurrent static func read(from url: URL, maximumDuration: TimeInterval? = nil) async -> [Float] {
        await readTimeline(from: url, maximumDuration: maximumDuration).peaks
    }

    /// Read the full span of a generated clip in small bins. For longer recordings,
    /// sample a bounded window at the center of each bin.
    @concurrent static func readTimeline(from url: URL, maximumDuration: TimeInterval? = nil) async
        -> (peaks: [Float], duration: TimeInterval?) {
        guard let file = try? AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false),
              file.length > 0, file.processingFormat.channelCount > 0 else { return ([], nil) }
        let sampleRate = file.processingFormat.sampleRate
        guard sampleRate.isFinite, sampleRate > 0 else { return ([], nil) }
        var frames = file.length
        if let maximumDuration {
            let limit = maximumDuration * sampleRate
            guard limit > 0 else { return ([], nil) }
            if limit < Double(frames) { frames = max(1, AVAudioFramePosition(limit)) }
        }
        let duration = Double(frames) / sampleRate
        let channels = Int(file.processingFormat.channelCount)
        let capacity = Int64(max(1, min(8192, 65_536 / channels)))
        guard let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(capacity)),
              let samples = buffer.floatChannelData else { return ([], duration) }

        let binCount = min(192, frames)
        let binWidth = frames / binCount
        let remainder = frames % binCount
        var peaks: [Float] = []
        for bin in 0..<binCount {
            if Task.isCancelled { return ([], duration) }
            let width = binWidth + (bin < remainder ? 1 : 0)
            let count = min(width, capacity)
            let start = bin * binWidth + min(bin, remainder) + (width - count) / 2
            if file.framePosition != start { file.framePosition = start }
            do { try file.read(into: buffer, frameCount: AVAudioFrameCount(count)) } catch { return ([], duration) }
            guard buffer.frameLength > 0 else { return ([], duration) }
            var peak: Float = 0
            for channel in 0..<channels {
                var channelPeak: Float = 0
                vDSP_maxmgv(samples[channel], 1, &channelPeak, vDSP_Length(buffer.frameLength))
                if channelPeak.isFinite { peak = max(peak, channelPeak) }
            }
            peaks.append(peak)
        }
        guard let highest = peaks.max(), highest > 0 else { return (peaks, duration) }
        return (peaks.map { $0 / highest }, duration)
    }
}
