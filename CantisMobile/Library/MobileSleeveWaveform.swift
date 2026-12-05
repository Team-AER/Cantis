import SwiftUI

/// Small peak envelopes for recording sleeves. Each envelope is read once off the main actor,
/// kept in memory for this library and cached on disk beside the recording.
@MainActor
final class MobileSleeveWaveforms {
    nonisolated static let bins = 36

    /// An empty envelope records a file that couldn't be decoded, so it isn't opened again.
    private var memory: [URL: [Float]] = [:]
    /// A one-byte cache file marks the same failure across launches.
    private nonisolated static let failure = Data([0xFF])

    /// The envelope already read for this file. Empty means decoding failed.
    func cached(_ audio: URL) -> [Float]? { memory[audio] }

    func forget(_ audio: URL) { memory[audio] = nil }

    func peaks(for audio: URL, cache: URL) async -> [Float]? {
        if let peaks = memory[audio] { return peaks }
        let peaks = await Self.load(audio, cache: cache)
        if let peaks { memory[audio] = peaks }
        return peaks
    }

    /// Returns nil only when cancelled, so a later pass can try again.
    @concurrent private static func load(_ audio: URL, cache: URL) async -> [Float]? {
        if let data = try? Data(contentsOf: cache) {
            if data.count == bins { return data.map { Float($0) / 255 } }
            if data == failure { return [] }
        }
        let timeline = await MobilePreviewWaveform.read(from: audio)
        guard !Task.isCancelled else { return nil }
        guard !timeline.isEmpty else {
            try? failure.write(to: cache, options: .atomic)
            return []
        }
        let peaks = (0..<bins).map { bin in
            let start = bin * timeline.count / bins
            let end = max(start + 1, (bin + 1) * timeline.count / bins)
            return timeline[start..<min(end, timeline.count)].max() ?? 0
        }
        let bytes = Data(peaks.map { UInt8((min(1, max(0, $0)) * 255).rounded()) })
        try? bytes.write(to: cache, options: .atomic)
        return peaks
    }
}

/// A recording's own waveform printed in the fan sleeve's inks: paper ground, backdrop bars,
/// a cobalt band and a pink cursor while it plays.
struct MobileSleeveWaveform: View {
    let peaks: [Float]
    /// Fraction played, or nil when this recording is not loaded in the player.
    let progress: Double?
    /// The jacket's corner, 5.5% of its side as on every printed sleeve.
    var cornerRadius: CGFloat = 66 * 0.055

    var body: some View {
        Canvas { context, size in
            let side = min(size.width, size.height)
            let ground = Path(CGRect(origin: .zero, size: size))
            context.fill(ground, with: .color(Color(white: 0.91)))
            let inset = side * 0.1
            let width = size.width - inset * 2
            let mid = size.height / 2
            let pitch = width / CGFloat(max(1, peaks.count))
            let bar = max(1, pitch * 0.62)
            let loudest = peaks.indices.max { peaks[$0] < peaks[$1] }
            for (index, peak) in peaks.enumerated() {
                let x = inset + (CGFloat(index) + 0.5) * pitch
                let height = max(side * 0.03, CGFloat(peak) * (size.height - inset * 2))
                let rect = CGRect(x: x - bar / 2, y: mid - height / 2, width: bar, height: height)
                let played = progress.map { Double(index) / Double(peaks.count) < $0 } ?? false
                let ink: Color = played || (progress == nil && index == loudest) ? StudioPalette.cobalt : StudioPalette.backdrop
                context.fill(Path(roundedRect: rect, cornerRadius: bar / 2), with: .color(ink))
            }
            if let progress {
                let x = inset + width * min(1, max(0, progress))
                var cursor = Path()
                cursor.move(to: CGPoint(x: x, y: inset * 0.6))
                cursor.addLine(to: CGPoint(x: x, y: size.height - inset * 0.6))
                context.stroke(cursor, with: .color(StudioPalette.pink), lineWidth: max(1, side * 0.025))
            }
        }
        .clipShape(.rect(cornerRadius: cornerRadius))
        .overlay { RoundedRectangle(cornerRadius: cornerRadius).strokeBorder(.white.opacity(0.2), lineWidth: 0.6) }
        .aspectRatio(1, contentMode: .fit)
        .accessibilityHidden(true)
        .allowsHitTesting(false)
    }
}

/// The recording sleeve is its own play button. It shows the waveform once read and the
/// shared fan print until then.
struct MobileSleevePlayButton: View {
    let recording: MobilePersonalRecording
    let audio: URL
    let cache: URL
    let waveforms: MobileSleeveWaveforms
    let player: MobilePlayer
    let enabled: Bool
    let failed: (Error) -> Void

    @State private var peaks: [Float]?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var loaded: Bool { player.url == audio }
    private var playing: Bool { loaded && player.isPlaying }

    var body: some View {
        Button {
            do { try player.toggle(audio) } catch { failed(error) }
        } label: {
            ZStack(alignment: .bottomTrailing) {
                if let peaks = peaks ?? waveforms.cached(audio), !peaks.isEmpty {
                    MobileSleeveWaveform(peaks: peaks,
                                         progress: loaded && player.duration > 0 ? player.currentTime / player.duration : nil)
                } else {
                    RecordSleeve(name: recording.title, tags: [])
                }
                Image(systemName: playing ? "pause.fill" : "play.fill")
                    .font(.caption2.weight(.bold))
                    .foregroundStyle(.white)
                    .frame(width: 22, height: 22)
                    .background(playing ? StudioPalette.pink : StudioPalette.cobalt, in: Circle())
                    .overlay { Circle().strokeBorder(.white.opacity(0.35), lineWidth: 0.6) }
                    .padding(4)
                    .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
            }
            .frame(width: 66, height: 66)
            .frame(minWidth: 66, minHeight: 66)
            .contentShape(.rect(cornerRadius: 6))
        }
        .buttonStyle(.plain)
        .hoverEffect(.lift)
        .disabled(!enabled)
        .opacity(enabled ? 1 : 0.6)
        .accessibilityLabel(playing ? "Pause \(recording.title)" : "Play \(recording.title)")
        .accessibilityIdentifier("recording-sleeve-\(recording.id.uuidString)")
        .task(id: audio) {
            guard peaks == nil, waveforms.cached(audio) == nil else { return }
            peaks = await waveforms.peaks(for: audio, cache: cache)
        }
    }
}
