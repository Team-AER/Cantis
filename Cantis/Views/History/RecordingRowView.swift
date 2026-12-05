import SwiftUI

/// A recording on Library's shelf, in the same rhythm as the takes: its paper waveform tile, which doubles as the
/// play button, a two-line title and one caption line.
struct RecordingRowView: View {
    let recording: LibraryRecording
    let audio: URL
    let peaks: [Float]?
    let showsTime: Bool
    let available: Bool
    let selected: Bool
    let togglePlayback: () -> Void

    @Environment(PlayerViewModel.self) private var player
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovered = false
    #if DEBUG
    @Environment(\.studioDemoKey) private var demoKey
    #endif

    private var loaded: Bool { player.loadedPath == audio.path }
    private var playing: Bool { loaded && player.isPlaying }

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Button(action: togglePlayback) {
                RecordingSleeve(title: recording.title, peaks: peaks,
                                progress: loaded && player.duration > 0 ? player.progress : nil,
                                lifted: hovered || playing || selected)
                    .overlay(alignment: .bottomLeading) {
                        Image(systemName: playing ? "pause.fill" : "play.fill")
                            .font(.system(size: 10, weight: .bold))
                            .foregroundStyle(.white)
                            .frame(width: 24, height: 24)
                            .background(playing ? StudioPalette.pink : StudioPalette.cobalt, in: Circle())
                            .overlay { Circle().strokeBorder(.white.opacity(0.35), lineWidth: 0.75) }
                            .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                            .padding(7)
                            .opacity(available && (hovered || playing || selected) ? 1 : 0)
                    }
                    .opacity(available ? 1 : 0.45)
                    .contentShape(.rect(cornerRadius: 6))
            }
            .buttonStyle(.plain)
            .disabled(!available)
            .help(playing ? "Pause" : "Play")
            // The tile offers Play or pause as a VoiceOver action, so its label stays the recording's own.
            .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: 3) {
                Text(recording.title)
                    .font(.headline)
                    .lineLimit(2)
                    .truncationMode(.middle)
                Group {
                    if !available {
                        Label("Audio file missing", systemImage: "waveform.slash")
                    } else {
                        Text(caption)
                    }
                }
                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background { LibraryShelfSelection(selected: selected) }
        .contentShape(.rect)
        .onHover { hovered = $0 }
        #if DEBUG
        .onChange(of: hovered) { _, now in DemoMouse.noteHover(demoKey, now) }
        #endif
        .animation(reduceMotion ? nil : StudioMotion.hover, value: hovered)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.select, value: selected)
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityValue(playing ? "Playing" : "")
    }

    /// "0:15 · Dec 5", with the time when two recordings share a day.
    private var caption: String {
        let length = Duration.seconds(recording.duration).formatted(.time(pattern: .minuteSecond))
        let date = showsTime
            ? recording.createdAt.formatted(.dateTime.month(.abbreviated).day().hour().minute())
            : recording.createdAt.formatted(.dateTime.month(.abbreviated).day())
        return length + " · " + date
    }
}

/// A recording's own waveform printed in the sleeve inks: paper ground, backdrop bars, the
/// loudest bar in cobalt, and a pink cursor while it plays. Like `RecordSleeve`, a lifted
/// sleeve slides its record out. The fan sleeve stands in until the waveform is read.
struct RecordingSleeve: View {
    let title: String
    let peaks: [Float]?
    var progress: Double?
    var lifted = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        if let peaks, !peaks.isEmpty {
            GeometryReader { geometry in
                let side = min(geometry.size.width, geometry.size.height)
                ZStack {
                    Circle()
                        .fill(StudioPalette.backdrop)
                        .overlay { Circle().strokeBorder(.white.opacity(0.43), lineWidth: 0.6) }
                        .padding(side * 0.06)
                        .offset(x: lifted ? side * 0.23 : 0)
                    waveformPrint(peaks)
                        .clipShape(.rect(cornerRadius: side * 0.055))
                        .overlay { RoundedRectangle(cornerRadius: side * 0.055).strokeBorder(.white.opacity(0.2), lineWidth: 0.6) }
                }
                .frame(width: side, height: side)
                .animation(reduceMotion ? nil : StudioMotion.panel, value: lifted)
            }
            .aspectRatio(1, contentMode: .fit)
            .accessibilityHidden(true)
            .allowsHitTesting(false)
        } else {
            RecordSleeve(name: title, tags: [], lifted: lifted)
        }
    }

    private func waveformPrint(_ peaks: [Float]) -> some View {
        Canvas { context, size in
            let side = min(size.width, size.height)
            context.fill(Path(CGRect(origin: .zero, size: size)), with: .color(StudioPalette.paper))
            let inset = side * 0.1
            let width = size.width - inset * 2
            let mid = size.height / 2
            let pitch = width / CGFloat(peaks.count)
            let bar = max(1, pitch * 0.62)
            let loudest = peaks.indices.max { peaks[$0] < peaks[$1] }
            for (index, peak) in peaks.enumerated() {
                let x = inset + (CGFloat(index) + 0.5) * pitch
                let height = max(side * 0.03, CGFloat(peak) * (size.height - inset * 2))
                let rect = CGRect(x: x - bar / 2, y: mid - height / 2, width: bar, height: height)
                let played = progress.map { Double(index) / Double(peaks.count) < $0 } ?? false
                let ink = played || (progress == nil && index == loudest) ? StudioPalette.cobalt : StudioPalette.backdrop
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
    }
}
