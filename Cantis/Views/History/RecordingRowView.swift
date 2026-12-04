import SwiftUI

/// A recording in Library: its waveform sleeve doubles as the play button.
struct RecordingRowView: View {
    let recording: LibraryRecording
    let audio: URL
    let peaks: [Float]?
    let showsTime: Bool
    let available: Bool
    let togglePlayback: () -> Void

    @Environment(PlayerViewModel.self) private var player
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovered = false

    private var loaded: Bool { player.loadedPath == audio.path }
    private var playing: Bool { loaded && player.isPlaying }

    var body: some View {
        HStack(spacing: 14) {
            Button(action: togglePlayback) {
                ZStack(alignment: .bottomTrailing) {
                    RecordingSleeve(title: recording.title, peaks: peaks,
                                    progress: loaded && player.duration > 0 ? player.progress : nil,
                                    lifted: hovered || playing)
                    Image(systemName: playing ? "pause.fill" : "play.fill")
                        .font(.caption2.weight(.bold))
                        .imageScale(.small)
                        .foregroundStyle(.primary)
                        .frame(width: 17, height: 17)
                        .background(playing ? StudioPalette.pink : StudioPalette.cobalt, in: Circle())
                        .overlay { Circle().strokeBorder(.primary.opacity(0.35), lineWidth: 0.6) }
                        .padding(2)
                        .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                }
                .frame(width: 44, height: 44)
                .contentShape(.rect(cornerRadius: 4))
            }
            .buttonStyle(.plain)
            .disabled(!available)
            .help(playing ? "Pause" : "Play")
            // The row offers Play or pause as a VoiceOver action, so its label stays the recording's own.
            .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: 4) {
                Text(recording.title).font(.headline).lineLimit(1).truncationMode(.middle)
                Group {
                    if !available {
                        Label("Audio file missing", systemImage: "waveform.slash")
                    } else if showsTime {
                        Text(recording.createdAt, format: .dateTime.month(.abbreviated).day().year().hour().minute())
                    } else {
                        Text(recording.createdAt, format: .dateTime.month(.abbreviated).day().year())
                    }
                }
                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
            Spacer(minLength: 0)
            Text(Duration.seconds(recording.duration).formatted(.time(pattern: .minuteSecond)))
                .font(.callout.monospacedDigit())
                .foregroundStyle(.secondary)
                .accessibilityLabel(Duration.seconds(recording.duration).formatted(.units(allowed: [.minutes, .seconds])))
        }
        .padding(.vertical, 9)
        .contentShape(Rectangle())
        .onHover { hovered = $0 }
        .accessibilityElement(children: .combine)
        .accessibilityValue(playing ? "Playing" : "")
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
                .animation(reduceMotion ? nil : .spring(duration: 0.36, bounce: 0.12), value: lifted)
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
