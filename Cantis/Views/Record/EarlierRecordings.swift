import SwiftUI

/// Recordings from Library, newest first, to bring back onto the card and reimagine again.
struct EarlierRecordings: View {
    let room: RecordRoomViewModel

    @Environment(RecordingLibraryViewModel.self) private var recordings
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var shown: [LibraryRecording] {
        Array(recordings.available
            .filter { $0.id != room.recording?.id }
            .sorted { $0.createdAt > $1.createdAt }
            .prefix(6))
    }

    var body: some View {
        if !shown.isEmpty {
            VStack(alignment: .leading, spacing: 10) {
                Text("Earlier recordings")
                    .font(.system(size: 20, design: .serif).italic())
                    .accessibilityAddTraits(.isHeader)
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 168), spacing: 12)], alignment: .leading, spacing: 12) {
                    ForEach(shown) { recording in
                        EarlierRecordingButton(recording: recording, peaks: recordings.waveforms[recording.id],
                                               takes: room.takeCount(recording.id)) {
                            withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout) { room.load(recording) }
                        }
                        .disabled(room.isRecording || room.isRendering || room.holdsUnkeptRecording)
                        .onAppear { recordings.loadWaveform(for: recording) }
                    }
                }
            }
            .animation(reduceMotion ? nil : StudioMotion.layout, value: shown.map(\.id))
        }
    }
}

private struct EarlierRecordingButton: View {
    let recording: LibraryRecording
    let peaks: [Float]?
    let takes: Int
    let action: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.isEnabled) private var isEnabled
    @State private var hovered = false

    private var length: String { RecordRoomViewModel.clock(recording.duration) }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 10) {
                RecordingSleeve(title: recording.title, peaks: peaks, lifted: hovered && isEnabled)
                    .frame(width: 34, height: 34)
                VStack(alignment: .leading, spacing: 2) {
                    Text(recording.title)
                        .font(.system(size: 13, weight: .semibold))
                        .lineLimit(1)
                    // The details shorten to fit a narrow cell, the take count last to go.
                    ViewThatFits(in: .horizontal) {
                        Text("\(RecordRoomViewModel.when(recording.createdAt)) · \(length) · \(RecordRoomViewModel.takes(takes))")
                        Text("\(length) · \(RecordRoomViewModel.takes(takes))")
                        Text(length)
                    }
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 10)
            .frame(height: 56)
            .background(.white.opacity(hovered && isEnabled ? 0.05 : 0), in: .rect(cornerRadius: 10))
            .overlay {
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(hovered && isEnabled ? StudioPalette.ink.opacity(0.6) : StudioPalette.rule, lineWidth: 1)
            }
            .contentShape(.rect(cornerRadius: 10))
        }
        .buttonStyle(.plain)
        .opacity(isEnabled ? 1 : 0.5)
        .onHover { hovered = $0 }
        .animation(reduceMotion ? nil : StudioMotion.hover, value: hovered)
        .help("Put \(recording.title) on the card")
        .accessibilityLabel(recording.title)
        .accessibilityValue("\(RecordRoomViewModel.clock(recording.duration)), \(RecordRoomViewModel.takes(takes))")
    }
}
