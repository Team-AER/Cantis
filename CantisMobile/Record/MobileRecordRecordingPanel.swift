import SwiftUI

/// The recording just kept, or one chosen from Earlier recordings: its name, its waveform with the part to keep held
/// between two handles, and playback of that part.
struct MobileRecordRecordingPanel: View {
    @Bindable var room: MobileRecordRoom
    let recording: MobilePersonalRecording
    var focus: FocusState<MobileComposeField?>.Binding

    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var typeSize
    @State private var name = ""
    @FocusState private var naming: Bool

    private var player: MobilePlayer { room.player }
    private var playing: Bool { player.url == room.recordingURL && player.isPlaying }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 2) {
                TextField("Recording name", text: $name, axis: .vertical)
                    .font(.system(sizeClass == .regular ? .largeTitle : .title, design: .serif).italic())
                    .lineLimit(1...3)
                    .submitLabel(.done)
                    .focused($naming)
                    .onSubmit { commitName() }
                    .onChange(of: naming) { _, now in if !now { commitName() } }
                    .onChange(of: name) { _, text in
                        // A return in the vertical field ends naming rather than starting a second line.
                        if text.contains("\n") {
                            name = text.replacingOccurrences(of: "\n", with: "")
                            naming = false
                        }
                    }
                    .accessibilityHint("Renames the recording in Library.")
                    .accessibilityIdentifier("record-name")
                Text(details)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            waveformCard
        }
        .onAppear { name = recording.title }
        .onChange(of: recording.title) { _, title in if !naming { name = title } }
    }

    private var details: String {
        let when = Date.now.timeIntervalSince(recording.createdAt) < 90 ? "Just now" : MobileRecordSleeve.when(recording.createdAt)
        return [when, MobileRecordRoom.clock(recording.duration), "kept in Library"].joined(separator: " · ")
    }

    private func commitName() {
        let text = name
        Task { await room.rename(to: text) }
    }

    private var waveformCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            MobileRecordTrimmer(peaks: room.peaks, duration: recording.duration, trim: room.trim,
                                playhead: room.previewPosition.map { $0 + room.trim.lowerBound }) { edge, seconds in
                focus.wrappedValue = nil
                room.moveTrim(edge, to: seconds)
            }
            // The part being cut for a take stays as it is until the cut is done.
            .disabled(room.preparing || room.isRendering)
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) {
                    transport
                    Spacer(minLength: 8)
                    hint
                }
                VStack(alignment: .leading, spacing: 8) {
                    transport
                    hint
                }
            }
        }
        .padding(14)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
        .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
    }

    private var transport: some View {
        HStack(spacing: 12) {
            MobileRecordPlayButton(playing: playing, label: playing ? "Pause the recording" : "Play the recording") {
                do { try room.previewRecording() } catch { room.message = error.localizedDescription }
            }
            Text(MobileRecordRoom.clock(room.previewPosition ?? 0))
                .font(.title2.weight(.light).monospacedDigit())
                .accessibilityLabel("Position")
                .accessibilityValue("\(Int(room.previewPosition ?? 0)) seconds")
        }
    }

    private var hint: some View {
        Text("Drag the ends to trim · \(MobileRecordRoom.clock(room.kept)) kept")
            .font(.footnote)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityLabel("Drag the ends to trim. \(Int(room.kept.rounded(.down))) seconds kept.")
    }
}

/// The cobalt round play button the room's cards share.
struct MobileRecordPlayButton: View {
    let playing: Bool
    let label: String
    let action: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Button(action: action) {
            Image(systemName: playing ? "pause.fill" : "play.fill")
                .font(.body.weight(.semibold))
                .foregroundStyle(.white)
                .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                .frame(width: 44, height: 44)
                .background(StudioPalette.cobalt, in: Circle())
                .contentShape(Circle())
        }
        .buttonStyle(MobileRecordPressStyle())
        .accessibilityLabel(label)
    }
}
