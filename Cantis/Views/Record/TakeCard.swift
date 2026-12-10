import AppKit
import SwiftData
import SwiftUI
import UniformTypeIdentifiers

/// The take reimagined from the recording: its progress while it renders, then a player that switches between the
/// recording and the take at the same place in the music.
struct TakeCard: View {
    let room: RecordRoomViewModel
    let addToMix: (GeneratedTrack) -> Void

    @Environment(PlayerViewModel.self) private var player
    @Environment(SettingsViewModel.self) private var settings
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    /// The card's scroll anchor, for bringing it into view.
    static let anchor = "record-take-card"

    private var draft: GenerationViewModel { room.draft }

    private enum Face: Equatable { case rendering, failed(String), take(UUID) }

    private var face: Face? {
        if room.isRendering { return .rendering }
        if case .failed(let message) = draft.state, room.recording != nil { return .failed(message) }
        if let take = room.take, !take.isDeleted, take.modelContext != nil { return .take(take.id) }
        return nil
    }

    var body: some View {
        Group {
            if let face {
                VStack(alignment: .leading, spacing: 12) {
                    switch face {
                    case .rendering: rendering
                    case .failed(let message): failed(message)
                    case .take: take
                    }
                }
                .padding(14)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(StudioPalette.backdrop, in: .rect(cornerRadius: 12))
                .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.rule, lineWidth: 1) }
                .transition(reduceMotion ? .opacity : .opacity.combined(with: .offset(y: 12)))
            }
        }
        .id(Self.anchor)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: face)
    }

    private func title(_ number: Int) -> some View {
        Text("Take \(number)")
            .font(.system(size: 20, design: .serif).italic())
            .contentTransition(.numericText())
    }

    private var nextNumber: Int { room.recording.map { room.takeCount($0.id) + 1 } ?? 1 }

    // MARK: Rendering

    private var rendering: some View {
        VStack(alignment: .leading, spacing: 12) {
            title(nextNumber)
            StudioRenderStatus(phase: room.preparing ? "Preparing" : (draft.progressMessage.isEmpty ? "Preparing" : draft.progressMessage),
                               fraction: draft.progress, indeterminate: room.preparing || draft.progressIsIndeterminate)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("record-render-progress")
    }

    // MARK: Failed

    private func failed(_ message: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            title(nextNumber)
            Label(message, systemImage: "exclamationmark.circle")
                .foregroundStyle(StudioPalette.pink)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
            HStack(spacing: 8) {
                Button("Try again") { Task { await room.reimagine() } }
                    .buttonStyle(.studioSecondary)
                    .disabled(room.reimagineHint != nil)
                Button("Dismiss", action: room.dismissRenderFailure)
                    .buttonStyle(.plain)
                    .foregroundStyle(StudioPalette.ink)
            }
            .fixedSize()
        }
    }

    // MARK: Take

    @ViewBuilder private var take: some View {
        if let take = room.take {
            let playing = room.loaded == room.listening && room.isPlaying
            HStack(alignment: .center) {
                title(room.takeNumber)
                Spacer(minLength: 8)
                StudioSwitch(label: "Listen to", options: [.init(value: RecordRoomViewModel.Source.recording, title: "Recording"),
                                                           .init(value: .take, title: "Take")],
                             selection: Binding(get: { room.listening }, set: { room.switchListening(to: $0) }))
            }
            RecordWaveform(peaks: shownPeaks, playhead: playhead)
                .frame(height: 44)
                .contentShape(.rect)
                .overlay {
                    GeometryReader { proxy in
                        Color.clear.contentShape(.rect).onTapGesture { location in
                            room.seekListening(to: Double(location.x / max(1, proxy.size.width)))
                        }
                    }
                }
                .animation(reduceMotion ? nil : StudioMotion.quick, value: room.listening)
            HStack(spacing: 10) {
                Button(action: room.toggleListening) {
                    Image(systemName: playing ? "pause.fill" : "play.fill")
                        .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                        .font(.system(size: 12, weight: .bold))
                        .frame(width: 34, height: 34)
                        .contentShape(Circle())
                }
                .buttonStyle(TransportButtonStyle())
                .accessibilityLabel(playing ? "Pause" : (room.listening == .take ? "Play the take" : "Play the recording"))
                .help(playing ? "Pause" : "Play")
                Text(RecordRoomViewModel.clock(elapsed))
                    .font(.system(size: 18, weight: .light).monospacedDigit())
                    .accessibilityLabel("Position")
                Spacer(minLength: 8)
                Button("Add to mix") {
                    room.stopListening()
                    addToMix(take)
                }
                .buttonStyle(.studioSecondary)
                .fixedSize()
                .help("Open Mix with this take on a new lane")
                Button("Export") { export(take) }
                    .buttonStyle(.studioSecondary)
                    .fixedSize()
                    .disabled(take.audioFilePath == nil || player.exportingTrack != nil)
                    .help("Export \(settings.defaultExportFormat == .stored ? "as stored" : "as " + settings.defaultExportFormat.title) (set the format in Settings)")
            }
            if let export = player.lastExport, export.trackID == take.id, case .success(let url) = export.result {
                HStack {
                    Label("Exported " + url.lastPathComponent, systemImage: "checkmark.circle").lineLimit(1)
                    Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                        .buttonStyle(.link)
                }
                .font(.caption)
                .foregroundStyle(.secondary)
            }
        }
    }

    /// The take's own waveform, or the kept part of the recording's when the switch is on the recording.
    private var shownPeaks: [Float] {
        guard room.listening == .recording, let recording = room.recording, recording.duration > 0, !room.peaks.isEmpty else {
            return room.takePeaks
        }
        let count = room.peaks.count
        let first = min(count - 1, Int(room.trimStart / recording.duration * Double(count)))
        let last = max(first + 1, min(count, Int((room.trimEnd / recording.duration * Double(count)).rounded(.up))))
        return Array(room.peaks[first..<last])
    }

    /// Seconds into what the switch plays: the kept part counts from its start.
    private var elapsed: TimeInterval {
        guard room.loaded == room.listening else { return 0 }
        return room.listening == .recording ? max(0, room.position - room.trimStart) : room.position
    }

    private var playhead: Double? {
        guard room.loaded == room.listening else { return nil }
        let length = room.listening == .recording ? room.keptLength : room.audition.duration
        return length > 0 ? elapsed / length : nil
    }

    private func export(_ take: GeneratedTrack) {
        let format = settings.defaultExportFormat
        let panel = NSSavePanel()
        let fileExtension = format.fileExtension(for: URL(fileURLWithPath: take.audioFilePath ?? ""))
        panel.nameFieldStringValue = MixSessionStore.exportName(take.title) + "." + fileExtension
        panel.canCreateDirectories = true
        panel.allowedContentTypes = [UTType(filenameExtension: fileExtension) ?? .audio]
        guard panel.runModal() == .OK, let destination = panel.url else { return }
        player.export(take, to: destination, format: format)
    }
}
