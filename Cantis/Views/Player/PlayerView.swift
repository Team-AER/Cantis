import AppKit
import SwiftData
import SwiftUI
import UniformTypeIdentifiers

enum PlayerTime {
    static func string(_ seconds: Double) -> String {
        guard seconds.isFinite else { return "—" }
        // Subtracting two trim positions can put a whole-second loop just below its boundary.
        let nearest = seconds.rounded()
        let elapsed = abs(seconds - nearest) < 1e-9 ? nearest : seconds.rounded(.down)
        guard let time = Int(exactly: max(0, elapsed)) else { return "—" }
        return String(format: "%lld:%02lld", time / 60, time % 60)
    }
}

struct PlayerView: View {
    let track: GeneratedTrack
    /// A narrow window docks the player as a strip under the page.
    var docked = false
    let addToMix: (GeneratedTrack) -> Void

    @Environment(PlayerViewModel.self) private var viewModel
    @Environment(SettingsViewModel.self) private var settings
    @Environment(GenerationViewModel.self) private var generation
    @Environment(StudioIntelligence.self) private var intelligence
    @Environment(\.modelContext) private var modelContext
    @Environment(\.undoManager) private var undoManager
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    @State private var display: SignalDisplay = .waveform
    /// The take's jacket travels between the header and the cover stage.
    @Namespace private var jacket

    private enum SignalDisplay: String, CaseIterable {
        case waveform = "Waveform"
        case spectrum = "Spectrum"
    }

    private var isLoaded: Bool {
        track.audioFilePath != nil && track.audioFilePath == viewModel.loadedPath && viewModel.duration > 0
    }

    private var isPlaying: Bool { isLoaded && viewModel.isPlaying }

    private static let stageAnchor = "cover-stage"

    /// The cover session for this take, while its jacket is on the stage.
    private var coverSession: TakeCoverSession? {
        intelligence.session.flatMap { $0.take == track.id ? $0 : nil }
    }

    /// Image Playground is drawing this take's cover in the stage.
    private var drawsInPlayground: Bool {
        coverSession?.phase == .choosing && intelligence.artist.route == .playground
    }

    var body: some View {
        ScrollViewReader { reader in
            ScrollView {
                Group {
                    if drawsInPlayground, let coverSession {
                        // Image Playground has one size: the stage is all the player shows, so its Done is in view.
                        TakeCoverStage(track: track, session: coverSession, jacket: jacket)
                            .id(Self.stageAnchor)
                            .padding(docked ? 16 : 20)
                            .transition(.opacity)
                    } else if docked {
                        strip
                    } else {
                        panel
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: drawsInPlayground)
            }
            .onChange(of: coverSession?.id) { _, session in
                // The cover stage is taller than the space under the header, Image Playground most of all: the
                // player glides up to it as it opens.
                guard session != nil else { return }
                Task {
                    try? await Task.sleep(for: .milliseconds(450))
                    withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout) {
                        reader.scrollTo(Self.stageAnchor, anchor: .top)
                    }
                }
            }
        }
        .foregroundStyle(.white)
        .background(StudioPalette.panel)
        .environment(\.colorScheme, .dark)
        .tint(StudioPalette.cobalt)
        .task(id: track.id) {
            viewModel.load(track: track)
        }
    }

    private var panel: some View {
        VStack(alignment: .leading, spacing: 22) {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Label("Playback", systemImage: "waveform")
                        .font(.callout.weight(.medium))
                        .foregroundStyle(StudioPalette.ink)
                    Spacer()
                    Text(track.format.uppercased())
                        .font(.caption.monospaced().weight(.medium))
                        .foregroundStyle(.secondary)
                }
                header.padding(.top, 6)
            }
            if let coverSession {
                TakeCoverStage(track: track, session: coverSession, jacket: jacket)
                    .id(Self.stageAnchor)
                    .transition(stageTransition)
            }
            notices
            instrument
            takeActions
            drawnCoverSuggestion
            secondaryControls
            Divider()
            details
        }
        .padding(20)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.travel, value: coverSession?.id)
    }

    /// The stage opens below the header as the jacket travels onto it, and closes as the jacket travels home.
    private var stageTransition: AnyTransition {
        reduceMotion ? .opacity : .asymmetric(insertion: .opacity.combined(with: .offset(y: -10)), removal: .opacity)
    }

    /// The docked strip keeps the transport beside the title and controls, and
    /// scrolls to the brief.
    private var strip: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .top, spacing: 20) {
                VStack(alignment: .leading, spacing: 12) {
                    header
                    notices
                    takeActions
                    drawnCoverSuggestion
                    secondaryControls
                }
                .frame(width: 260)
                instrument
            }
            if let coverSession {
                TakeCoverStage(track: track, session: coverSession, jacket: jacket)
                    .transition(stageTransition)
            }
            Divider()
            details
        }
        .padding(16)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.travel, value: coverSession?.id)
    }

    private var header: some View {
        HStack(alignment: .center, spacing: docked ? 12 : 16) {
            ZStack {
                // While the cover stage is open the jacket is up there; its place in the header waits for it.
                if coverSession == nil {
                    RecordSleeve(name: track.title, tags: track.tags, lifted: isPlaying, cover: track.coverURL)
                        .modifier(SharedJacket(namespace: jacket, enabled: !reduceMotion))
                }
            }
            .frame(width: docked ? 44 : 55, height: docked ? 44 : 55)
            .padding(.trailing, 3)
            VStack(alignment: .leading, spacing: docked ? 3 : 5) {
                Text(track.title)
                    .font(.system(size: docked ? 21 : 27, weight: .medium, design: .serif).italic())
                    .lineLimit(docked ? 2 : nil)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityAddTraits(.isHeader)
                    .accessibilityIdentifier("track-title")
                Text(track.createdAt.formatted(date: .abbreviated, time: .shortened))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    @ViewBuilder private var notices: some View {
        if let error = viewModel.errorMessage {
            Label(error, systemImage: "exclamationmark.triangle")
                .foregroundStyle(StudioPalette.pink)
                .font(.callout)
        } else if track.audioFilePath == nil {
            Label("Audio file unavailable", systemImage: "waveform.slash")
                .font(.callout).foregroundStyle(.secondary)
        }
        if generation.state.isBusy {
            StudioRenderStatus(phase: generation.progressMessage, fraction: generation.progress)
                .accessibilityIdentifier("generation-progress")
        }
    }

    private var takeActions: some View {
        HStack(spacing: 8) {
            addToMixButton
            coverControl
        }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: coverSession == nil)
    }

    /// A quiet offer under a new take that got a studio print while it rendered because Image Playground can't draw
    /// unattended on this Mac: it says so, and opens the cover desk with Image Playground in it.
    @ViewBuilder private var drawnCoverSuggestion: some View {
        if intelligence.suggestsDrawnCover(for: track) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Image(systemName: "apple.intelligence")
                    .foregroundStyle(StudioPalette.ink)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 6) {
                    Text("Printed while it rendered. Image Playground can draw this take a cover with you here.")
                        .font(.system(size: 13, design: .serif).italic())
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 10) {
                        Button("Make an Apple Intelligence cover") {
                            intelligence.makeCover(for: track, in: modelContext, undoManager: undoManager)
                        }
                        .buttonStyle(.studioSecondary)
                        .accessibilityIdentifier("player-drawn-cover")
                        Button("Not now") { intelligence.dismissDrawnCoverSuggestion(for: track) }
                            .buttonStyle(.plain)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                }
            }
            .transition(.opacity)
        }
    }

    private var addToMixButton: some View {
        Button("Add to Mix", systemImage: "slider.horizontal.3") { addToMix(track) }
            .buttonStyle(.studioSecondary)
            .fixedSize()
            .disabled(track.audioFilePath == nil)
            .accessibilityIdentifier("player-add-to-mix")
            .help("Open Mix and add this recording to the current mix")
    }

    /// The Cover menu: make one with Apple Intelligence where it can here, choose an image from Finder or Photos,
    /// share the cover, or go back to the printed sleeve. Only what can work here is offered.
    @ViewBuilder private var coverControl: some View {
        if coverSession == nil, track.audioFilePath != nil {
            let actions = intelligence.coverActions(hasCover: track.coverURL != nil)
            Menu {
                TakeCoverMenuItems(track: track, actions: actions, perform: perform)
            } label: {
                Label("Cover", systemImage: "photo.artframe")
            }
            .menuStyle(.button)
            .buttonStyle(.studioSecondary)
            .menuIndicator(.hidden)
            .fixedSize()
            .help(track.coverURL == nil ? "Make or choose an album cover for this take" : "Change, share or remove this take’s cover")
            .accessibilityLabel("Cover")
            .accessibilityValue(track.coverURL == nil ? "Printed sleeve" : "Album cover")
            .accessibilityIdentifier("player-cover")
            .transition(.opacity)
        }
    }

    private func perform(_ action: TakeCoverAction) {
        switch action {
        case .make, .replace: intelligence.makeCover(for: track, in: modelContext, undoManager: undoManager)
        case .chooseImage: intelligence.chooseImage(for: track, from: .files)
        case .choosePhoto: intelligence.chooseImage(for: track, from: .photos)
        case .remove: intelligence.removeCover(from: track, in: modelContext, undoManager: undoManager)
        }
    }

    @ViewBuilder private var details: some View {
        if !track.prompt.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text("Original brief").font(.callout.weight(.semibold))
                Text(track.prompt)
                    .font(.callout).lineSpacing(3).foregroundStyle(.secondary)
                    .textSelection(.enabled)
            }
        }
        if let seed = track.seed {
            Text("Seed \(String(seed))")
                .font(.caption.monospaced()).foregroundStyle(.secondary)
                .textSelection(.enabled)
        }
    }

    private var displayPicker: some View {
        StudioSwitch(label: "Signal display",
                     options: SignalDisplay.allCases.map { .init(value: $0, title: $0.rawValue) },
                     selection: $display, fontSize: 11)
    }

    private var instrument: some View {
        VStack(alignment: .leading, spacing: docked ? 12 : 18) {
            if !docked { displayPicker }

            ZStack {
                if display == .waveform {
                    WaveformView(duration: isLoaded ? viewModel.duration : 0,
                                 progress: isLoaded ? viewModel.progress : 0,
                                 samples: isLoaded ? viewModel.waveformSamples : [],
                                 onSeek: viewModel.seek(to:))
                        .id(track.id)
                        .transition(.opacity)
                } else {
                    PlaybackSpectrum(isLoaded: isLoaded)
                        .transition(.opacity)
                }
            }
            .frame(height: docked ? 72 : 106)
            .animation(reduceMotion ? nil : StudioMotion.quick, value: display)

            if display == .spectrum {
                StudioSlider("Playback position",
                             value: Binding(get: { isLoaded ? viewModel.progress : 0 }, set: { viewModel.seek(to: $0) }),
                             in: 0...1, style: .time,
                             valueText: "\(PlayerTime.string(isLoaded ? viewModel.currentTime : 0)) of \(PlayerTime.string(track.duration))")
                    .disabled(!isLoaded)
            }

            HStack(spacing: 10) {
                Button(action: viewModel.playPause) {
                    Image(systemName: isPlaying ? "pause.fill" : "play.fill")
                        .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                        .font(.system(size: 17, weight: .bold))
                        .frame(width: 43, height: 43)
                        .contentShape(Circle())
                }
                .buttonStyle(TransportButtonStyle())
                .keyboardShortcut(.space, modifiers: [])
                .accessibilityLabel(isPlaying ? "Pause" : "Play")
                .accessibilityIdentifier("play-pause-button")
                .help(isPlaying ? "Pause" : "Play")
                .disabled(!isLoaded)

                // Elapsed and total share one baseline, as on the take's page on iPhone and iPad.
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    Text(PlayerTime.string(isLoaded ? viewModel.currentTime : 0))
                        .font(.system(size: 23, weight: .medium)).monospacedDigit()
                        .accessibilityLabel("Elapsed time")
                        .accessibilityValue(PlayerTime.string(isLoaded ? viewModel.currentTime : 0))
                    Spacer(minLength: 0)
                    Text(PlayerTime.string(isLoaded ? viewModel.duration : track.duration))
                        .font(.system(size: 15, weight: .medium)).monospacedDigit()
                        .foregroundStyle(.secondary)
                        .accessibilityLabel("Total time")
                        .accessibilityValue(PlayerTime.string(isLoaded ? viewModel.duration : track.duration))
                }
                if docked { displayPicker.padding(.leading, 6) }
            }
        }
        .padding(14)
        .background(StudioPalette.backdrop, in: RoundedRectangle(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.rule) }
    }

    private var secondaryControls: some View {
        @Bindable var player = viewModel
        return VStack(spacing: 14) {
            HStack(spacing: 10) {
                Button {
                    player.isLooping.toggle()
                } label: {
                    Label {
                        Text("Loop")
                    } icon: {
                        // On, the loop is marked in ink, as the Sounds page marks its active version.
                        Image(systemName: player.isLooping ? "repeat.circle.fill" : "repeat")
                            .foregroundStyle(player.isLooping ? StudioPalette.ink : .white)
                            .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                    }
                }
                .buttonStyle(.studioSecondary)
                .fixedSize()
                .accessibilityValue(player.isLooping ? "On" : "Off")
                .accessibilityAddTraits(player.isLooping ? .isSelected : [])
                .help("Repeat this track")
                Spacer()
                Button(action: exportAudio) {
                    Label("Export", systemImage: "square.and.arrow.up")
                }
                .buttonStyle(.studioSecondary)
                .fixedSize()
                .disabled(track.audioFilePath == nil || viewModel.exportingTrack != nil)
                .help("Export \(settings.defaultExportFormat == .stored ? "as stored" : "as " + settings.defaultExportFormat.title) (set the format in Settings)")
            }
            if let exporting = viewModel.exportingTrack {
                let label = "Exporting " + (exporting.id == track.id ? "audio…" : "“" + exporting.title + "”…")
                if let progress = viewModel.exportProgress {
                    ProgressView(value: progress) { Text(label).lineLimit(1) }.progressViewStyle(.linear)
                } else {
                    ProgressView(label).controlSize(.small)
                }
            } else if let export = viewModel.lastExport {
                switch export.result {
                case .success(let url):
                    HStack {
                        Label("Exported " + url.lastPathComponent, systemImage: "checkmark.circle")
                            .lineLimit(1)
                        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
                            .buttonStyle(.link)
                    }.font(.caption)
                case .failure(let error):
                    Label(error.localizedDescription, systemImage: "exclamationmark.triangle")
                        .font(.callout).foregroundStyle(StudioPalette.pink)
                }
            }
            HStack(spacing: 12) {
                Image(systemName: volumeIconName).frame(width: 19)
                    .accessibilityHidden(true)
                StudioSlider("Volume", value: Binding(get: { Double(player.volume) }, set: { player.volume = Float($0) }),
                             in: 0...1, valueText: "\(Int((player.volume * 100).rounded())) percent",
                             identifier: "volume-slider")
                Text("\(Int((player.volume * 100).rounded()))%")
                    .monospacedDigit().frame(minWidth: 34, alignment: .trailing)
                    .accessibilityHidden(true)
            }
            .font(.caption).foregroundStyle(.secondary)
        }
    }

    private func exportAudio() {
        let format = settings.defaultExportFormat
        let panel = NSSavePanel()
        let fileExtension = format.fileExtension(for: URL(fileURLWithPath: track.audioFilePath ?? ""))
        panel.nameFieldStringValue = MixSessionStore.exportName(track.title) + "." + fileExtension
        panel.canCreateDirectories = true
        if let utType = UTType(filenameExtension: fileExtension) {
            panel.allowedContentTypes = [utType]
        } else {
            panel.allowedContentTypes = [.audio]
        }

        guard panel.runModal() == .OK, let destinationURL = panel.url else { return }

        viewModel.export(track, to: destinationURL, format: format)
    }

    private var volumeIconName: String {
        switch viewModel.volume {
        case ..<0.001: "speaker.slash.fill"
        case ..<0.34: "speaker.wave.1.fill"
        case ..<0.67: "speaker.wave.2.fill"
        default: "speaker.wave.3.fill"
        }
    }

}

private struct TransportButtonStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.isEnabled) private var enabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .foregroundStyle(.white)
            .background(StudioPalette.cobalt, in: Circle())
            .overlay { Circle().strokeBorder(.white.opacity(0.24)) }
            .opacity(enabled ? 1 : 0.45)
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.93 : 1)
            .brightness(configuration.isPressed ? -0.08 : 0)
            .animation(reduceMotion ? nil : StudioMotion.tapBounce, value: configuration.isPressed)
    }
}

private struct PlaybackSpectrum: View {
    let isLoaded: Bool

    @Environment(PlayerViewModel.self) private var player
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var sampledBands: [Float] = []

    var body: some View {
        SpectrumAnalyzerView(magnitudes: isLoaded && player.isPlaying ? (reduceMotion ? sampledBands : player.spectrumBins) : [])
            .onChange(of: reduceMotion ? Int(player.currentTime) : 0, initial: true) { _, _ in
                if reduceMotion { sampledBands = player.spectrumBins }
            }
    }
}
