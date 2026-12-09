import SwiftUI

/// The take reimagined from the recording. While it renders, its sleeve prints and its record turns (Compose's
/// pressing), with the progress and Stop beneath. Once it is ready, the Recording / Take switch compares the two at
/// the same place, and Try another renders a new take from the same part with the same brief.
struct MobileRecordTake: View {
    @Bindable var room: MobileRecordRoom
    let take: RenderMeasurement
    /// The pressing's height.
    let heroHeight: CGFloat
    /// Laid out beside the brief on iPad, where the take has a heading of its own instead of the back link.
    let inColumn: Bool
    let openModels: () -> Void
    let addToMix: (URL) -> Void

    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// The furthest the render has got, so the bar and the print never fall back.
    @State private var reached = 0.0
    @State private var peaks: [URL: [Float]] = [:]
    @State private var failure: String?

    private var studio: MobileStudio { room.studio }
    private var player: MobilePlayer { room.player }
    private var rendering: Bool { room.isRendering }
    private var activity: MobileRenderActivity? {
        rendering ? MobileRenderActivity(studio.renderProgress, cancelling: studio.cancelling) : nil
    }

    private var stage: MobileRenderHero.Stage {
        if rendering { return studio.cancelling ? .stopped : .pressing }
        return take.status == .complete ? .pressed : .stopped
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            if inColumn { heading }
            MobileRenderHero(name: take.libraryTitle, tags: take.libraryTags, cover: take.coverURL,
                             progress: stage == .pressed ? 1 : reached, stage: stage)
                .frame(height: heroHeight)
                .frame(maxWidth: .infinity)
                .accessibilityElement()
                .accessibilityLabel(rendering ? "The take’s sleeve, printing" : "The finished take’s sleeve and record")
            if !inColumn { titleBlock }
            Group {
                if rendering {
                    progressCard
                } else if take.status == .complete {
                    listenCard
                    actions
                    Text("Kept in Library with the recording it came from.")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .frame(maxWidth: .infinity)
                } else {
                    endedCard
                }
            }
            .transition(.opacity)
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout, value: rendering)
        .onChange(of: activity?.fraction, initial: true) { _, fraction in
            if let fraction { reached = max(reached, min(fraction, 0.999)) }
        }
        .onChange(of: take.id) { reached = 0 }
    }

    // MARK: Words

    private var heading: some View {
        HStack(alignment: .firstTextBaseline) {
            Text("Take \(room.takeNumber)")
                .font(.system(.title2, design: .serif).italic())
                .accessibilityAddTraits(.isHeader)
            Spacer(minLength: 8)
            MobileRecordShare(take: take)
        }
    }

    private var titleBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(take.libraryTitle)
                .font(.system(.title2, design: .serif).italic())
                .lineLimit(typeSize.isAccessibilitySize ? 6 : 3)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
            Text(details)
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
    }

    private var details: String {
        var parts: [String] = []
        if let title = room.recording?.title { parts.append("From \(title)") }
        parts.append(MobileRecordRoom.clock(take.takeSeconds))
        parts.append("take \(room.takeNumber)")
        return parts.joined(separator: " · ")
    }

    // MARK: Rendering

    private var progressCard: some View {
        let percentage = reached.formatted(.percent.precision(.fractionLength(0)))
        return VStack(alignment: .leading, spacing: 12) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .firstTextBaseline, spacing: 10) {
                    progressTitle
                    Spacer(minLength: 8)
                    remaining(percentage)
                }
                VStack(alignment: .leading, spacing: 4) {
                    progressTitle
                    remaining(percentage)
                }
            }
            ProgressView(value: reached)
                .tint(StudioPalette.cobalt)
                .animation(reduceMotion ? nil : MobileStudioMotion.progress, value: reached)
                .accessibilityLabel("Render progress")
                .accessibilityValue(percentage)
            Button("Stop") { room.stopTake() }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .disabled(studio.cancelling)
                .accessibilityHint("Stops the take and returns to the brief.")
                .accessibilityIdentifier("record-stop-take")
        }
        .modifier(MobileRecordCard())
    }

    private var progressTitle: some View {
        Text(studio.cancelling ? "Stopping" : "Reimagining your recording")
            .font(.subheadline.weight(.semibold))
            .contentTransition(.opacity)
    }

    private func remaining(_ percentage: String) -> some View {
        Text(Self.estimate(elapsed: take.elapsed, fraction: activity?.fraction) ?? activity?.title ?? percentage)
            .font(.subheadline.monospacedDigit())
            .foregroundStyle(.secondary)
            .contentTransition(.opacity)
            .animation(MobileStudioMotion.fade, value: activity?.title)
    }

    /// Time left, from how long the render has taken to reach `fraction`, once that says enough to be honest.
    static func estimate(elapsed: TimeInterval, fraction: Double?) -> String? {
        guard let fraction, fraction >= 0.08, fraction < 0.98, elapsed >= 3 else { return nil }
        let left = elapsed * (1 - fraction) / fraction
        switch left {
        case ..<10: return "a few seconds left"
        case ..<55: return "about \(Int((left / 5).rounded()) * 5) seconds left"
        case ..<90: return "about a minute left"
        default: return "about \(Int((left / 60).rounded())) minutes left"
        }
    }

    // MARK: Ready

    private var listenCard: some View {
        let url = room.url(for: room.side)
        let loaded = url != nil && player.url == url
        let position = room.listeningPosition ?? 0
        let duration = loaded ? player.duration : take.takeSeconds
        return VStack(alignment: .leading, spacing: 12) {
            MobileStudioSegments(.view) {
                ForEach([MobileRecordRoom.Side.recording, .take], id: \.self) { side in
                    let selected = side == room.side
                    Button {
                        Task {
                            do { try await room.listen(to: side) } catch { failure = error.localizedDescription }
                        }
                    } label: {
                        Text(side == .recording ? "Recording" : "Take")
                            .padding(.horizontal, 12)
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(MobileStudioSegmentStyle(selected: selected))
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
            .accessibilityLabel("Listen to")
            .accessibilityIdentifier("record-listen-switch")
            MobileRecordListenWave(peaks: url.flatMap { peaks[$0] } ?? [],
                                   progress: loaded && duration > 0 ? position / duration : nil,
                                   played: room.side == .take ? StudioPalette.ink : StudioPalette.pink) { fraction in
                guard let url else { return }
                do { try player.seek(to: fraction * (loaded ? player.duration : take.takeSeconds), in: url) }
                catch { failure = error.localizedDescription }
            }
            .accessibilityHidden(true)
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) {
                    transport(loaded: loaded, position: position)
                    Spacer(minLength: 8)
                    keepsPlace
                }
                VStack(alignment: .leading, spacing: 8) {
                    transport(loaded: loaded, position: position)
                    keepsPlace
                }
            }
            if let failure {
                Text(failure).font(.footnote).foregroundStyle(StudioPalette.pink)
            }
        }
        .modifier(MobileRecordCard())
        .task(id: url) {
            guard let url, peaks[url] == nil else { return }
            let read = await MobilePreviewWaveform.read(from: url)
            if !Task.isCancelled { peaks[url] = read }
        }
    }

    private func transport(loaded: Bool, position: TimeInterval) -> some View {
        let playing = loaded && player.isPlaying
        return HStack(spacing: 12) {
            MobileRecordPlayButton(playing: playing, label: playing ? "Pause" : room.side == .take ? "Play the take" : "Play the recording") {
                Task {
                    do { try await room.toggleListening() } catch { failure = error.localizedDescription }
                }
            }
            Text(MobileRecordRoom.clock(position))
                .font(.title2.weight(.light).monospacedDigit())
                .accessibilityLabel("Position")
                .accessibilityValue("\(Int(position)) seconds")
        }
    }

    private var keepsPlace: some View {
        Text("Switching keeps your place")
            .font(.footnote)
            .foregroundStyle(.secondary)
    }

    private var actions: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                tryAnother.frame(maxWidth: .infinity)
                addToMixButton.frame(maxWidth: .infinity)
            }
            VStack(spacing: 10) {
                tryAnother.frame(maxWidth: .infinity)
                addToMixButton.frame(maxWidth: .infinity)
            }
        }
    }

    private var tryAnother: some View {
        Button {
            Task { await room.reimagine(openModels: openModels) }
        } label: {
            Text(room.needsSetup ? "Set up model" : "Try another").frame(maxWidth: .infinity, minHeight: 32)
        }
        .buttonStyle(MobileStudioButtonStyle(.primary))
        .disabled(!room.canReimagine)
        .accessibilityHint("Renders a new take from the same part of the recording, with the same brief.")
        .accessibilityIdentifier("record-try-another")
    }

    private var addToMixButton: some View {
        Button {
            addToMix(take.audio)
        } label: {
            Text("Add to mix").frame(maxWidth: .infinity, minHeight: 32)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .disabled(studio.active != nil || !MobileLibraryStore.hasFile(at: take.audio))
        .accessibilityIdentifier("record-add-to-mix")
    }

    // MARK: Ended without a take

    private var endedCard: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(endedTitle, systemImage: take.status.librarySymbol)
                .font(.headline)
            Text(endedReason)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 10) { endedActions }
                VStack(alignment: .leading, spacing: 10) { endedActions }
            }
        }
        .modifier(MobileRecordCard())
        .accessibilityIdentifier("record-take-ended")
    }

    @ViewBuilder private var endedActions: some View {
        Button("Try again") { Task { await room.reimagine(openModels: openModels) } }
            .buttonStyle(MobileStudioButtonStyle(.primary))
            .disabled(!room.canReimagine)
        Button("Back to the brief") { room.backToBrief() }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
    }

    private var endedTitle: String {
        switch take.status {
        case .failed: "Couldn’t finish"
        case .interrupted: "Interrupted"
        case .cancelled: "Stopped"
        default: take.status.libraryTitle
        }
    }

    /// Compose's words for the same outcomes.
    private var endedReason: String {
        switch take.status {
        case .interrupted:
            return "The take stopped when Cantis left the screen. Your recording and brief are kept."
        case .cancelled:
            return "The take was stopped. Your recording and brief are kept."
        default:
            var words = [take.error ?? "Something went wrong while rendering."]
            if let advice = studio.recordMessage, !words.contains(advice) {
                words.append(advice)
            } else if take.error?.contains("memory limit") == true {
                words.append(take.preset == .short ? "Your brief is saved. Reopen Cantis to try this take again."
                             : "Try a clip of 15 seconds or less.")
            }
            return words.joined(separator: " ")
        }
    }
}

/// Shares the finished take's audio, or saves it to Files, through the system's share sheet.
struct MobileRecordShare: View {
    let take: RenderMeasurement

    var body: some View {
        if take.status == .complete, MobileLibraryStore.hasFile(at: take.audio) {
            ShareLink(item: take.audio, preview: SharePreview(take.libraryTitle)) {
                Image(systemName: "square.and.arrow.up")
                    .font(.body.weight(.medium))
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .foregroundStyle(StudioPalette.ink)
            .hoverEffect(.highlight)
            .accessibilityLabel("Share the take")
            .accessibilityIdentifier("record-share")
        }
    }
}

/// The room's cards: a panel with the studio's rule round it.
struct MobileRecordCard: ViewModifier {
    func body(content: Content) -> some View {
        content
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
            .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
    }
}
