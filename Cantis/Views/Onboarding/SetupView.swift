import SwiftUI

struct SetupView: View {
    /// The tour's width. A narrow window passes less, down to 680 pt.
    var width: CGFloat = 778

    @Environment(\.dismiss) private var dismiss
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(MusicEditorViewModel.self) private var editor
    @Environment(PlayerViewModel.self) private var player
    @Environment(SidebarViewModel.self) private var sidebar
    @State private var piano = OnboardingPiano()
    @State private var editing = false
    @State private var phraseStart = 0.0
    @State private var phraseLength = 8.0
    @State private var opening = false
    @State private var handoffError: String?
    @AccessibilityFocusState private var headingFocused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Label("Cantis", systemImage: "waveform")
                    .font(.system(size: 15, weight: .semibold))
                Spacer()
                Button { dismiss() } label: {
                    // The whole 28 pt square takes the click, not just the glyph.
                    Image(systemName: "xmark")
                        .font(.system(size: 13, weight: .semibold))
                        .frame(width: 28, height: 28)
                        .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Close tour")
                .help("Close tour (Esc)")
                .keyboardShortcut(.cancelAction)
                .accessibilityIdentifier("welcome-close").disabled(opening)
            }
            VStack(alignment: .leading, spacing: 8) {
                StudioTitle(lead: editing ? "Shape a" : "Welcome to", accent: editing ? "phrase." : "Cantis.", size: 42)
                    .accessibilityFocused($headingFocused)
                Text(instruction)
                    .font(.system(size: 14)).foregroundStyle(.white.opacity(0.83))
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(width: 330, alignment: .leading)
            }
            .padding(.top, 22)
            .frame(minHeight: 125, alignment: .topLeading)
            .padding(.bottom, 22)

            transport
            WelcomePhraseView(piano: piano, editing: editing, start: $phraseStart, length: $phraseLength,
                              onBeginInteraction: claimAudio)
                .padding(.top, 12)

            Rectangle().fill(.white.opacity(0.16)).frame(height: 1).padding(.vertical, 17)
            HStack(alignment: .center, spacing: 24) {
                OnboardingModelStep()
                if editing {
                    Button("Back", systemImage: "chevron.left") { setEditing(false) }
                        .buttonStyle(.plain).foregroundStyle(.white.opacity(0.78))
                        .accessibilityIdentifier("welcome-back").disabled(opening)
                }
                Button {
                    if editing { openEditor() } else { setEditing(true) }
                } label: {
                    HStack(spacing: 8) {
                        if opening { ProgressView().controlSize(.small) }
                        Text(actionTitle).font(.system(size: 13, weight: .semibold))
                        if !opening { Image(systemName: editing ? "arrow.up.right" : "arrow.right") }
                    }
                    .fixedSize().padding(.horizontal, 16).frame(height: 36)
                    .foregroundStyle(.black).background(Color(white: 0.95), in: Capsule())
                }
                .buttonStyle(.plain).keyboardShortcut(.defaultAction)
                .disabled(opening || (editing && (editor.busy || OnboardingPiano.sampleURL == nil || piano.duration == 0)))
                .accessibilityIdentifier(editing ? "welcome-open-editor" : "welcome-try-edit")
            }
            if let message = handoffError ?? piano.errorMessage {
                Text(message).font(.callout).foregroundStyle(.orange).textSelection(.enabled)
                    .padding(.top, 8)
            }
        }
        .padding(.horizontal, 30).padding(.top, 15).padding(.bottom, 22)
        .frame(width: min(778, max(680, width)))
        .background { PianoSoundField(piano: piano) }
        .background(StudioPalette.backdrop)
        .preferredColorScheme(.dark)
        .interactiveDismissDisabled(opening)
        .onKeyPress(.space) { guard !opening else { return .ignored }; toggleSound(); return .handled }
        .task {
            // The sonata waits for the visitor: it starts from the play button,
            // the space bar or the first scrub, never when the sheet opens.
            await piano.prepare()
            guard !Task.isCancelled else { return }
            if editing { applyEntryLoop() }
        }
        .onChange(of: editor.isPlaybackRequested) { _, playing in if playing { piano.pause() } }
        .onChange(of: player.isPlaying) { _, playing in if playing { piano.pause() } }
        .onDisappear { piano.stop() }
    }

    private var transport: some View {
        HStack(spacing: 12) {
            let sounding = piano.isPlaying || piano.isAuditioning
            Button(action: toggleSound) {
                Image(systemName: sounding ? "pause.fill" : "play.fill")
                    .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                    .font(.system(size: 13, weight: .semibold)).frame(width: 35, height: 35)
                    .foregroundStyle(.black).background(.white, in: Circle()).contentShape(Circle())
            }
            .buttonStyle(.plain).disabled(piano.duration <= 0)
            .accessibilityLabel(sounding ? "Pause piano" : "Play piano")
            .accessibilityIdentifier("welcome-play-piano")
            .help(sounding ? "Pause piano (Space)" : "Play piano (Space)")
            Text("Piano sonata").font(.system(size: 19, weight: .medium, design: .serif).italic())
            Spacer()
            if let range = piano.loopRange, editing {
                Text("Listen within loop").font(.caption).foregroundStyle(.secondary)
                StudioSlider("Position within loop",
                             value: Binding(get: { min(range.upperBound, max(range.lowerBound, piano.currentTime)) },
                                            set: { claimAudio(); piano.audition(at: $0) }),
                             in: range, style: .time, valueText: PlayerTime.string(piano.currentTime),
                             identifier: "welcome-loop-position")
                    .frame(width: 108)
                    .help("Scrub within the selected loop")
            }
            Text(PlayerTime.string(piano.currentTime) + " / " + PlayerTime.string(piano.duration))
                .font(.system(size: 12, weight: .medium, design: .monospaced))
                .accessibilityLabel("Piano playhead")
                .accessibilityValue(PlayerTime.string(piano.currentTime) + " of " + PlayerTime.string(piano.duration))
                .accessibilityIdentifier("welcome-playhead-time")
        }
    }

    private var instruction: String {
        if !editing { return "Scrub through the sonata to find a passage you like." }
        if editor.hasOnboardingPianoMix { return "Move the loop to audition a phrase. Your saved mix keeps its edits." }
        return "Move the loop to hear another phrase, then take your selection into the editor."
    }

    private var actionTitle: String {
        if !editing { return "Try a piano edit" }
        if opening { return "Opening mix…" }
        return editor.hasOnboardingPianoMix ? "Reopen piano mix" : "Open in editor"
    }

    private func setEditing(_ value: Bool) {
        withAnimation(reduceMotion ? nil : .easeInOut(duration: 0.2)) { editing = value }
        if value { applyEntryLoop() } else { piano.setLoop(nil) }
        headingFocused = true
    }

    private func applyEntryLoop() {
        guard piano.duration > 0, phraseLength > 0 else { return }
        phraseStart = min(max(0, piano.currentTime), max(0, piano.duration - phraseLength))
        piano.setLoop(phraseStart...min(piano.duration, phraseStart + phraseLength))
    }

    private func claimAudio() {
        if editor.isPlaybackRequested { editor.pausePlayback() }
        if player.isPlaying { player.playerService.pause() }
    }

    private func toggleSound() {
        guard piano.duration > 0 else { return }
        if piano.isPlaying || piano.isAuditioning {
            piano.pause()
        } else {
            claimAudio()
            piano.play()
        }
    }

    private func openEditor() {
        guard !opening, let url = OnboardingPiano.sampleURL else { return }
        let chosen = piano.loopRange
        opening = true
        handoffError = nil
        Task {
            defer { opening = false }
            do {
                try await editor.openOnboardingPiano(at: url, selection: chosen)
                piano.stop()
                sidebar.selectedSection = .musicEditor
                dismiss()
            } catch { handoffError = error.localizedDescription }
        }
    }
}
