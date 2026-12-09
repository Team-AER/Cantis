import SwiftUI

/// The lyric sheet: the musician's own field, with a pen beneath it that writes or reworks the words with Apple
/// Intelligence. Written lyrics ink into the field line by line and dissolve into editable text in the bracketed form
/// the music model reads.
struct LyricEditorView: View {
    @Binding var lyrics: String
    @Environment(SettingsViewModel.self) private var settings
    @Environment(GenerationViewModel.self) private var draft
    @Environment(StudioIntelligence.self) private var intelligence

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var desk: LyricDesk { intelligence.lyricDesk }

    /// The sheet grows with the song, so a written verse and chorus are seen whole while they ink and after.
    private var height: CGFloat {
        let writing = desk.serves(draft) && desk.inkPhase != nil
        let rows = writing
            ? LyricDesk.brief(for: draft).plan.maximumLines + LyricDesk.brief(for: draft).plan.parts.count
            : lyrics.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).count
        return LyricEditorView.fieldHeight(rows: rows)
    }

    static func fieldHeight(rows: Int) -> CGFloat {
        min(330, max(155, 26 + CGFloat(rows) * 21))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            StudioWritingField(label: "Lyrics", placeholder: "[Verse]\nWrite your lyrics here…",
                               text: $lyrics, height: height)
                .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: height)
                .lyricInk(desk.writer.sheet, phase: desk.serves(draft) ? desk.inkPhase : nil) { desk.handedOff() }
                .onAppear { desk.fieldShown(true, for: draft) }
                .onDisappear { desk.fieldShown(false, for: draft) }
            LyricPenBar()
            if settings.ditVariant.usesCFGDistillation && !lyrics.isEmpty {
                Text("For longer lyrics, the Detailed model follows verses more closely.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
        }
    }
}

/// The pen under the lyric field: Write lyrics, Refine and Undo on the left in the studio's ink, and on the right a
/// quiet line in the serif italic saying what the pen will do, what it is writing or why it can't write. One row
/// whatever it shows, so the page below never moves. Hidden entirely on a Mac that can't run Apple Intelligence.
struct LyricPenBar: View {
    @Environment(GenerationViewModel.self) private var draft
    @Environment(SettingsViewModel.self) private var settings
    @Environment(StudioIntelligence.self) private var intelligence
    @Environment(\.undoManager) private var undoManager
    @Environment(\.openURL) private var openURL
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.lyricClipTitle) private var clipTitle
    @Environment(\.lyricClipAction) private var clipAction

    private var desk: LyricDesk { intelligence.lyricDesk }
    private var serving: Bool { desk.serves(draft) }
    private var clip: ClipLyricsListener { intelligence.clipLyrics }
    /// A reimagined clip whose words can fill the empty sheet.
    private var clipSource: URL? {
        guard draft.mode == .cover, draft.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        return draft.sourceAudioURL
    }
    private var writing: Bool { serving && desk.isWriting }
    /// Another draft's lyrics are being written; this pen waits for them.
    private var waiting: Bool { !desk.canStart(for: draft) }

    private var tools: LyricToolState {
        LyricToolState.make(availability: intelligence.lyricAvailability, brief: LyricDesk.brief(for: draft))
    }

    /// Identifies what the bar shows, so it cross-fades rather than snaps.
    private var face: String {
        if writing { return "writing" }
        switch clip.state {
        case .working: return "clip"
        case .failed: return "clip-issue"
        case .idle: break
        }
        switch tools {
        case .hidden: return "hidden"
        case .unavailable(let issue): return "unavailable." + issue.kind.rawValue
        case .instrumental: return "instrumental"
        case .ready: return serving && desk.issue != nil ? "issue" : "ready"
        }
    }

    var body: some View {
        if tools != .hidden {
            HStack(alignment: .center, spacing: 14) {
                actions
                Spacer(minLength: 12)
                note
            }
            .frame(minHeight: 26)
            .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: face)
            .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: desk.canUndo(in: draft))
            .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: draft.lyrics.isEmpty)
            .accessibilityElement(children: .contain)
            .onChange(of: desk.writer.state) { _, state in
                if serving { announce(state) }
            }
        }
    }

    /// Tells VoiceOver how the writing ended.
    private func announce(_ state: LyricWriter.State) {
        let words: String? = switch state {
        case .finished: "Lyrics written: \(desk.writer.sheet.lineCount) lines."
        case .cancelled: desk.writer.sheet.lineCount > 0 ? "Stopped. Kept \(desk.writer.sheet.lineCount) lines." : "Stopped."
        case .failed(let issue): "\(issue.title). \(issue.recovery ?? issue.message)"
        default: nil
        }
        if let words { AccessibilityNotification.Announcement(words).post() }
    }

    /// Readies Apple Intelligence when the musician reaches for the pen.
    private func reach(_ hovering: Bool) {
        if hovering { desk.prewarm(for: draft, lowMemory: settings.lowMemoryMode) }
    }

    // MARK: Actions

    @ViewBuilder private var actions: some View {
        HStack(spacing: 16) {
            if clip.isWorking {
                Button {
                    clip.stop()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                }
                .buttonStyle(LyricPenButtonStyle())
                .help("Stop listening to the clip")
                .transition(.opacity)
            } else if writing {
                Button {
                    desk.stop()
                } label: {
                    Label("Stop", systemImage: "stop.fill")
                }
                .buttonStyle(LyricPenButtonStyle())
                .help("Stop writing and keep the lines so far")
                .transition(.opacity)
            } else if tools.canWrite {
                Button {
                    desk.write(for: draft, undoManager: undoManager)
                } label: {
                    Label { Text(draft.lyrics.isEmpty ? "Write lyrics" : "Rewrite") } icon: { LyricPenNib() }
                }
                .buttonStyle(LyricPenButtonStyle())
                .disabled(waiting)
                .help(waiting ? "Lyrics are being written for another draft" :
                    "Write lyrics from your description, style and length with Apple Intelligence")
                .accessibilityIdentifier("write-lyrics")
                .onHover(perform: reach)
                .transition(.opacity)
                if let clipSource {
                    Button {
                        if let clipAction { clipAction() } else { takeWords(from: clipSource) }
                    } label: {
                        Label(clipTitle, systemImage: "waveform")
                    }
                    .buttonStyle(LyricPenButtonStyle())
                    .disabled(waiting)
                    .help("Write down the words sung in the clip, so the new take sings them")
                    .accessibilityIdentifier("lyrics-from-clip")
                    .transition(.opacity)
                }
                if !draft.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    Menu {
                        ForEach(LyricRefinement.allCases) { refinement in
                            Button(refinement.title, systemImage: refinement.systemImage) {
                                desk.refine(refinement, for: draft, undoManager: undoManager)
                            }
                        }
                    } label: {
                        HStack(spacing: 4) {
                            Text("Refine")
                            Image(systemName: "chevron.down").font(.system(size: 8, weight: .bold))
                        }
                    }
                    .menuStyle(.button)
                    .buttonStyle(LyricPenButtonStyle())
                    .menuIndicator(.hidden)
                    .fixedSize()
                    .disabled(waiting)
                    .onHover(perform: reach)
                    .help("Rework these lyrics with Apple Intelligence")
                    .accessibilityLabel("Refine lyrics")
                    .transition(.opacity)
                }
            }
            if !writing && desk.canUndo(in: draft) {
                Button {
                    desk.revert()
                } label: {
                    Label("Undo", systemImage: "arrow.uturn.backward")
                }
                .buttonStyle(LyricPenButtonStyle(quiet: true))
                .help("Put back the lyrics from before (⌘Z)")
                .accessibilityLabel("Undo written lyrics")
                .transition(.opacity)
            }
        }
    }

    /// Fills the empty sheet with the clip's sung words as one undoable change.
    private func takeWords(from url: URL) {
        Self.takeWords(from: url, into: draft, listener: clip, undoManager: undoManager)
    }

    /// Fills `draft`'s empty sheet with the words sung in `url`, its reimagined clip, as one undoable change. Record's
    /// Lyrics row offers the same as "From the recording", passing the library `recording` the words come from: its
    /// clip is cut afresh for each take, so the draft is matched by recording rather than by file.
    static func takeWords(from url: URL, into draft: GenerationViewModel, recording: UUID? = nil,
                          listener clip: ClipLyricsListener, undoManager: UndoManager?) {
        clip.listen(to: url) { [draft] lyrics in
            // Only the draft that asked, still reimagining the same clip, with its sheet still empty.
            let same = recording.map { draft.sourceRecordingID == $0 } ?? (draft.sourceAudioURL == url)
            guard draft.mode == .cover, same,
                  draft.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
            Self.setLyrics(lyrics, on: draft, undoManager: undoManager)
            AccessibilityNotification.Announcement("Lyrics taken from the clip.").post()
        }
    }

    /// Sets the lyrics as an undoable change whose undo can itself be redone.
    private static func setLyrics(_ lyrics: String, on draft: GenerationViewModel, undoManager: UndoManager?) {
        let before = draft.lyrics
        draft.lyrics = lyrics
        undoManager?.registerUndo(withTarget: draft) { [weak undoManager] draft in
            setLyrics(before, on: draft, undoManager: undoManager)
        }
        undoManager?.setActionName("Lyrics from the Clip")
    }

    // MARK: Note

    @ViewBuilder private var note: some View {
        Group {
            if case .working(let stage) = clip.state {
                Text(stage.words)
                    .foregroundStyle(StudioPalette.ink)
                    .contentTransition(.opacity)
            } else if case .failed(let message) = clip.state {
                HStack(spacing: 8) {
                    Text(message).foregroundStyle(.secondary)
                    Button("Dismiss") { clip.dismiss() }
                        .buttonStyle(.plain)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(StudioPalette.ink)
                }
            } else if writing {
                Text(LyricDeskCopy.progress(desk.writer.sheet))
                    .foregroundStyle(StudioPalette.ink)
                    .contentTransition(.opacity)
            } else {
                switch tools {
                case .hidden:
                    EmptyView()
                case .unavailable(let issue), .instrumental(let issue):
                    HStack(spacing: 8) {
                        quiet(issue)
                        // Apple Intelligence off or still downloading: its pane in System Settings.
                        if let url = issue.settingsURL {
                            Button("Open System Settings…") { openURL.intelligenceSettings(url) }
                                .buttonStyle(.plain)
                                .font(.caption.weight(.medium))
                                .foregroundStyle(StudioPalette.ink)
                        }
                    }
                case .ready:
                    if serving, let issue = desk.issue {
                        HStack(spacing: 8) {
                            quiet(issue)
                            Button("Dismiss") { desk.dismissIssue() }
                                .buttonStyle(.plain)
                                .font(.caption.weight(.medium))
                                .foregroundStyle(StudioPalette.ink)
                        }
                    } else {
                        Text(LyricDeskCopy.shape(for: draft.trackLength ?? draft.duration))
                            .foregroundStyle(.secondary)
                            .contentTransition(.opacity)
                    }
                }
            }
        }
        .font(.system(size: 13, design: .serif).italic())
        .lineLimit(2)
        .multilineTextAlignment(.trailing)
        .transition(.opacity)
    }

    /// An issue in a calm voice: its title, then what to do.
    private func quiet(_ issue: IntelligenceIssue) -> some View {
        Text("\(Text(issue.title).foregroundStyle(issue.isRefusal ? Color.primary.opacity(0.82) : StudioPalette.pink)). \(issue.recovery ?? issue.message)")
            .foregroundStyle(.secondary)
            .accessibilityLabel("\(issue.title). \(issue.message) \(issue.recovery ?? "")")
    }
}

extension EnvironmentValues {
    /// What the lyric pen calls the clip it can take sung words from.
    @Entry var lyricClipTitle = "From the clip"
    /// Takes the sung words in the page's own way, in place of the pen's: Record listens to the kept part only.
    @Entry var lyricClipAction: (@MainActor () -> Void)? = nil
}

/// The lyric ink's nib, small, as the Write action's mark.
struct LyricPenNib: View {
    var body: some View {
        InkNib()
            .frame(width: 7, height: 13)
            .rotationEffect(.degrees(-32))
            // The tilted nib's own bounds, so it never hangs past the margin and gets clipped.
            .frame(width: 13, height: 15)
            .accessibilityHidden(true)
    }
}

/// Text buttons in the studio's ink, as a pen's marks in the margin rather than a filled control. Hover brightens the
/// ink and underlines the word.
struct LyricPenButtonStyle: ButtonStyle {
    var quiet = false

    func makeBody(configuration: Configuration) -> some View {
        LyricPenButton(configuration: configuration, quiet: quiet)
    }
}

private struct LyricPenButton: View {
    let configuration: ButtonStyleConfiguration
    let quiet: Bool
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovered = false

    var body: some View {
        configuration.label
            .labelStyle(PenLabelStyle())
            .font(.system(size: 13, weight: .semibold))
            .foregroundStyle(quiet ? Color.secondary : StudioPalette.ink)
            .brightness(hovered && isEnabled ? 0.12 : 0)
            .underline(hovered && isEnabled, color: (quiet ? Color.secondary : StudioPalette.ink).opacity(0.6))
            .frame(minHeight: 24)
            .contentShape(.rect)
            .opacity(isEnabled ? (configuration.isPressed ? 0.6 : 1) : 0.4)
            .onHover { hovered = $0 }
            .animation(reduceMotion ? nil : StudioMotion.hover, value: hovered)
    }
}

private struct PenLabelStyle: LabelStyle {
    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 6) {
            configuration.icon.font(.system(size: 10, weight: .bold))
            configuration.title
        }
    }
}
