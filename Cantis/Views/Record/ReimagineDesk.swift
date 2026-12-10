import SwiftUI

/// The right-hand desk of the Record room: the brief, styles, how closely to follow the recording, lyrics, and
/// Reimagine, then the take it makes. It works on Record's own draft, which the page puts in the environment, so the
/// lyric pen and the model setup action serve it as they serve Compose's.
struct ReimagineDesk: View {
    let room: RecordRoomViewModel
    let showSetup: () -> Void
    let addToMix: (GeneratedTrack) -> Void

    @Environment(SettingsViewModel.self) private var settings
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var tagText = ""

    private var draft: GenerationViewModel { room.draft }

    var body: some View {
        @Bindable var draft = room.draft
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 9) {
                Text("Reimagine it as")
                    .font(.system(size: 14, weight: .semibold))
                    .accessibilityAddTraits(.isHeader)
                StudioWritingField(label: "Reimagine it as", placeholder: "a warm lo-fi band with brushed drums and upright bass",
                                   text: $draft.prompt, height: 76)
            }
            TagEditorView(tags: draft.tags, draftTag: $tagText, onAddTag: draft.addTag, onRemoveTag: draft.removeTag,
                          title: nil, suggestions: Self.styles, collapsedCount: AppConstants.reimagineTags.count)
                .padding(.vertical, -5)
            ViewThatFits(in: .horizontal) {
                HStack {
                    followTitle
                    Spacer(minLength: 12)
                    followChips
                }
                VStack(alignment: .leading, spacing: 8) {
                    followTitle
                    followChips
                }
            }
            RecordLyricsRow(room: room)
            if let sound = engine.draftSound {
                // Record's take uses the same personal sound as Compose's draft.
                DraftSoundCard(sound: sound, compact: true)
                    .transition(.opacity)
            }
            DraftSoundNotice()
            HStack(alignment: .center, spacing: 12) {
                Text(lengthLine)
                    .font(.callout)
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .contentTransition(.opacity)
                Spacer(minLength: 8)
                action
            }
            .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: lengthLine)
            TakeCard(room: room, addToMix: addToMix)
        }
    }

    /// Record's own styles first, then the rest of Compose's.
    private static let styles = AppConstants.reimagineTags + AppConstants.suggestedTags.filter { !AppConstants.reimagineTags.contains($0) }

    private var followTitle: some View {
        Text("Follow the recording").font(.system(size: 14, weight: .semibold))
    }

    private var followChips: some View {
        StudioChips(label: "Follow the recording", options: CoverFollow.allCases, selection: Bindable(room.draft).coverFollow,
                    title: \.title)
            .help("How closely the take keeps the recording’s melody and timing")
    }

    private var modelName: String {
        engine.activeCustomModel?.displayName ?? settings.ditVariant.modelName
    }

    private var lengthLine: String {
        if let hint = room.reimagineHint, room.recording == nil || draft.state == .idle || draft.state == .completed {
            return hint
        }
        return "Take length \(RecordRoomViewModel.clock(room.keptLength)) · \(modelName)"
    }

    private var hasTake: Bool { room.take != nil }

    @ViewBuilder private var action: some View {
        let studio = StudioAction(draft: draft, engine: engine, settings: settings)
        switch studio {
        case .generate:
            Button {
                Task { await room.reimagine() }
            } label: {
                Label(hasTake ? "Try another" : "Reimagine", systemImage: "waveform")
            }
            .buttonStyle(.studioPrimary)
            .fixedSize()
            .disabled(room.reimagineHint != nil || room.isRendering || engine.isGenerating || room.isRecording)
            .keyboardShortcut("g", modifiers: .command)
            .help(room.reimagineHint ?? "Reimagine the kept part of the recording with this brief (⌘G)")
        case .cancel:
            Button(action: room.cancelRender) {
                Label("Stop", systemImage: "stop.fill")
            }
            .buttonStyle(.studioSecondary)
            .fixedSize()
            .keyboardShortcut("g", modifiers: .command)
            .help("Stop this take")
        default:
            StudioToolbarAction(action: studio, generateTitle: "Reimagine", showSetup: showSetup)
                .buttonStyle(.studioPrimary)
                .fixedSize()
        }
    }
}

/// Lyrics for the take: "From the recording" and "Write lyrics" on the row, and the lyric sheet beneath once there
/// are words, or when the row is opened to write them by hand.
private struct RecordLyricsRow: View {
    let room: RecordRoomViewModel

    @Environment(StudioIntelligence.self) private var intelligence
    @Environment(\.undoManager) private var undoManager
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var expanded = false

    private var draft: GenerationViewModel { room.draft }
    private var desk: LyricDesk { intelligence.lyricDesk }
    private var tools: LyricToolState {
        LyricToolState.make(availability: intelligence.lyricAvailability, brief: LyricDesk.brief(for: draft))
    }
    private var empty: Bool { draft.lyrics.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }
    private var busy: Bool { intelligence.clipLyrics.isWorking || (desk.serves(draft) && desk.isWriting) }
    private var lineCount: Int {
        draft.lyrics.split(whereSeparator: \.isNewline).filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }.count
    }

    var body: some View {
        @Bindable var draft = room.draft
        VStack(alignment: .leading, spacing: 0) {
            Divider()
            HStack(spacing: 12) {
                Button {
                    withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout) { expanded.toggle() }
                } label: {
                    HStack(spacing: 6) {
                        Text("\(Text("Lyrics").fontWeight(.semibold))\(Text(" · " + summary).foregroundStyle(.secondary))")
                            .font(.system(size: 14))
                            .contentTransition(.opacity)
                        Image(systemName: "chevron.down")
                            .font(.system(size: 9, weight: .bold))
                            .foregroundStyle(.secondary)
                            .rotationEffect(.degrees(expanded ? 180 : 0))
                    }
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .help(expanded ? "Fold the lyric sheet" : "Open the lyric sheet")
                .accessibilityValue(expanded ? "Open" : "Folded")
                Spacer(minLength: 8)
                if !expanded && empty && !busy && tools.canWrite {
                    HStack(spacing: 16) {
                        if draft.mode == .cover, room.recording != nil {
                            Button {
                                expand()
                                wordsFromRecording()
                            } label: {
                                Label("From the recording", systemImage: "waveform")
                            }
                            .help("Write down the words sung in the recording, so the take sings them")
                        }
                        Button {
                            desk.write(for: draft, undoManager: undoManager)
                        } label: {
                            Label { Text("Write lyrics") } icon: { LyricPenNib() }
                        }
                        .help("Write lyrics from your brief, styles and length with Apple Intelligence")
                    }
                    .buttonStyle(LyricPenButtonStyle())
                    .disabled(!desk.canStart(for: draft))
                    .transition(.opacity)
                }
            }
            .frame(minHeight: 50)
            if expanded {
                LyricEditorView(lyrics: $draft.lyrics)
                    .environment(\.lyricClipTitle, "From the recording")
                    .environment(\.lyricClipAction, wordsFromRecording)
                    .padding(.bottom, 14)
                    .transition(.asymmetric(insertion: .opacity.combined(with: .offset(y: -8)), removal: .opacity))
            }
            Divider()
        }
        .clipped()
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: busy)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: empty)
        .onAppear { expanded = !empty }
        .onChange(of: empty) { _, isEmpty in if !isEmpty { expand() } }
        .onChange(of: desk.openRequests) { _, _ in if desk.serves(draft) { expand() } }
        .onChange(of: intelligence.clipLyrics.isWorking) { _, working in if !working { room.wordsSettled() } }
    }

    /// The words sung in the kept part of the recording.
    private func wordsFromRecording() {
        let undoManager = undoManager
        Task { await room.takeWords(listener: intelligence.clipLyrics, undoManager: undoManager) }
    }

    private var summary: String {
        if intelligence.clipLyrics.isWorking { return "listening" }
        if desk.serves(draft), desk.isWriting { return "writing" }
        if empty { return "none yet" }
        return lineCount == 1 ? "1 line" : "\(lineCount) lines"
    }

    private func expand() {
        guard !expanded else { return }
        withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout) { expanded = true }
    }
}
