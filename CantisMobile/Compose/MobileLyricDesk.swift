import SwiftUI

/// Compose's lyrics, written by hand or with Apple Intelligence.
///
/// Write lyrics (beside the section's title) writes fresh lyrics from the brief, the style tags and the take's
/// length, and the lines ink into the field one at a time as Apple's model writes them: the field grows with the
/// sheet, so the page keeps the pen in view rather than scrolling a small box. While it writes the button becomes
/// Stop, which keeps the lines already written. Once the ink has dried it dissolves into the editable text as one
/// change on the scene's `UndoManager`, so the Undo here, shake to undo and ⌘Z all put back what the field held.
/// A row of music-specific refinements (tighter rhymes, simpler, more vivid, fit to length) waits under it; Apple's
/// Writing Tools stay available on the field itself for everything else. Apple's model is prewarmed when the
/// section appears.
///
/// Where Apple Intelligence is off or still preparing, a quiet note takes the button's place with what to do. A brief
/// that asks for an instrumental explains why there are no words to write. On a device that can't run Apple
/// Intelligence none of this shows, and the section is the plain lyrics field it always was.
struct MobileLyricDesk: View {
    @Bindable var studio: MobileStudio
    let intelligence: MobileIntelligence?
    var focus: FocusState<MobileComposeField?>.Binding
    /// The page's coordinate space, in which the pen's place is reported.
    let viewport: String
    /// Where the ink's last line is in `viewport`, while it writes, so the page can keep it in view.
    var onPen: (CGRect) -> Void = { _ in }

    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.undoManager) private var undoManager

    private var writer: LyricWriter? { intelligence?.writer }
    private var brief: LyricBrief? { intelligence?.lyricBrief(for: studio.draft, pendingTag: studio.pendingTag) }
    private var writing: Bool { writer?.isWriting ?? false }
    private var inkPhase: LyricInk.Phase? { intelligence?.inkPhase }
    /// Apple Intelligence's controls belong here at all.
    private var eligible: Bool { intelligence?.isEligible ?? false }
    private var available: Bool { intelligence?.lyricAvailability == .available }
    private var instrumental: Bool { brief?.isInstrumental ?? false }
    private var hasLines: Bool { LyricSheet(parsing: studio.draft.lyrics).lineCount > 0 }
    private var clip: ClipLyricsListener? { intelligence?.clipLyrics }
    /// A reimagined clip whose sung words can fill the empty sheet.
    private var clipSource: URL? {
        guard studio.draft.mode == .cover, !hasLines, !writing, inkPhase == nil,
              let source = studio.draft.source, source.isAvailable else { return nil }
        return source.url
    }
    private var clipState: ClipLyricsListener.State { clip?.state ?? .idle }
    private var showsTools: Bool {
        eligible && available && !writing && inkPhase == nil && !instrumental
            && (hasLines || intelligence?.canUndoLyrics == true)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            field
            if showsTools {
                tools
                    .transition(reduceMotion ? .opacity : .opacity.combined(with: .offset(y: -4)))
            }
            if let note {
                note
                    .transition(.opacity)
            }
            clipNote
                .transition(.opacity)
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout, value: showsTools)
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: noteKey)
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: clipState)
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: clipSource)
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: writing)
        .sensoryFeedback(.impact(weight: .light), trigger: writing) { _, now in now }
        .sensoryFeedback(.success, trigger: inkPhase) { old, new in old == .finished && new == nil && writer?.state == .finished }
        .task(id: intelligence?.lyricAvailability) { intelligence?.prewarmLyrics() }
    }

    // MARK: Header

    private var header: some View {
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .center, spacing: 12) {
                title
                Spacer(minLength: 8)
                clipAction
                action
            }
            // At large text sizes the actions take a row of their own under the title.
            VStack(alignment: .leading, spacing: 8) {
                title
                HStack(spacing: 8) {
                    clipAction
                    action
                }
            }
        }
    }

    private var title: some View {
        Text("Lyrics")
            .font(.subheadline.weight(.semibold))
            .accessibilityAddTraits(.isHeader)
    }

    @ViewBuilder private var action: some View {
        if eligible && available && !instrumental, let intelligence {
            Group {
                if writing {
                    Button {
                        intelligence.stopLyrics()
                    } label: {
                        Label("Stop", systemImage: "stop.fill")
                    }
                    .accessibilityHint("Keeps the lines written so far.")
                    .accessibilityIdentifier("lyrics-stop")
                    .transition(.opacity)
                } else {
                    Button {
                        focus.wrappedValue = nil
                        studio.commitPendingTag()
                        if let brief { intelligence.writeLyrics(for: brief, undoManager: undoManager) }
                    } label: {
                        Label("Write lyrics", systemImage: "apple.intelligence")
                    }
                    .accessibilityHint(hasLines ? "Replaces these lyrics with new ones from the brief. Undo puts them back."
                                       : "Writes lyrics from the brief, style and length with Apple Intelligence.")
                    .accessibilityIdentifier("lyrics-write")
                    .disabled(inkPhase != nil)
                    .transition(.opacity)
                }
            }
            .buttonStyle(MobileIntelligenceButtonStyle(active: writing))
        }
    }

    @ViewBuilder private var clipAction: some View {
        if let clip {
            Group {
                if clip.isWorking {
                    Button {
                        clip.stop()
                    } label: {
                        Label("Stop", systemImage: "stop.fill")
                    }
                    .accessibilityHint("Stops listening to the clip.")
                    .accessibilityIdentifier("lyrics-clip-stop")
                } else if let clipSource {
                    Button {
                        focus.wrappedValue = nil
                        takeWords(from: clipSource, using: clip)
                    } label: {
                        Label("From the clip", systemImage: "waveform")
                    }
                    .accessibilityHint("Writes down the words sung in the clip, so the new take sings them.")
                    .accessibilityIdentifier("lyrics-from-clip")
                }
            }
            .buttonStyle(MobileIntelligenceButtonStyle(active: clip.isWorking))
            .transition(.opacity)
        }
    }

    /// Fills the empty sheet with the clip's sung words as one change on the scene's undo history.
    private func takeWords(from url: URL, using clip: ClipLyricsListener) {
        let undoManager = undoManager
        clip.listen(to: url) { [studio] lyrics in
            // Only a draft still reimagining the same clip, with its sheet still empty.
            guard studio.draft.mode == .cover, studio.draft.source?.url == url,
                  LyricSheet(parsing: studio.draft.lyrics).lineCount == 0 else { return }
            Self.setLyrics(lyrics, on: studio, undoManager: undoManager)
            AccessibilityNotification.Announcement("Lyrics taken from the clip.").post()
        }
    }

    /// Sets the draft's lyrics as an undoable change whose undo can itself be redone.
    private static func setLyrics(_ lyrics: String, on studio: MobileStudio, undoManager: UndoManager?) {
        let before = studio.draft.lyrics
        studio.draft.lyrics = lyrics
        undoManager?.registerUndo(withTarget: studio) { [weak undoManager] studio in
            setLyrics(before, on: studio, undoManager: undoManager)
        }
        undoManager?.setActionName("Lyrics from the Clip")
    }

    @ViewBuilder private var clipNote: some View {
        switch clipState {
        case .idle:
            EmptyView()
        case .working(let stage):
            Text(stage.words)
                .font(.footnote)
                .foregroundStyle(StudioPalette.ink)
                .accessibilityIdentifier("lyrics-clip-progress")
        case .failed(let message):
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(message)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Button("Dismiss") { clip?.dismiss() }
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(StudioPalette.ink)
                    .buttonStyle(.plain)
            }
        }
    }

    // MARK: Field

    private var field: some View {
        TextField("Lyrics (optional)", text: $studio.draft.lyrics, axis: .vertical)
            // The field grows with the sheet, so lyrics read as a page rather than a box to scroll.
            .lineLimit(2...24)
            .focused(focus, equals: .lyrics)
            // Apple's Writing Tools proofread, rewrite and reformat the lyrics like any text; the refinements
            // below are the music-specific extras.
            .writingToolsBehavior(.complete)
            .accessibilityIdentifier("compose-lyrics")
            .lyricInkConceals()
            .padding(.horizontal, Self.insets.leading)
            .padding(.vertical, Self.insets.top)
            .frame(maxWidth: .infinity, minHeight: 44, alignment: .topLeading)
            .modifier(MobileLyricInkField(sheet: writer?.sheet ?? LyricSheet(), phase: inkPhase, insets: Self.insets,
                                          viewport: viewport, onPen: onPen) {
                withAnimation(reduceMotion ? MobileStudioMotion.fade : .easeInOut(duration: 0.45)) {
                    intelligence?.handOffLyrics(undoManager: undoManager)
                }
            })
            .animation(reduceMotion ? nil : MobileStudioMotion.quick, value: inkPhase == .writing)
    }

    private static let insets = EdgeInsets(top: 10, leading: 12, bottom: 10, trailing: 12)

    // MARK: Refine and Undo

    /// On iPhone the chips scroll sideways out to the screen's edges. On iPad, where Compose shares the width with
    /// the presets column, they wrap within their own column instead of running under the next one.
    @ViewBuilder private var tools: some View {
        if typeSize.isAccessibilitySize {
            VStack(alignment: .leading, spacing: 8) { toolButtons }
        } else if sizeClass == .regular {
            MobileFlowLayout(spacing: 8) { toolButtons }
                .padding(.vertical, 2)
        } else {
            ScrollView(.horizontal) {
                HStack(spacing: 8) { toolButtons }
                    .padding(.vertical, 2)
            }
            .scrollIndicators(.hidden)
            .scrollClipDisabled()
        }
    }

    @ViewBuilder private var toolButtons: some View {
        if let intelligence {
            if intelligence.canUndoLyrics {
                Button {
                    withAnimation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick) {
                        // Only the lyrics: whatever else is on top of the scene's undo history stays.
                        intelligence.undoLyrics(undoManager: undoManager)
                    }
                } label: {
                    Label("Undo", systemImage: "arrow.uturn.backward")
                }
                .buttonStyle(MobileIntelligenceChipStyle(emphasis: true))
                .accessibilityHint("Puts back the lyrics from before.")
                .accessibilityIdentifier("lyrics-undo")
            }
            if hasLines {
                ForEach(LyricRefinement.allCases) { refinement in
                    Button {
                        focus.wrappedValue = nil
                        if let brief { intelligence.refineLyrics(refinement, for: brief, undoManager: undoManager) }
                    } label: {
                        Label(refinement.title, systemImage: refinement.systemImage)
                    }
                    .buttonStyle(MobileIntelligenceChipStyle(emphasis: false))
                    .accessibilityLabel("Refine: \(refinement.title)")
                    .accessibilityIdentifier("lyrics-refine-\(refinement.rawValue)")
                }
            }
        }
    }

    // MARK: Notes

    /// What stands in for the action, or follows a result that didn't come: why lyrics can't be written right now.
    private var issue: IntelligenceIssue? {
        guard eligible, let intelligence else { return nil }
        if case .unavailable(let issue)? = intelligence.lyricAvailability { return issue }
        if instrumental { return IntelligenceIssue(.instrumental) }
        return writer?.issue
    }

    private var noteKey: String? { issue?.id }

    private var note: MobileIntelligenceNote? {
        issue.map { MobileIntelligenceNote(issue: $0) }
    }
}

/// An Apple Intelligence issue set quietly in place: its title in the studio's ink (or pink for a fault), then what
/// happened and what to do, in secondary text.
struct MobileIntelligenceNote: View {
    let issue: IntelligenceIssue
    var alignment: HorizontalAlignment = .leading

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Image(systemName: issue.kind == .instrumental ? "music.note" : "apple.intelligence")
                .font(.footnote.weight(.semibold))
                .foregroundStyle(tint)
                .accessibilityHidden(true)
            Text("\(Text(issue.title).fontWeight(.semibold).foregroundStyle(tint)). \(Text(words))")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .multilineTextAlignment(alignment == .center ? .center : .leading)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("intelligence-note-\(issue.kind.rawValue)")
    }

    private var words: String {
        [issue.message, issue.recovery].compactMap(\.self).joined(separator: " ")
    }

    private var tint: Color {
        issue.isRefusal || [.appleIntelligenceOff, .modelNotReady, .imagesNotSupported].contains(issue.kind)
            ? StudioPalette.ink : StudioPalette.pink
    }
}

/// Lyric ink laid in the field's place rather than over a box of its own size: the field grows with the sheet as
/// each line is written, its own text hidden, so the page reads as the lyrics being written onto it. Once finished
/// the ink rests a beat to dry, then dissolves into the editable text; a tap hands back at once. Reduce Motion is
/// handled by `LyricInk` itself and by the cross-fade here.
private struct MobileLyricInkField: ViewModifier {
    let sheet: LyricSheet
    let phase: LyricInk.Phase?
    let insets: EdgeInsets
    let viewport: String
    let onPen: (CGRect) -> Void
    let onHandOff: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var inkHeight: CGFloat = 0

    func body(content: Content) -> some View {
        let covering = phase != nil
        content
            .environment(\.lyricInkCovers, covering)
            // While the ink covers the field, the field is exactly as tall as the ink: the hidden text, which
            // may be the lyrics the ink is replacing, gives up its height and returns as the ink dissolves.
            .frame(height: covering ? max(inkHeight, 44) : nil, alignment: .top)
            .clipped()
            // The field's panel grows with the ink; while the pen writes its rule takes the ink's colour.
            .background(StudioPalette.panel, in: .rect(cornerRadius: 9))
            .overlay {
                RoundedRectangle(cornerRadius: 9)
                    .strokeBorder(phase == .writing ? StudioPalette.ink.opacity(0.55) : StudioPalette.rule)
                    .allowsHitTesting(false)
            }
            .overlay(alignment: .topLeading) {
                if let phase {
                    LyricInk(sheet: sheet, phase: phase, font: .body)
                        .padding(insets)
                        .fixedSize(horizontal: false, vertical: true)
                        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { inkHeight = $0 }
                        .onGeometryChange(for: CGRect.self) { $0.frame(in: .named(viewport)) } action: { frame in
                            if phase == .writing { onPen(frame) }
                        }
                        .contentShape(.rect)
                        .onTapGesture { if phase == .finished { onHandOff() } }
                        .transition(.opacity)
                }
            }
            // A new line is revealed as the panel unrolls to hold it, never drawn past the field's edge.
            .clipShape(.rect(cornerRadius: 9))
            .animation(reduceMotion ? nil : MobileStudioMotion.layout, value: inkHeight)
            .animation(reduceMotion ? nil : MobileStudioMotion.quick, value: phase == .writing)
            .task(id: phase) {
                guard phase == .finished else { return }
                // Let the last line dry before it becomes editable text.
                try? await Task.sleep(for: .seconds(reduceMotion ? 0.6 : 1.3))
                guard !Task.isCancelled else { return }
                onHandOff()
            }
    }
}

/// Apple Intelligence's action in a section: the studio's secondary capsule with the Apple Intelligence glyph in
/// ink. While the model works it takes a faint ink wash.
struct MobileIntelligenceButtonStyle: ButtonStyle {
    var active = false
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .labelStyle(MobileIntelligenceLabelStyle())
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .frame(minWidth: 44, minHeight: 44)
            .background(active ? StudioPalette.cobalt.opacity(0.22) : .white.opacity(0.10), in: Capsule())
            .overlay { Capsule().strokeBorder(active ? StudioPalette.ink.opacity(0.6) : StudioPalette.rule).allowsHitTesting(false) }
            .contentShape(Capsule())
            .contentShape(.hoverEffect, Capsule())
            .hoverEffect(.highlight, isEnabled: isEnabled)
            .opacity(isEnabled ? (configuration.isPressed ? 0.72 : 1) : 0.45)
    }
}

/// A refinement or Undo: a small capsule that keeps its label on one line.
struct MobileIntelligenceChipStyle: ButtonStyle {
    let emphasis: Bool
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.dynamicTypeSize) private var typeSize

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .labelStyle(MobileIntelligenceLabelStyle())
            .font(.footnote.weight(.semibold))
            .foregroundStyle(emphasis ? .white : .white.opacity(0.86))
            .lineLimit(typeSize.isAccessibilitySize ? 2 : 1)
            .padding(.horizontal, 13)
            .padding(.vertical, 7)
            .frame(minHeight: 40)
            .background(emphasis ? StudioPalette.cobalt : .white.opacity(0.07), in: Capsule())
            .overlay { if !emphasis { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) } }
            .contentShape(Capsule())
            .contentShape(.hoverEffect, Capsule())
            .hoverEffect(.highlight, isEnabled: isEnabled)
            .opacity(isEnabled ? (configuration.isPressed ? 0.72 : 1) : 0.45)
            .padding(.vertical, 2)
    }
}

/// An icon in the studio's ink beside its title.
struct MobileIntelligenceLabelStyle: LabelStyle {
    /// Off on a cobalt fill, where the icon takes the title's white.
    var tinted = true

    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: 6) {
            configuration.icon.foregroundStyle(tinted ? AnyShapeStyle(StudioPalette.ink) : AnyShapeStyle(.foreground))
            configuration.title
        }
    }
}
