import SwiftUI

/// What the recording should become: the brief, style tags, how closely to follow it, and lyrics taken from it.
struct MobileRecordBriefPanel: View {
    @Bindable var room: MobileRecordRoom
    var focus: FocusState<MobileComposeField?>.Binding

    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(MobileIntelligence.self) private var intelligence: MobileIntelligence?
    @Environment(MobileSoundShelf.self) private var shelf: MobileSoundShelf?
    @State private var pickingSound = false
    let openModels: () -> Void

    /// The room's own listener, offered where Apple Intelligence is, as Compose offers "From the clip".
    private var clip: ClipLyricsListener? { intelligence == nil ? nil : room.lyricsListener }
    private var clipState: ClipLyricsListener.State { clip?.state ?? .idle }

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            briefCard
            MobileStyleTagEditor(tags: $room.brief.tags, pending: $room.pendingTag, focus: focus,
                                 commit: room.commitPendingTag)
            follow
            sound
            lyrics
        }
        // As Compose's form, the brief rests while any take renders: speech recognition beside a render could push
        // memory past its limit.
        .disabled(room.studio.active != nil)
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: clipState)
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout, value: room.sound?.id)
        .sheet(isPresented: $pickingSound) {
            if let shelf {
                MobileSoundPicker(shelf: shelf, current: room.sound?.id) { room.sound = shelf.selection($0) }
            }
        }
    }

    /// The personal sound the take renders in, chosen here or with Use in Record.
    @ViewBuilder private var sound: some View {
        if let shelf, let selected = room.sound {
            let studio = room.studio
            MobileSoundInUse(shelf: shelf, sound: selected, issue: room.soundIssue, profile: studio.profile,
                             turboInstalled: studio.turboInstalled, installed: studio.isInstalled,
                             choose: { pickingSound = true }, remove: { room.sound = nil },
                             setProfile: { studio.profile = $0 }, openModels: openModels)
                .transition(.opacity)
        } else if let shelf, !shelf.usable.isEmpty {
            MobileSoundOffer { pickingSound = true }
                .transition(.opacity)
        }
    }

    private var briefCard: some View {
        let editing = focus.wrappedValue == .prompt
        return VStack(alignment: .leading, spacing: 0) {
            Text("Reimagine it as")
                .font(.subheadline.weight(.semibold))
                .padding(.bottom, 10)
                .accessibilityHidden(true)
            Rectangle().fill(StudioPalette.rule).frame(height: 0.5).accessibilityHidden(true)
            TextField("Reimagine it as", text: $room.brief.prompt,
                      prompt: Text("a string quartet, slow and warm"), axis: .vertical)
                .font(.system(sizeClass == .regular ? .title2 : .title3, design: .serif).italic())
                .lineLimit(2...6)
                .focused(focus, equals: .prompt)
                .padding(.top, 10)
                .accessibilityIdentifier("record-brief")
        }
        .padding(.horizontal, 14)
        .padding(.top, 12)
        .padding(.bottom, 14)
        .background(Color(white: 0.10), in: .rect(cornerRadius: 14))
        .overlay {
            RoundedRectangle(cornerRadius: 14)
                .strokeBorder(editing ? StudioPalette.ink : StudioPalette.rule, lineWidth: editing ? 2 : 1)
                .allowsHitTesting(false)
        }
        .contentShape(.rect)
        .onTapGesture { focus.wrappedValue = .prompt }
    }

    private var follow: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Follow the recording")
                .font(.subheadline.weight(.semibold))
                .accessibilityHidden(true)
            MobileStudioSegments(.value) {
                ForEach(CoverFollow.allCases) { choice in
                    let selected = choice == room.brief.follow
                    Button {
                        focus.wrappedValue = nil
                        room.brief.follow = choice
                    } label: {
                        Text(choice.title)
                            .padding(.horizontal, 10)
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(MobileStudioSegmentStyle(selected: selected))
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
            .accessibilityLabel("Follow the recording")
        }
    }

    // MARK: Lyrics

    private var lyrics: some View {
        VStack(alignment: .leading, spacing: 8) {
            Rectangle().fill(StudioPalette.rule).frame(height: 0.5).accessibilityHidden(true)
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .center, spacing: 12) {
                    lyricsText
                    Spacer(minLength: 8)
                    clipAction
                }
                VStack(alignment: .leading, spacing: 8) {
                    lyricsText
                    clipAction
                }
            }
            .frame(minHeight: 58)
            clipNote
            Rectangle().fill(StudioPalette.rule).frame(height: 0.5).accessibilityHidden(true)
        }
    }

    private var lyricsText: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Lyrics")
                .font(.subheadline.weight(.semibold))
                .accessibilityHidden(true)
            TextField("Lyrics", text: $room.brief.lyrics, prompt: Text("None yet"), axis: .vertical)
                .font(.footnote)
                .lineLimit(1...12)
                .focused(focus, equals: .lyrics)
                .accessibilityIdentifier("record-lyrics")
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
                    .accessibilityHint("Stops listening to the recording.")
                } else if room.brief.lyrics.isEmpty {
                    Button {
                        focus.wrappedValue = nil
                        Task { await room.takeWords() }
                    } label: {
                        Label("From the recording", systemImage: "waveform")
                    }
                    .accessibilityHint("Writes down the words sung in the kept part, so the take sings them.")
                    .accessibilityIdentifier("record-lyrics-from-recording")
                }
            }
            .buttonStyle(MobileIntelligenceButtonStyle(active: clip.isWorking))
            .disabled(room.recording == nil || room.preparing)
            .transition(.opacity)
        }
    }

    @ViewBuilder private var clipNote: some View {
        switch clipState {
        case .idle:
            EmptyView()
        case .working(let stage):
            Text(stage.words)
                .font(.footnote)
                .foregroundStyle(StudioPalette.ink)
        case .failed(let words):
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(words)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Button("Dismiss") { clip?.dismiss() }
                    .font(.footnote.weight(.semibold))
                    .foregroundStyle(StudioPalette.ink)
                    .buttonStyle(.plain)
                    .frame(minHeight: 44)
            }
        }
    }
}

