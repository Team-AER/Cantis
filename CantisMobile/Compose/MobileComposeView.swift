import SwiftUI
import UniformTypeIdentifiers

enum MobileComposeField: Hashable { case prompt, tags, lyrics, seed, start, end }

struct MobileComposeView: View {
    @Bindable var studio: MobileStudio
    let waveforms: MobileComposeWaveforms
    /// True while Compose shows a sheet, importer or alert, so workspace shortcuts stand aside.
    @Binding var presenting: Bool
    let openModels: () -> Void

    @Environment(\.horizontalSizeClass) private var width
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Environment(\.accessibilityVoiceOverEnabled) private var voiceOver
    @Environment(\.mobileFoldLine) private var foldLine
    /// Library's take player, provided by the workspace.
    @Environment(MobilePlayer.self) private var player: MobilePlayer?
    @Environment(MobileSleeveSession.self) private var sleeveSession: MobileSleeveSession?
    @Environment(MobileIntelligence.self) private var intelligence: MobileIntelligence?
    @Environment(MobileSoundShelf.self) private var shelf: MobileSoundShelf?
    @Environment(\.undoManager) private var undoManager
    @FocusState private var editing: Field?
    @State private var styleExpanded = false
    @State private var advanced = false
    @State private var showingPresets = false
    @State private var namingPreset = false
    @State private var saveAfterPresets = false
    @State private var presetName = ""
    @State private var choosingAudio = false
    @State private var pickingRecording = false
    @State private var pickingSound = false
    @State private var filesAfterLibrary = false
    @State private var audioSlot: MobileComposeAudioSlot = .source
    @State private var showCoverReference = false
    @State private var mastheadHeight: CGFloat = 120
    /// The inline primary row's frame in the page, or nil when the form isn't laid out.
    @State private var inlineActionFrame: InlineActionFrame?
    /// The page's visible size, and the height Compose's own bottom controls take from it.
    @State private var viewportSize = CGSize.zero
    @State private var bottomControlsHeight: CGFloat = 0
    @State private var briefToken = 0
    @State private var briefLoads = 0
    /// The part of a newly loaded brief typed so far, shown in place of the full brief until it has typed on.
    @State private var typedBrief: String?
    @State private var typing: Task<Void, Never>?
    @State private var typingTarget: String?
    @State private var typingGeneration = 0
    @State private var dropTarget: MobileComposeAudioSlot?
    @State private var audioDrops = 0
    @State private var recentRecordings: [MobilePersonalRecording] = []
    /// The preset shelf's width inside the page margins.
    @State private var shelfWidth: CGFloat = 0
    /// The frame of the row of jackets under the desk, presets or recent takes, in global coordinates.
    @State private var shelfFrame: CGRect?
    @State private var scrollPosition = ScrollPosition()
    @State private var scrollOffset: CGFloat = 0
    @Environment(\.mobileStatusLane) private var statusLane
    /// Whether the person has scrolled the page since it last opened at the masthead. Until they do, a pill
    /// arriving over the preset shelf moves the page a little so the shelf rests above it.
    @State private var scrolledByHand = false
    /// The shelf's title has no room for the All presets link beside it, so the link closes the shelf.
    @State private var shelfLinkAtEnd = false
    /// A render that has just ended, held on the page while its pressing comes to rest.
    @State private var ending: RenderMeasurement?
    /// The ending whose record has come to rest; the page hands over after a beat.
    @State private var restedEnding: UUID?
    /// The pressing's sleeve has been handed to the take-ready pill.
    @State private var handedOff = false
    /// Where the pressing's sleeve is, read only when it is handed over, so following it never redraws the page.
    @State private var pressingSleeve = MobileSleeveFrame()
    @State private var pressedTakes = 0
    @State private var onScreen = false
    /// The page follows lyric ink's pen down the page until the musician scrolls it themselves.
    @State private var penFollows = true
    /// The lyrics section's frame in the page, so a Debug run can bring it into view.
    @State private var lyricsFrame: CGRect?

    private typealias Field = MobileComposeField
    private static let viewport = "compose-viewport"
    private static let masthead = "compose-masthead"
    private var compact: Bool { width != .regular }
    private var isAudio: Bool { studio.draft.mode != .text2music }
    private var rendering: Bool { studio.active != nil }
    /// Where a render page opens: at the masthead, so the page keeps its title and the pressing under it. At
    /// accessibility sizes the masthead stops growing at the first accessibility size, and the page scrolls on to
    /// Cancel.
    private var renderAnchor: String { Self.masthead }
    /// The take the render page shows: the one Compose is rendering, or one that has just ended. A take the Record
    /// room renders shows there; Compose waits with its form and the render strip.
    private var stageRun: RenderMeasurement? { studio.composeActive ?? ending }
    private var action: MobileComposeAction { MobileComposeAction(studio: studio) }
    private var topPadding: CGFloat { compact ? 6 : 10 }
    /// One rule: the dock shows unless the inline button is fully visible, and while it shows the
    /// inline button is inert. It also stands aside while a field is being edited and on the render page.
    private var showsDock: Bool { stageRun == nil && !inlineActionVisible && editing == nil }
    /// Worked out from the row's frame and the page's size each time either changes, so a resize such as
    /// folding or unfolding iPhone Duo can never leave a stale answer. The page is measured without the dock
    /// and Done, so the answer doesn't depend on whether the dock is already showing.
    private var inlineActionVisible: Bool {
        guard let row = inlineActionFrame, viewportSize != .zero else { return true }
        let bottom = viewportSize.height + bottomControlsHeight
        return row.frame.minY >= row.topInset - 1 && row.frame.maxY <= bottom + 1
    }
    /// The take loaded in the player, if any.
    private var listeningTake: RenderMeasurement? {
        guard let url = player?.url else { return nil }
        return studio.history.first { $0.audio == url }
    }
    private var isPresenting: Bool { showingPresets || namingPreset || choosingAudio || pickingRecording || pickingSound }
    private static let columnGap: CGFloat = 30
    /// How far the dock's backdrop fades up the page above it, as far as the top edge fades below its bar.
    private static let dockFade: CGFloat = 14

    private func usesColumns(_ size: CGSize) -> Bool {
        !compact && size.width >= 686 && !typeSize.isAccessibilitySize
    }

    /// The side column's width. A half-open hinge takes the gutter, so the brief and the presets each fill
    /// one half of the screen; otherwise the side column takes a third, up to 340 pt.
    private func sideColumnWidth(in frame: CGRect) -> CGFloat {
        let standard = min(frame.width * 0.33, 340)
        let row = min(frame.width, 1080) - 56
        let rowMinX = frame.minX + (frame.width - min(frame.width, 1080)) / 2 + 28
        guard let leading = MobileFold.leadingWidth(foldLine: foldLine, rowMinX: rowMinX, rowWidth: row,
                                                    gutter: Self.columnGap, minimumLeading: 330,
                                                    minimumTrailing: 260) else { return standard }
        return row - Self.columnGap - leading
    }

    var body: some View {
        GeometryReader { geometry in
            ScrollViewReader { scroll in
                ScrollView {
                    VStack(alignment: .leading, spacing: compact ? 22 : 26) {
                        // One masthead for writing and rendering. While a take renders its pressing below is the
                        // page's record, so the masthead's art steps aside and returns when the form does.
                        introduction
                            .id(Self.masthead)
                        rule
                        // The render page and the form cross-fade in place.
                        ZStack(alignment: .topLeading) {
                            if let run = stageRun {
                                renderStage(run, in: geometry)
                                    .id(run.id)
                                    .transition(.opacity)
                            } else {
                                columns(in: geometry)
                                    .transition(.opacity)
                            }
                        }
                        .animation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout,
                                   value: stageRun == nil)
                    }
                    .padding(.top, topPadding)
                    .padding(.bottom, 32)
                    .padding(.horizontal, compact ? 20 : 28)
                    .frame(maxWidth: 1080)
                    .frame(maxWidth: .infinity, alignment: .top)
                }
                .scrollDismissesKeyboard(.interactively)
                .studioScrollEdge("Compose", revealAfter: topPadding + mastheadHeight * 0.8)
                .onAppear {
                    if studio.composeActive != nil { scroll.scrollTo(renderAnchor, anchor: .top) }
                }
                .onChange(of: studio.composeActive?.id) { old, id in
                    inlineActionFrame = nil
                    if id != nil {
                        scroll.scrollTo(renderAnchor, anchor: .top)
                        scrolledByHand = false
                    }
                    renderChanged(from: old, to: id)
                }
                .onScrollPhaseChange { _, phase in
                    if phase == .interacting {
                        scrolledByHand = true
                        if intelligence?.inkPhase == .writing { penFollows = false }
                    }
                }
                .scrollPosition($scrollPosition)
                .onScrollGeometryChange(for: CGFloat.self) { $0.contentOffset.y + $0.contentInsets.top } action: { _, offset in
                    scrollOffset = offset
                }
            }
        }
        .coordinateSpace(.named(Self.viewport))
        .onGeometryChange(for: CGSize.self) { $0.size } action: { viewportSize = $0 }
        // A pill arriving along the bottom over the shelf's captions, while the page still rests where it opened,
        // eases the page up just enough for the whole shelf to rest above it.
        .onChange(of: statusLane?.pill) { old, pill in
            guard old == nil, let pill, !scrolledByHand, stageRun == nil else { return }
            // What the pill would land on, if it shows enough of itself to be worth easing up for: the row of
            // jackets under the desk, or the inline primary action, which a dock would otherwise stand in for so
            // the page's foot carried two capsules.
            var deficits: [CGFloat] = []
            if let shelf = shelfFrame, shelf.minY < pill.minY - 60 { deficits.append(shelf.maxY + 12 - pill.minY) }
            // A nudge, never a jump: an action further below stays for the musician to scroll to.
            if let action = inlineActionFrame?.global, action.minY < pill.minY, action.maxY + 12 - pill.minY <= 200 {
                deficits.append(action.maxY + 12 - pill.minY)
            }
            guard let deficit = deficits.max(), deficit > 0 else { return }
            Task {
                // After the form has settled in for the pill.
                try? await Task.sleep(for: .milliseconds(80))
                withAnimation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout) {
                    scrollPosition.scrollTo(y: scrollOffset + deficit)
                }
            }
        }
        .background(StudioPalette.backdrop)
        .onAppear {
            onScreen = true
            sleeveSession?.pressing = studio.composeActive?.id
        }
        .onDisappear {
            editing = nil
            onScreen = false
            // A page out of sight has no pressing to watch, so the take's pill and haptic go to the page in view.
            sleeveSession?.pressing = nil
            ending = nil
        }
        .task(id: restedEnding) {
            guard let id = restedEnding else { return }
            let complete = ending?.status == .complete
            // A cover Apple Intelligence drew while the take rendered goes on now, so the jacket cross-develops from
            // its print into the cover before the sleeve is handed over.
            var developing = false
            if complete, let intelligence { developing = await intelligence.applyPressedCover(id) }
            #if DEBUG
            MobileIntelligence.Debug.report("pressing rested", "complete=\(complete) developing=\(developing)")
            #endif
            // A beat with the finished pressing at rest before it is handed over; with a new cover, the develop and
            // a beat to see it.
            try? await Task.sleep(for: .milliseconds(developing ? (reduceMotion ? 1_000 : 2_450) : complete ? 520 : 760))
            guard !Task.isCancelled, ending?.id == id else { return }
            closeEnding()
        }
        .sensoryFeedback(.success, trigger: pressedTakes)
        .navigationTitle("Compose")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar(.hidden, for: .navigationBar)
        // A bar, so what scrolls under the dock softens away, as under the status pills.
        .scrollEdgeEffectStyle(.soft, for: .bottom)
        .safeAreaBar(edge: .bottom, alignment: .trailing, spacing: 0) {
            VStack(alignment: .trailing, spacing: 6) {
                if editing != nil {
                    Button("Done") { editing = nil }
                        .buttonStyle(MobileStudioButtonStyle(.secondary))
                        .padding(.horizontal, compact ? 20 : 28)
                        .background(StudioPalette.backdrop, in: Capsule())
                }
                if showsDock {
                    MobileComposeDock(action: action, seconds: studio.draft.takeSeconds, takesShortcut: !isPresenting,
                                      run: performPrimaryAction)
                        .transition(MobileStatusPillMotion.transition(reduceMotion: reduceMotion))
                }
            }
            // The dock rises into place like the status pills, and keeps the page's content 12 pt clear of it.
            .padding(.top, showsDock ? 12 : 0)
            // Content resting just above the dock fades into the page instead of showing its edge there: the Model
            // picker, a capsule with a cobalt half, otherwise reads as a second dock behind the first. The same
            // backdrop and short fade as the page's top edge; Reduce Transparency keeps a hard edge.
            .background {
                StudioPalette.backdrop
                    .overlay(alignment: .top) {
                        if !reduceTransparency {
                            LinearGradient(colors: [StudioPalette.backdrop.opacity(0), StudioPalette.backdrop],
                                           startPoint: .top, endPoint: .bottom)
                                .frame(height: Self.dockFade)
                                .offset(y: -Self.dockFade)
                        }
                    }
                    .opacity(showsDock ? 1 : 0)
                    .allowsHitTesting(false)
                    .accessibilityHidden(true)
            }
            .animation(MobileStatusPillMotion.animation(reduceMotion: reduceMotion), value: showsDock)
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { bottomControlsHeight = $0 }
        }
        .ignoresSafeArea(.keyboard, edges: editing == nil ? .bottom : [])
        .onChange(of: isPresenting, initial: true) { _, value in presenting = value }
        .onDisappear { presenting = false }
        .onChange(of: intelligence?.writer.isWriting) { _, writing in
            if writing == true { penFollows = true }
        }
        .task(id: intelligence?.inkPhase == nil) {
            // Once the sheet has become the field's text, the refinements and Undo under it come into view too.
            guard intelligence?.inkPhase == nil, penFollows, intelligence?.lyricsBefore != nil else { return }
            try? await Task.sleep(for: .milliseconds(520))
            if !Task.isCancelled, let frame = lyricsFrame { followPen(frame) }
        }
        #if DEBUG
        .task { await automateLyrics() }
        #endif
        .sensoryFeedback(.selection, trigger: briefLoads)
        .sensoryFeedback(.error, trigger: studio.message) { _, message in message != nil }
        .fileImporter(isPresented: $choosingAudio, allowedContentTypes: [.audio]) { result in
            switch result {
            case .success(let url):
                let slot = audioSlot
                Task { await studio.importAudio(url, into: slot) }
            case .failure(let error) where error is CancellationError:
                break
            case .failure(let error as CocoaError) where error.code == .userCancelled:
                break
            case .failure(let error):
                studio.message = error.localizedDescription
            }
        }
        .sheet(isPresented: $pickingRecording, onDismiss: {
            // Files opens only after the Library sheet has gone, so the two presentations never overlap.
            if filesAfterLibrary {
                filesAfterLibrary = false
                choosingAudio = true
            }
        }) {
            MobileRecordingPicker(store: studio.libraryStore, revision: studio.recordingsRevision,
                                  role: audioSlot == .source ? "source" : "reference") { recording in
                do { try studio.useRecording(recording, in: audioSlot) }
                catch { studio.message = error.localizedDescription }
            } chooseFromFiles: {
                filesAfterLibrary = true
            }
            .presentationDetents([.medium, .large])
        }
        .sheet(isPresented: $pickingSound) {
            if let shelf {
                MobileSoundPicker(shelf: shelf, current: studio.sound?.id) { studio.useSound(shelf.selection($0)) }
            }
        }
        .sheet(isPresented: $showingPresets, onDismiss: {
            if saveAfterPresets {
                saveAfterPresets = false
                namingPreset = true
            }
        }) { presetPicker }
        .alert("Save preset", isPresented: $namingPreset) {
            TextField("Preset name", text: $presetName)
            Button("Save") { studio.savePreset(named: presetName) }
                .disabled(presetName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            Button("Cancel", role: .cancel) {}
        }
    }

    /// The writing desk and its companions. One column holds the desk and the style and advanced controls in
    /// either layout, so their fields, and the keyboard, survive the window crossing between one and two columns.
    @ViewBuilder private func columns(in geometry: GeometryProxy) -> some View {
        let two = usesColumns(geometry.size)
        let sideColumn = two && (listeningTake != nil || !studio.starterPresets.isEmpty)
        HStack(alignment: .top, spacing: Self.columnGap) {
            VStack(alignment: .leading, spacing: two ? 28 : (compact ? 22 : 26)) {
                // The desk and the disclosures are type-erased: as one nested type the form is too deep for the
                // runtime to describe on an iPhone's 1 MB main-thread stack, and the app crashed on launch. Each
                // erased part keeps one concrete type, so identity and the transitions inside it are unaffected.
                AnyView(writingDesk)
                // The row of jackets under the desk is what a pill arriving below could cover at rest.
                Group {
                    if two {
                        recentTakes
                    } else if !studio.starterPresets.isEmpty {
                        presetShelf(sidebar: false, jackets: true)
                    }
                }
                .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: {
                    shelfFrame = $0.height > 1 ? $0 : nil
                }
                .onDisappear { shelfFrame = nil }
                AnyView(disclosureControls.disabled(rendering))
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if sideColumn {
                VStack(alignment: .leading, spacing: 28) {
                    // The take on the turntable heads the side column, beside the desk,
                    // so it never moves the brief or Generate.
                    if let take = listeningTake, let player {
                        MobileComposeListening(take: take, player: player) { studio.message = $0 }
                    }
                    if !studio.starterPresets.isEmpty {
                        // Full jackets when the window is tall enough to show them beside the desk.
                        presetShelf(sidebar: true, jackets: geometry.size.height >= 680)
                    }
                }
                .frame(width: sideColumnWidth(in: geometry.frame(in: .global)))
            }
        }
    }

    private func performPrimaryAction() {
        editing = nil
        finishTyping()
        action.perform(openModels: openModels)
    }

    private var introduction: some View {
        MobileStudioHeader(lead: "Compose", accent: "studio.") {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 14) { mastheadDetails }
                VStack(alignment: .leading, spacing: 0) { mastheadDetails }
            }
        } artwork: {
            // While a take renders its own pressing is the page's record, so the masthead's art stands aside.
            Group {
                if isAudio {
                    StudioInstrument(page: .audio, animatesEntrance: false)
                } else {
                    StudioPressing(mode: studio.draft.mode, tags: studio.draft.tags, expanded: advanced, turnover: briefLoads)
                }
            }
            // It recedes a little as it fades for the render page, and settles back into place as the form returns,
            // in step with the page's own cross-fade.
            .opacity(stageRun == nil ? 1 : 0)
            .scaleEffect(stageRun == nil || reduceMotion ? 1 : 0.94)
            .animation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout, value: stageRun == nil)
        }
        // The masthead and its model pill stop growing at the first accessibility size, so a large type size
        // leaves room for the page's own content.
        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { mastheadHeight = $0 }
    }

    @ViewBuilder private var mastheadDetails: some View {
        // The model's status always heads the page, so the masthead keeps one height whether or not a model is set up.
        modelStatus
        if isAudio || studio.starterPresets.isEmpty {
            presetBrowser
        }
    }

    /// Model readiness in the masthead. Models lives here rather than in the tab bar on a phone.
    private var modelStatus: some View {
        let ready = studio.installed
        let name = action.modelName
        return Button {
            editing = nil
            openModels()
        } label: {
            HStack(spacing: 6) {
                Image(systemName: ready ? "checkmark.circle.fill" : "shippingbox")
                    .foregroundStyle(ready ? StudioPalette.ink : .secondary)
                Text(ready ? "\(name) model" : "\(name) model · not set up")
                    .fixedSize(horizontal: false, vertical: true)
                Image(systemName: "chevron.right")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
            }
            .font(.footnote.weight(.semibold))
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(.white.opacity(0.08), in: Capsule())
            .overlay { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .hoverEffect(.highlight)
        .accessibilityLabel(ready ? "Model, \(name), ready" : "Model, \(name), not set up")
        .accessibilityHint("Opens Models.")
        .accessibilityIdentifier("compose-model-status")
        .disabled(rendering)
    }

    private var presetBrowser: some View {
        Button {
            editing = nil
            showingPresets = true
        } label: {
            HStack(spacing: 4) {
                Text("All presets")
                Image(systemName: "chevron.right").font(.caption2.weight(.semibold))
            }
            .font(.subheadline.weight(.medium))
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(StudioPalette.ink)
        .hoverEffect(.highlight)
        .accessibilityLabel("Choose a preset")
        .disabled(rendering)
    }

    @ViewBuilder private var writingDesk: some View {
        if isAudio { audioEditor } else { musicEditor }
        validation
    }

    private var musicEditor: some View {
        VStack(alignment: .leading, spacing: 14) {
            briefCard
            soundSection
            if typeSize.isAccessibilitySize {
                // At accessibility sizes the length takes the card's width in roomy segments, and Generate has a
                // full-width row of its own beneath it.
                VStack(alignment: .leading, spacing: 14) {
                    durationGroup(labelled: false)
                    primaryAction(fullWidth: true)
                }
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 12) {
                        durationGroup
                        Spacer(minLength: 0)
                        primaryAction(fullWidth: false)
                    }
                    // A narrower column keeps length and action on one row by letting the segments speak for
                    // themselves, as they do on a phone.
                    HStack(spacing: 12) {
                        durationGroup(labelled: false)
                        Spacer(minLength: 0)
                        primaryAction(fullWidth: false)
                    }
                    // Too narrow for one row, as in one half of a half-open iPhone Duo: the length stays with the
                    // brief and the action spans the card's width beneath it, rather than a short button hanging left.
                    VStack(alignment: .leading, spacing: 12) {
                        durationGroup
                        primaryAction(fullWidth: true)
                    }
                }
            }
        }
        .disabled(rendering)
    }

    private var audioEditor: some View {
        VStack(alignment: .leading, spacing: 16) {
            VStack(alignment: .leading, spacing: 12) {
                ViewThatFits(in: .horizontal) {
                    // A take from a clip is as long as the clip, so only sound matching chooses a length.
                    HStack(spacing: 8) {
                        modePicker.fixedSize(horizontal: true, vertical: false)
                        Spacer(minLength: 0)
                        if !studio.draft.followsSource { durationGroup }
                    }
                    VStack(alignment: .leading, spacing: 8) {
                        modePicker
                        if !studio.draft.followsSource { durationGroup }
                    }
                }
                let mode = studio.draft.mode
                recording(studio.draft.selectedAudio, slot: primaryAudioSlot, name: mode.requiresReferAudio ? "reference" : "source",
                          supportsRange: mode == .repaint)
                if mode == .cover {
                    if studio.draft.coverReference != nil || showCoverReference {
                        rule
                        Text("Reference recording (optional)").font(.headline)
                        recording(studio.draft.coverReference, slot: .coverReference, name: "reference", supportsRange: false)
                    } else {
                        Button("Add reference recording", systemImage: "plus") { showCoverReference = true }
                            .font(.subheadline)
                            .frame(minHeight: 44, alignment: .leading)
                            .tint(StudioPalette.ink)
                    }
                }
                if studio.importingAudio { ProgressView("Importing recording") }
            }
            .padding(14)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
            .overlay {
                RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule)
                    .allowsHitTesting(false)
            }
            .sensoryFeedback(.impact(weight: .light), trigger: audioDrops)
            briefCard
            soundSection
            primaryAction(fullWidth: true)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .disabled(rendering)
    }

    /// The personal sound the take renders in, and the way to one when none is chosen. A view of its own, so the
    /// form's type stays shallow: the iPhone's main thread has too little stack for the runtime to describe a deeper one.
    private var soundSection: MobileComposeSoundSection {
        MobileComposeSoundSection(studio: studio, shelf: shelf, choose: { pickingSound = true }, openModels: openModels)
    }

    private var modePicker: some View {
        Menu {
            ForEach(GenerationMode.studioModes) { mode in
                Button {
                    editing = nil
                    studio.draft.mode = mode
                } label: {
                    if mode == studio.draft.mode {
                        Label(mode.taskName, systemImage: "checkmark")
                    } else {
                        Text(mode.taskName)
                    }
                }
            }
        } label: {
            HStack(spacing: 8) {
                Text(studio.draft.mode.taskName)
                    .fixedSize(horizontal: false, vertical: true)
                Image(systemName: "chevron.down")
                    .font(.caption.weight(.semibold))
            }
            .font(.subheadline.weight(.medium))
            .foregroundStyle(.primary)
            .padding(.horizontal, 12)
            .frame(minHeight: 44)
            .background(.white.opacity(0.08), in: Capsule())
            .contentShape(.hoverEffect, Capsule())
            .hoverEffect(.highlight)
        }
        .accessibilityLabel("Music task")
        .accessibilityValue(studio.draft.mode.taskName)
    }

    /// Choosing a preset cross-fades the old brief into the new one.
    private var briefCard: some View {
        ZStack(alignment: .topLeading) {
            promptField
                .id(briefToken)
                .transition(.asymmetric(insertion: .opacity.combined(with: .offset(y: 6)), removal: .opacity))
        }
    }

    private var promptField: some View {
        let label = isAudio ? "Describe the change" : "Describe your music"
        let paper = Color(red: 0.115, green: 0.109, blue: 0.117)
        let ink = Color(red: 0.95, green: 0.93, blue: 0.89)
        return VStack(alignment: .leading, spacing: 0) {
            ViewThatFits(in: .horizontal) {
                HStack {
                    Text(label).fixedSize().accessibilityHidden(true)
                    Spacer(minLength: 4)
                    if !isAudio { modePicker.fixedSize() }
                }
                // Too narrow for one row, as on iPhone Duo's outer screen: the label heads the card with the
                // same breathing room it has beside the menu, and the menu sits under it.
                VStack(alignment: .leading, spacing: 8) {
                    Text(label).accessibilityHidden(true)
                    if !isAudio { modePicker }
                }
                .padding(.top, 12)
                .padding(.bottom, 9)
            }
            .font(.subheadline.weight(.semibold))
            // The mode menu gives the music card a 44 pt label row. The audio card's label keeps the same height.
            .frame(minHeight: 44, alignment: .leading)
            // The header keeps its own height, insets included, whichever row it takes; the field below gives way
            // instead, so a stacked header never loses its top inset to a short card.
            .fixedSize(horizontal: false, vertical: true)
            .padding(.vertical, 3)
            Divider().overlay(ink.opacity(0.25))
            let font = Font.system(compact ? .title3 : .title, design: .serif).italic()
            let placeholder = isAudio ? "Bring the drums forward" : "Gentle solo piano, slow and warm"
            // The placeholder is drawn below, because a field's own prompt keeps to one line and ends in an
            // ellipsis when the serif runs wider than the column.
            TextField(label, text: $studio.draft.prompt, prompt: Text(verbatim: ""), axis: .vertical)
                .font(font)
                .lineLimit(2...8)
                // The field always holds the whole brief, so its height, its accessibility value and a render
                // see it at once. A loaded brief types on in a copy drawn over it.
                .opacity(typedBrief == nil ? 1 : 0)
                .overlay(alignment: .topLeading) {
                    if let typedBrief {
                        Text(typedBrief)
                            .font(font)
                            .lineLimit(8)
                            .frame(maxWidth: .infinity, alignment: .topLeading)
                            .accessibilityHidden(true)
                            .allowsHitTesting(false)
                    }
                }
                .focused($editing, equals: .prompt)
                .accessibilityLabel(label)
                .accessibilityIdentifier("composeBrief")
                .frame(maxWidth: .infinity, minHeight: isAudio ? 80 : (compact ? 92 : 165), alignment: .topLeading)
                .overlay(alignment: .topLeading) {
                    if typedBrief == nil && studio.draft.prompt.isEmpty {
                        Text(placeholder)
                            .font(font)
                            .foregroundStyle(ink.opacity(0.6))
                            .accessibilityHidden(true)
                            .allowsHitTesting(false)
                    }
                }
                .padding(.top, 13)
                .padding(.bottom, 14)
                .contentShape(Rectangle())
                .onTapGesture { editing = .prompt }
                .onChange(of: editing) { _, field in
                    if field == .prompt { finishTyping() }
                }
                .onChange(of: studio.draft.prompt) { _, prompt in
                    // An edit, a mode switch or anything else that changes the brief ends the typing.
                    if prompt != typingTarget { finishTyping() }
                }
        }
        .padding(.horizontal, compact ? 16 : 21)
        .foregroundStyle(ink)
        .tint(StudioPalette.cobalt)
        .environment(\.colorScheme, .dark)
        .background(paper, in: .rect(cornerRadius: 6))
        .overlay {
            RoundedRectangle(cornerRadius: 6)
                .strokeBorder(editing == .prompt ? StudioPalette.ink : ink.opacity(0.25), lineWidth: editing == .prompt ? 2 : 0.75)
                .allowsHitTesting(false)
        }
    }

    private var durationGroup: some View { durationGroup(labelled: true) }

    private func durationGroup(labelled: Bool) -> some View {
        HStack(spacing: 9) {
            if labelled && !compact && !typeSize.isAccessibilitySize {
                Label("Length", systemImage: "clock")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
            }
            MobileStudioSegments {
                ForEach(MobilePreset.allCases) { preset in
                    let selected = preset == studio.draft.duration
                    Button {
                        studio.draft.duration = preset
                    } label: {
                        Text("\(preset.rawValue)s")
                            .monospacedDigit()
                            .frame(minWidth: 53, maxWidth: typeSize.isAccessibilitySize ? .infinity : nil)
                    }
                    .buttonStyle(MobileStudioSegmentStyle(selected: selected))
                    .accessibilityLabel("\(preset.rawValue) seconds")
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
            .accessibilityLabel("Clip length")
        }
        .fixedSize(horizontal: !typeSize.isAccessibilitySize, vertical: false)
    }

    private func primaryAction(fullWidth: Bool) -> some View {
        // ⌘↩ belongs to whichever copy is live, and to neither behind one of Compose's own sheets.
        MobileComposeActionButton(action: action, fullWidth: fullWidth, takesShortcut: !showsDock && !isPresenting,
                                  run: performPrimaryAction)
            .modifier(InlineActionTracker(viewport: Self.viewport, frame: $inlineActionFrame))
            // Never two live primary buttons: while the dock shows, the inline one is inert.
            .allowsHitTesting(!showsDock)
            .accessibilityHidden(showsDock)
    }

    /// A recording slot. Audio from Library, Files or another app drops straight into the slot it lands on.
    private func recording(_ input: MobileAudioInput?, slot: MobileComposeAudioSlot,
                           name: String, supportsRange: Bool) -> some View {
        let targeted = dropTarget == slot
        return recordingContents(input, slot: slot, name: name, supportsRange: supportsRange)
            // The whole slot takes a drop, the space beside its name included, not only its text and controls.
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(.rect)
            .background {
                RoundedRectangle(cornerRadius: 10)
                    .fill(targeted ? StudioPalette.cobalt.opacity(0.13) : .clear)
                    .padding(-7)
            }
            .overlay {
                RoundedRectangle(cornerRadius: 10)
                    .strokeBorder(targeted ? StudioPalette.ink : .clear, lineWidth: 2)
                    .padding(-7)
                    .allowsHitTesting(false)
            }
            .dropDestination(for: MobileDroppedAudio.self) { items, _ in
                dropAudio(items, into: slot)
            } isTargeted: { inside in
                withAnimation(reduceMotion ? nil : MobileStudioMotion.press) {
                    if inside { dropTarget = slot } else if dropTarget == slot { dropTarget = nil }
                }
            }
    }

    @ViewBuilder private func recordingContents(_ input: MobileAudioInput?, slot: MobileComposeAudioSlot,
                                                name: String, supportsRange: Bool) -> some View {
        if let input {
            VStack(alignment: .leading, spacing: 12) {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) {
                        Text(input.name)
                            .font(.headline)
                        Spacer(minLength: 0)
                        recordingActions(slot: slot, name: name)
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        Text(input.name).font(.headline)
                        recordingActions(slot: slot, name: name)
                    }
                }
                if input.isAvailable {
                    let available = min(input.duration, Double(studio.draft.renderPreset.rawValue))
                    MobileComposeWaveform(waveforms: waveforms, input: input,
                                          duration: available,
                                          previewDuration: available,
                                          range: supportsRange ? studio.draft.editableRepaintRange : nil) { range in
                        editing = nil
                        var updated = studio.draft
                        updated.setRepaintRange(range)
                        studio.draft = updated
                    }
                }
                if supportsRange {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 10) { endpointFields }
                        VStack(spacing: 8) { endpointFields }
                    }
                }
                Text(studio.draft.inputPolicy(for: input, isReference: slot != .source))
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        } else {
            VStack(alignment: .leading, spacing: 8) {
                Text("Choose a \(name) recording")
                    .font(.subheadline.weight(.semibold))
                    .accessibilityHidden(true)
                if !recentRecordings.isEmpty {
                    MobileRecentSleeves(title: "Recent recordings", items: recentRecordings, name: \.title, tags: { _ in [] },
                                        hint: "Uses this recording as the \(name).") { recording in
                        editing = nil
                        do { try studio.useRecording(recording, in: slot) }
                        catch { studio.message = error.localizedDescription }
                    }
                    .padding(.vertical, 4)
                }
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) { audioRoutes(slot: slot, name: name) }
                    VStack(alignment: .leading, spacing: 8) { audioRoutes(slot: slot, name: name) }
                }
                if !compact {
                    Text("Or drop an audio file here.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
            .disabled(studio.importingAudio)
            .task(id: studio.recordingsRevision) { await loadRecentRecordings() }
        }
    }

    private var primaryAudioSlot: MobileComposeAudioSlot {
        studio.draft.mode.requiresReferAudio ? .reference : .source
    }

    /// The newest Library recordings whose audio is still on disk.
    private func loadRecentRecordings() async {
        let contents = await studio.libraryStore.contents()
        guard !Task.isCancelled else { return }
        recentRecordings = Array(contents.recordings.lazy.filter { !contents.missingAudio.contains($0.id) }.prefix(3))
    }

    private func dropAudio(_ items: [MobileDroppedAudio], into slot: MobileComposeAudioSlot) -> Bool {
        // A slot takes one recording. Every private copy not handed to the importer goes at once.
        guard !rendering, !studio.importingAudio, let item = items.first else {
            items.forEach { $0.discard() }
            return false
        }
        items.dropFirst().forEach { $0.discard() }
        editing = nil
        audioDrops &+= 1
        Task {
            await studio.importAudio(item.url, into: slot)
            item.discard()
        }
        return true
    }

    /// A recording can come from Library, without importing it again, or from Files.
    @ViewBuilder private func audioRoutes(slot: MobileComposeAudioSlot, name: String) -> some View {
        Button { chooseFromLibrary(slot) } label: {
            Label("From Library", systemImage: "square.stack")
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .accessibilityLabel("Choose \(name) from Library")
        Button { chooseAudio(slot) } label: {
            Label("From Files", systemImage: "folder")
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .accessibilityLabel("Choose \(name) from Files")
    }

    private func recordingActions(slot: MobileComposeAudioSlot, name: String) -> some View {
        HStack(spacing: 0) {
            Menu {
                Button("From Library", systemImage: "square.stack") { chooseFromLibrary(slot) }
                Button("From Files", systemImage: "folder") { chooseAudio(slot) }
            } label: {
                Label("Replace \(name)", systemImage: "arrow.triangle.2.circlepath")
                    .labelStyle(.iconOnly)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .accessibilityLabel("Replace \(name)")
            Button { clearAudio(slot) } label: {
                Label("Clear \(name)", systemImage: "xmark")
                    .labelStyle(.iconOnly)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
        }
        .buttonStyle(.plain)
        .foregroundStyle(StudioPalette.ink)
        .disabled(studio.importingAudio)
    }

    private func chooseAudio(_ slot: MobileComposeAudioSlot) {
        editing = nil
        audioSlot = slot
        choosingAudio = true
    }

    private func chooseFromLibrary(_ slot: MobileComposeAudioSlot) {
        editing = nil
        audioSlot = slot
        pickingRecording = true
    }

    private func clearAudio(_ slot: MobileComposeAudioSlot) {
        switch slot {
        case .source: studio.draft.source = nil
        case .reference: studio.draft.reference = nil
        case .coverReference: studio.draft.coverReference = nil
        }
    }

    @ViewBuilder private var endpointFields: some View {
        endpoint("Start", field: .start, value: $studio.draft.repaintStart)
        endpoint("End", field: .end, value: $studio.draft.repaintEnd)
    }

    private func endpoint(_ name: String, field: Field, value: Binding<String>) -> some View {
        HStack(spacing: 8) {
            Text(name).foregroundStyle(.secondary).accessibilityHidden(true)
            TextField(name, text: value)
                .keyboardType(.decimalPad)
                .monospacedDigit()
                .multilineTextAlignment(.trailing)
                .focused($editing, equals: field)
                .accessibilityLabel("\(name) of repaint range, seconds")
            Text("s").foregroundStyle(.secondary).accessibilityHidden(true)
        }
        .font(.subheadline)
        .padding(.horizontal, 10)
        .frame(minHeight: 44)
        .background(.white.opacity(0.07), in: .rect(cornerRadius: 8))
        .overlay {
            RoundedRectangle(cornerRadius: 8)
                .strokeBorder(editing == field ? StudioPalette.ink : StudioPalette.rule)
                .allowsHitTesting(false)
        }
    }

    private var disclosureControls: some View {
        VStack(spacing: 0) {
            rule
            disclosure("Style & lyrics", icon: "square.3.layers.3d", expanded: $styleExpanded) {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Style tags").font(.subheadline.weight(.semibold)).accessibilityAddTraits(.isHeader)
                    MobileStyleTagEditor(tags: $studio.draft.tags, pending: $studio.pendingTag,
                                         focus: $editing, commit: studio.commitPendingTag)
                    MobileLyricDesk(studio: studio, intelligence: intelligence, focus: $editing,
                                    viewport: Self.viewport, onPen: followPen)
                        .padding(.top, 4)
                        .onGeometryChange(for: CGRect.self) { [viewport = Self.viewport] in
                            $0.frame(in: .named(viewport))
                        } action: { lyricsFrame = $0 }
                        .onDisappear { lyricsFrame = nil }
                }
            }
            rule
            disclosure("Advanced", icon: "slider.horizontal.3", expanded: $advanced) {
                MobileAdvancedPanel { advancedControls }
            }
            rule
        }
    }

    private func disclosure<Content: View>(_ title: String, icon: String, expanded: Binding<Bool>,
                                             @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Button {
                if expanded.wrappedValue { editing = nil }
                if expanded.wrappedValue { studio.commitPendingTag() }
                expanded.wrappedValue.toggle()
            } label: {
                HStack(spacing: 12) {
                    Label(title, systemImage: icon)
                        .font(.body)
                    Spacer(minLength: 8)
                    Image(systemName: expanded.wrappedValue ? "chevron.down" : "chevron.right")
                        .font(.footnote.weight(.semibold))
                }
                .frame(minHeight: 48)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .hoverEffect(.highlight)
            .accessibilityValue(expanded.wrappedValue ? "Expanded" : "Collapsed")
            if expanded.wrappedValue {
                content()
                    .padding(.top, 4)
                    .padding(.bottom, 16)
            }
        }
    }

    @ViewBuilder private var advancedControls: some View {
        MobileAdvancedRow(title: "Music model", helper: "Which model makes the take.") {
            Picker("Music model", selection: $studio.draft.profile) {
                if MobileRenderProfile.supportsFlash && studio.draft.mode == .text2music {
                    Text(MobileRenderProfile.flash.label).tag(MobileRenderProfile.flash)
                }
                Text(MobileRenderProfile.sft.label).tag(MobileRenderProfile.sft)
                if studio.turboInstalled || studio.profile == .turbo {
                    Text(MobileRenderProfile.turbo.label).tag(MobileRenderProfile.turbo)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
        }
        if studio.profile.variant.respectsCFG {
            let guidance = MobileComposition.display(studio.draft.guidance)
            MobileAdvancedRow(title: "Guidance", helper: "How closely to follow the brief.",
                              value: guidance, placement: .below) {
                StudioSlider("Guidance", value: $studio.draft.guidance, in: 1...20, step: 0.5,
                             valueText: guidance, identifier: "compose-guidance")
            }
        }
        MobileAdvancedRow(title: "Schedule shift", helper: "Higher values spend more steps on overall structure.") {
            Picker("Schedule shift", selection: $studio.draft.scheduleShift) {
                ForEach(1...3, id: \.self) { Text("\($0)").tag($0) }
            }
            .pickerStyle(.menu)
            .labelsHidden()
        }
        MobileAdvancedRow(title: "Seed",
                          helper: "Same seed and brief give the same take. Leave empty for a new one each time.") {
            TextField("Random", text: $studio.draft.seedText)
                .keyboardType(.numbersAndPunctuation)
                .multilineTextAlignment(.trailing)
                .monospacedDigit()
                .focused($editing, equals: .seed)
                .accessibilityLabel("Seed")
                .padding(.horizontal, 10)
                .frame(minWidth: 96, maxWidth: 160, minHeight: 44)
                .background(.white.opacity(0.07), in: .rect(cornerRadius: 8))
                .overlay {
                    RoundedRectangle(cornerRadius: 8)
                        .strokeBorder(editing == .seed ? StudioPalette.ink : StudioPalette.rule)
                        .allowsHitTesting(false)
                }
        }
        if studio.profile != .flash {
            MobileAdvancedRow(title: "Compute", helper: "Where the denoiser runs.") {
                Picker("Compute", selection: $studio.draft.compute) {
                    ForEach(MobileDecoderCompute.allCases) { Text($0.label).tag($0) }
                }
                .pickerStyle(.menu)
                .labelsHidden()
            }
        }
        if studio.draft.mode == .repaint {
            MobileAdvancedRow(title: "Crossfade", helper: "How gently the redrawn part blends into the clip.",
                              value: "\(MobileComposition.display(Double(studio.draft.repaintFadeFrames) / 25)) sec") {
                Stepper("Crossfade", value: $studio.draft.repaintFadeFrames, in: 1...25)
                    .labelsHidden()
            }
            let preservation = studio.draft.repaintInjectionRatio.formatted(.percent)
            MobileAdvancedRow(title: "Source preservation", helper: "How much of the original part to keep.",
                              value: preservation, placement: .below) {
                StudioSlider("Source preservation", value: $studio.draft.repaintInjectionRatio, in: 0...1, step: 0.05,
                             valueText: preservation, identifier: "compose-source-preservation")
            }
        }
    }

    /// One next step at a time: a missing recording first, then a missing model, which the button itself offers.
    @ViewBuilder private var validation: some View {
        if let message = studio.message {
            Text(message).font(.footnote).foregroundStyle(.red)
        } else if let issue = studio.validationIssue, studio.installed || action.missingAudio {
            Text(issue).font(.footnote).foregroundStyle(.secondary)
        } else if studio.installed && !MobileStudio.supportsInference {
            Text("Generate on a physical iPhone or iPad.")
                .font(.footnote)
                .foregroundStyle(.secondary)
        }
    }

    /// The render page: the take's pressing with its progress, then the brief and Cancel.
    private func renderStage(_ run: RenderMeasurement, in geometry: GeometryProxy) -> some View {
        let frame = geometry.frame(in: .global)
        let rowWidth = min(geometry.size.width, 1080) - (compact ? 40 : 56)
        let spacing: CGFloat = compact ? 22 : 26
        // The masthead, the rule and the stack's spacing sit above the page, and its bottom margin below.
        let room = CGSize(width: rowWidth, height: geometry.size.height - topPadding - mastheadHeight - 2 * spacing - 0.5 - 32)
        // The pressing sits beside the words wherever the form uses two columns, and on a half-open hinge.
        let wide = (usesColumns(geometry.size) || (foldLine != nil && !compact && !typeSize.isAccessibilitySize))
            && rowWidth >= 560
        let rowMinX = frame.minX + (frame.width - min(frame.width, 1080)) / 2 + 28
        let folded = MobileFold.leadingWidth(foldLine: foldLine, rowMinX: rowMinX, rowWidth: rowWidth, gutter: 30,
                                             minimumLeading: 260, minimumTrailing: 240)
        let ended = studio.composeActive == nil
        return MobileRenderStage(run: run,
                                 activity: ended ? nil : studio.renderActivity,
                                 outcome: ended ? run.status : nil, cancelling: studio.cancelling, room: room,
                                 wide: wide, foldedHeroWidth: folded, sleeveHidden: handedOff,
                                 cover: studio.history.first { $0.id == run.id }?.coverURL,
                                 cancel: { studio.cancel() }, settled: { pressingRested(run.id) },
                                 onSleeveFrame: { [pressingSleeve] in pressingSleeve.rect = $0 })
    }

    /// A render that ends while its page is on screen stays there while the pressing comes to rest.
    private func renderChanged(from old: UUID?, to id: UUID?) {
        if let id {
            ending = nil
            restedEnding = nil
            handedOff = false
            if onScreen { sleeveSession?.pressing = id }
            return
        }
        guard onScreen, let old, let result = studio.history.first(where: { $0.id == old }) else {
            sleeveSession?.pressing = nil
            return
        }
        var quiet = Transaction()
        quiet.disablesAnimations = true
        withTransaction(quiet) { ending = result }
    }

    private func pressingRested(_ id: UUID) {
        guard ending?.id == id, restedEnding != id else { return }
        if ending?.status == .complete { pressedTakes += 1 }
        restedEnding = id
    }

    /// Returns to the form. A pressed take's sleeve travels on into the take-ready pill; Reduce Motion fades the
    /// pill in instead.
    private func closeEnding() {
        guard let run = ending else { return }
        let sleeve = pressingSleeve.rect
        if run.status == .complete, !reduceMotion, onScreen, !sleeve.isEmpty, !sleeve.isInfinite, !sleeve.isNull {
            sleeveSession?.handoff = MobileSleeveHandoff(id: run.id, title: run.libraryTitle, tags: run.libraryTags,
                                                         origin: sleeve,
                                                         cover: studio.history.first { $0.id == run.id }?.coverURL)
            handedOff = true
        }
        withAnimation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout) {
            sleeveSession?.pressing = nil
            ending = nil
        }
        restedEnding = nil
    }

    /// Keeps lyric ink's newest line in view as the sheet grows down the page, unless the musician has scrolled
    /// away themselves. The page only ever moves down to the pen, never back.
    private func followPen(_ pen: CGRect) {
        // A field being edited keeps its place: the page never scrolls away from the caret.
        guard penFollows, editing == nil, stageRun == nil, viewportSize.height > 0 else { return }
        // Clear of the dock and the tab bar, whichever lie over the page's foot.
        let floor = viewportSize.height - bottomControlsHeight - 28
        let deficit = pen.maxY - floor
        // A sheet taller than the page keeps its newest line in view, its first lines scrolling away above.
        guard deficit > 1 else { return }
        withAnimation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout) {
            scrollPosition.scrollTo(y: scrollOffset + deficit)
        }
    }

    #if DEBUG
    /// `--ui-auto-lyrics "<brief>"` and its companions (see `MobileIntelligence.Debug`): writes lyrics on Compose
    /// as a tap would, and optionally stops, refines and undoes.
    private func automateLyrics() async {
        typealias Debug = MobileIntelligence.Debug
        guard let brief = Debug.autoLyrics, let intelligence, Debug.once("lyrics") else { return }
        studio.draft.mode = .text2music
        studio.draft.prompt = brief
        if let length = Debug.option(MobileStudio.autoLengthFlag).flatMap(Int.init).flatMap(MobilePreset.init(rawValue:)) {
            studio.draft.duration = length
        }
        styleExpanded = true
        try? await Task.sleep(for: .seconds(0.4))
        if let tags = Debug.autoTags { studio.draft.tagsText = tags }
        try? await Task.sleep(for: .seconds(0.8))
        if let frame = lyricsFrame {
            withAnimation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout) {
                scrollPosition.scrollTo(y: max(0, scrollOffset + frame.minY - 96))
            }
        }
        while intelligence.lyricAvailability == nil { try? await Task.sleep(for: .milliseconds(100)) }
        try? await Task.sleep(for: .seconds(0.9))
        let request = intelligence.lyricBrief(for: studio.draft)
        guard intelligence.lyricAvailability == .available, !request.isInstrumental else {
            Debug.report("lyrics", "not offered: availability=\(MobileIntelligence.describe(intelligence.lyricAvailability)) instrumental=\(request.isInstrumental)")
            return
        }
        intelligence.writeLyrics(for: request, undoManager: undoManager)
        Debug.report("lyrics", "writing \(request.plan.kinds.map(\.rawValue))")
        if let stop = Debug.autoLyricsStop {
            try? await Task.sleep(for: .seconds(stop))
            intelligence.stopLyrics()
            Debug.report("lyrics", "stopped with \(intelligence.writer.sheet.lineCount) lines")
        }
        await settle(intelligence)
        Debug.report("lyrics finished", "state=\(intelligence.writer.state) lines=\(LyricSheet(parsing: studio.draft.lyrics).lineCount)")
        if let refinement = Debug.autoLyricsRefine {
            try? await Task.sleep(for: .seconds(1.6))
            intelligence.refineLyrics(refinement, for: intelligence.lyricBrief(for: studio.draft), undoManager: undoManager)
            Debug.report("lyrics", "refining \(refinement.rawValue)")
            await settle(intelligence)
            Debug.report("lyrics refined", "lines=\(LyricSheet(parsing: studio.draft.lyrics).lineCount)")
        }
        if Debug.autoLyricsUndo {
            try? await Task.sleep(for: .seconds(2))
            undoManager?.undo()
            Debug.report("lyrics undone", "lines=\(LyricSheet(parsing: studio.draft.lyrics).lineCount)")
        }
    }

    private func settle(_ intelligence: MobileIntelligence) async {
        try? await Task.sleep(for: .milliseconds(200))
        while intelligence.writer.isWriting || intelligence.inkPhase != nil {
            try? await Task.sleep(for: .milliseconds(100))
        }
    }
    #endif

    private func presetShelf(sidebar: Bool, jackets: Bool) -> some View {
        VStack(alignment: .leading, spacing: 13) {
            let heading = Text("Start with a preset")
                .font(.system(.title2, design: .serif).italic())
                .accessibilityAddTraits(.isHeader)
            if isAudio {
                heading
            } else {
                // The link sits on the title's baseline. A column too narrow for both, as beside the brief on an
                // open iPhone Duo, keeps the title alone and closes the shelf with the link instead.
                ViewThatFits(in: .horizontal) {
                    HStack(alignment: .firstTextBaseline) {
                        heading.fixedSize()
                        Spacer(minLength: 8)
                        presetBrowser.fixedSize()
                    }
                    .onAppear { shelfLinkAtEnd = false }
                    heading
                        .onAppear { shelfLinkAtEnd = true }
                }
            }
            let presets = Array(studio.starterPresets.reversed())
            if sidebar && jackets {
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 132), spacing: 16, alignment: .topLeading)],
                          alignment: .leading, spacing: 18) {
                    ForEach(presets) { preset in
                        Button { choosePreset(preset) } label: {
                            VStack(alignment: .leading, spacing: 9) {
                                RecordSleeve(name: preset.name, tags: preset.composition.tags)
                                    .aspectRatio(1, contentMode: .fit)
                                presetCaption(preset)
                            }
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(MobileJacketButtonStyle())
                    }
                }
            } else if sidebar {
                ForEach(Array(presets.enumerated()), id: \.element.id) { index, preset in
                    if index > 0 { rule }
                    Button { choosePreset(preset) } label: {
                        HStack(spacing: 15) {
                            RecordSleeve(name: preset.name, tags: preset.composition.tags)
                                .frame(width: 84, height: 84)
                            presetCaption(preset)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(MobileJacketButtonStyle())
                }
            } else {
                let jacket = Self.shelfJacketWidth(row: shelfWidth + shelfInset, minimum: typeSize.isAccessibilitySize ? 176 : 124)
                // The shelf runs out to the edge of the page, and its jackets are sized so the last one in view
                // always shows about two fifths of itself: a deliberate peek that says the row scrolls on.
                ScrollView(.horizontal) {
                    HStack(alignment: .top, spacing: Self.shelfSpacing) {
                        ForEach(presets) { preset in
                            Button { choosePreset(preset) } label: {
                                VStack(alignment: .leading, spacing: 9) {
                                    RecordSleeve(name: preset.name, tags: preset.composition.tags)
                                    presetCaption(preset)
                                }
                                .frame(width: jacket, alignment: .leading)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(MobileJacketButtonStyle())
                        }
                    }
                    .scrollTargetLayout()
                }
                .contentMargins(.horizontal, shelfInset, for: .scrollContent)
                .scrollTargetBehavior(.viewAligned)
                .scrollIndicators(.hidden)
                // The peek ends at the page's safe edge, softly, rather than running under a side tab bar: the
                // jacket in part view fades across most of what shows of it, so it reads as one going on round
                // the corner rather than one cut off.
                .mask {
                    let span = max(shelfWidth + 2 * shelfInset, 44)
                    let fade = min(max(Self.shelfPeek(row: shelfWidth + shelfInset, jacket: jacket) * 0.8, 28), span / 3)
                    LinearGradient(stops: [.init(color: .black, location: 0),
                                           .init(color: .black, location: 1 - fade / span),
                                           .init(color: .black.opacity(0), location: 1)],
                                   startPoint: .leading, endPoint: .trailing)
                }
                .padding(.horizontal, -shelfInset)
            }
            if shelfLinkAtEnd && !isAudio { presetBrowser }
        }
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { shelfWidth = $0 }
        .disabled(rendering)
    }

    private static let shelfSpacing: CGFloat = 14
    /// The page's side margin, which the preset shelf scrolls into.
    private var shelfInset: CGFloat { compact ? 20 : 28 }

    /// A jacket width for a shelf whose visible row, from the first jacket to the page edge, is `row` wide:
    /// as many whole jackets as fit at `minimum` or more, plus 40% of the next, up to half as wide again as `minimum`.
    static func shelfJacketWidth(row: CGFloat, minimum: CGFloat, spacing: CGFloat = 14, peek: CGFloat = 0.4) -> CGFloat {
        guard row > 0 else { return minimum }
        var count = 1
        while (row - CGFloat(count + 1) * spacing) / (CGFloat(count + 1) + peek) >= minimum { count += 1 }
        let width = (row - CGFloat(count) * spacing) / (CGFloat(count) + peek)
        return min(max(width, minimum), (minimum * 1.45).rounded()).rounded(.down)
    }

    /// How much of the last jacket in view shows on a shelf row `row` wide, from the first jacket to the page edge.
    static func shelfPeek(row: CGFloat, jacket: CGFloat, spacing: CGFloat = 14) -> CGFloat {
        guard jacket > 0 else { return 0 }
        let whole = ((row + spacing) / (jacket + spacing)).rounded(.down)
        return max(0, row - whole * (jacket + spacing))
    }

    private func choosePreset(_ preset: MobileNamedPreset) {
        loadBrief { studio.loadPreset(preset) }
    }

    /// Cross-fades the old brief out while the new one types on, and turns the masthead sleeve over.
    private func loadBrief(_ load: () -> Void) {
        editing = nil
        briefLoads &+= 1
        withAnimation(reduceMotion ? nil : MobileStudioMotion.quick) {
            load()
            briefToken &+= 1
        }
        typeBrief()
    }

    /// Types the loaded brief on over about 400 ms. The draft already holds the whole brief, so a render,
    /// a save or a relaunch never sees part of it. Reduce Motion and VoiceOver get it at once.
    private func typeBrief() {
        finishTyping()
        let full = studio.draft.prompt
        let brief = Array(full)
        guard !reduceMotion, !voiceOver, brief.count > 1 else { return }
        let frames = 24
        let generation = typingGeneration
        typingTarget = full
        typedBrief = String(brief.prefix(max(1, brief.count / frames)))
        typing = Task {
            for frame in 2...frames {
                try? await Task.sleep(for: .milliseconds(400 / frames))
                // A newer brief or an edit owns the typing state now.
                guard !Task.isCancelled, generation == typingGeneration else { return }
                typedBrief = String(brief.prefix(brief.count * frame / frames))
            }
            finishTyping()
        }
    }

    private func finishTyping() {
        guard typedBrief != nil || typing != nil else { return }
        typingGeneration &+= 1
        typing?.cancel()
        typing = nil
        typingTarget = nil
        typedBrief = nil
    }

    /// Recent finished takes beside the brief on iPad. Tapping one loads its brief, as Reuse brief does in Library.
    @ViewBuilder private var recentTakes: some View {
        let takes = Array(studio.history.lazy.filter { $0.status == .complete }.prefix(4))
        if !takes.isEmpty {
            MobileRecentSleeves(title: "Recent takes", style: .section, items: takes, name: \.libraryTitle, tags: \.libraryTags,
                                hint: "Loads this take’s brief.") { run in
                loadBrief { studio.reuse(run) }
            }
        }
    }

    private func presetCaption(_ preset: MobileNamedPreset) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(preset.name).font(.headline)
            Text(preset.composition.tags.prefix(2).map { $0.capitalized }.joined(separator: " · "))
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .multilineTextAlignment(.leading)
    }

    private var presetPicker: some View {
        NavigationStack {
            List {
                if !studio.starterPresets.isEmpty {
                    Section("Starter presets") {
                        ForEach(Array(studio.starterPresets.reversed())) { preset in
                            presetRow(preset, sleeveSize: 44, showsDetails: true)
                        }
                    }
                }
                if !studio.presets.isEmpty {
                    Section("Saved presets") {
                        ForEach(studio.presets) { preset in
                            presetRow(preset, sleeveSize: 44, showsDetails: true)
                        }
                        .onDelete(perform: studio.removePresets)
                    }
                }
                Section {
                    Button("Save current preset", systemImage: "bookmark.badge.plus") {
                        presetName = ""
                        saveAfterPresets = true
                        showingPresets = false
                    }
                    .frame(minHeight: 44)
                }
            }
            .scrollContentBackground(.hidden)
            .background(StudioPalette.backdrop)
            .navigationTitle("Presets")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") { showingPresets = false }
                }
            }
        }
    }

    private func presetRow(_ preset: MobileNamedPreset, sleeveSize: CGFloat, showsDetails: Bool) -> some View {
        Button {
            choosePreset(preset)
            showingPresets = false
        } label: {
            HStack(spacing: 11) {
                RecordSleeve(name: preset.name, tags: preset.composition.tags, lifted: false)
                    .frame(width: sleeveSize, height: sleeveSize)
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    Text(preset.name)
                        .font(.headline)
                        .foregroundStyle(.primary)
                    if showsDetails {
                        Text("\(preset.composition.mode.taskName) · \(preset.composition.duration.rawValue) seconds")
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
                Spacer(minLength: 0)
            }
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    private var rule: some View {
        Rectangle().fill(StudioPalette.rule)
            .frame(height: 1 / 2)
            .accessibilityHidden(true)
    }
}

/// Printed jackets press in slightly under a finger and lift under a pointer.
struct MobileJacketButtonStyle: ButtonStyle {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.98 : 1)
            .opacity(configuration.isPressed ? 0.85 : 1)
            .animation(reduceMotion ? nil : MobileStudioMotion.press, value: configuration.isPressed)
            .hoverEffect(.lift)
    }
}

/// A frame kept outside SwiftUI's observation, for geometry that is only read in response to an event.
@MainActor private final class MobileSleeveFrame {
    var rect = CGRect.zero
}

/// The inline primary row in the page, and the height of the scroll-edge bar over the page's top.
private struct InlineActionFrame: Equatable {
    var frame: CGRect
    /// The same frame in global coordinates, to compare with a status pill.
    var global: CGRect
    var topInset: CGFloat
    /// The copy of the row that reported it.
    var owner: UUID
}

/// Reports where the inline primary row sits in the visible page. Only the copy on screen reports, and a copy
/// that leaves clears it, so a layout switching between rows never leaves a stale frame behind.
private struct InlineActionTracker: ViewModifier {
    let viewport: String
    @Binding var frame: InlineActionFrame?
    @Environment(\.studioScrollEdgeInset) private var topInset
    @State private var owner = UUID()

    func body(content: Content) -> some View {
        let inset = topInset
        let viewport = viewport
        let owner = owner
        return content
            .onGeometryChange(for: InlineActionFrame.self) { proxy in
                InlineActionFrame(frame: proxy.frame(in: .named(viewport)), global: proxy.frame(in: .global),
                                  topInset: inset, owner: owner)
            } action: { frame = $0 }
            .onDisappear { if frame?.owner == owner { frame = nil } }
    }
}

/// Compose's "In your sound" row, or the offer of a sound when the musician has one to use.
struct MobileComposeSoundSection: View {
    @Bindable var studio: MobileStudio
    let shelf: MobileSoundShelf?
    let choose: () -> Void
    let openModels: () -> Void

    var body: some View {
        if let shelf, let sound = studio.sound {
            MobileSoundInUse(shelf: shelf, sound: sound, issue: studio.soundIssue, profile: studio.profile,
                             turboInstalled: studio.turboInstalled, installed: studio.isInstalled,
                             choose: choose, remove: { studio.useSound(nil) },
                             setProfile: { studio.profile = $0 }, openModels: openModels)
                .padding(.top, 6)
                .transition(.opacity)
        } else if let shelf, !shelf.usable.isEmpty {
            MobileSoundOffer(choose: choose)
                .transition(.opacity)
        }
    }
}
