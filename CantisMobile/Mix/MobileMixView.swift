import SwiftUI
import UniformTypeIdentifiers

struct MobileMixView: View {
    enum PickerPurpose { case audio, exportFolder }

    private static let compactTransportHeight: CGFloat = 44
    private static let compactTimelineSpacing: CGFloat = 12
    private static let compactTimelineInset: CGFloat = 8
    private static let focusedHeaderHeight: CGFloat = 44
    /// The mix's name is set like a take's or a recording's title: serif italic, the studio's display face.
    private static let titleFont = Font.system(.title, design: .serif, weight: .semibold).italic()
    /// Lanes above the short inspector are shorter so a third one fits on a phone.
    static let focusedWaveformHeight: CGFloat = 56
    /// The short inspector keeps at least this much height before a third lane is kept above it.
    private static let thirdLaneInspectorHeight: CGFloat = 200

    /// Up to three lanes stay visible above the short inspector, but never fewer than the two the layout
    /// always kept; a third is shown only while the inspector keeps `thirdLaneInspectorHeight`.
    static func focusedLaneCount(tracks: Int, height: CGFloat) -> Int {
        var lanes = min(3, tracks)
        while lanes > 2, height - focusedTimelineHeight(lanes: lanes) < thirdLaneInspectorHeight { lanes -= 1 }
        return lanes
    }

    static func focusedTimelineHeight(lanes: Int) -> CGFloat {
        MobileMixTimeline.compactHeight(lanes: lanes, waveformHeight: focusedWaveformHeight)
            + compactTransportHeight + compactTimelineSpacing + 2 * compactTimelineInset
    }

    @Bindable var mix: MobileMixStudio
    /// True while this page shows a sheet, alert or file picker, so the workspace's shortcuts stand aside.
    @Binding var presenting: Bool
    let onReimagine: @MainActor (URL) async throws -> Void
    @Environment(\.horizontalSizeClass) private var widthClass
    @Environment(\.mobileFoldLine) private var foldLine
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var pickerPurpose = PickerPurpose.audio
    @State private var pickingFiles = false
    @State private var showingMixes = false
    @State private var pendingRemoval: MixSession?
    @State private var checkRequest: MobileMixCheckRequest?
    @State private var editingTiming: MixTrack?
    @State private var showingTitle = false
    @State private var creatingMix = false
    @State private var draftTitle = ""
    @State private var scrubPosition: Double?
    @State private var resumeAfterScrub = false
    @State private var inspectorRequested = false
    @State private var inspectorExpanded = false
    /// Where the empty mix's page starts, in global coordinates, so an unfolded hinge can split it.
    @State private var emptyMinX: CGFloat = 0
    @State private var showingMixer = false
    @State private var dropTargeted = false
    @State private var drops = 0
    @Environment(\.isEnabled) private var isEnabled

    private var playhead: Double { scrubPosition ?? mix.playback.position }
    private var isPresenting: Bool {
        showingTitle || showingMixes || pickingFiles || editingTiming != nil || checkRequest != nil
            || pendingRemoval != nil || mix.errorMessage != nil
    }
    private var inspectorMotion: Animation { MobileMixMotion.panel(reduceMotion) }
    /// A finger dragging the inspector's grabber; the panel follows it and springs on from wherever it is let go.
    @State private var panelDrag: CGFloat = 0
    /// Where the hidden inspector waits: a short way below its place, or further if it was dragged away.
    @State private var panelExit = MobileMixMotion.panelTravel

    // Each arrangement below is type-erased: their combined view type is deep enough that the runtime's
    // demangler overflows the iPhone's 1 MB main-thread stack while instantiating it (see MobileComposeView).
    var body: some View {
        GeometryReader { bounds in
            let inline = widthClass == .regular && bounds.size.width >= 590 && !typeSize.isAccessibilitySize
            let gutter: CGFloat = inline ? 28 : 20
            let hasTracks = !mix.session.tracks.isEmpty
            let selected = mix.selectedTrack
            let panelVisible = !inline && inspectorRequested && selected != nil
            let laneCount = Self.focusedLaneCount(tracks: mix.session.tracks.count, height: bounds.size.height)
            let timelineHeight = Self.focusedTimelineHeight(lanes: laneCount)
            let availablePanelHeight = max(0, bounds.size.height - timelineHeight)
            let canUseShortPanel = !typeSize.isAccessibilitySize && availablePanelHeight >= 124
            let panelFull = inspectorExpanded || !canUseShortPanel
            let headerRoom = Self.focusedHeaderHeight + Self.compactTimelineSpacing
            let showFocusedHeader = bounds.size.width >= 320 && availablePanelHeight >= 280 + headerRoom
            let shortPanelHeight = min(332, availablePanelHeight - (showFocusedHeader ? headerRoom : 0))

            VStack(spacing: 0) {
                if !inline && hasTracks {
                    // The desk and the inspector are one arrangement whose geometry is driven by state, so a
                    // tap on Done halfway through the panel's rise turns it around from where it is.
                    ZStack(alignment: .bottom) {
                        AnyView(compactDesk(focused: panelVisible, showHeader: !panelVisible || showFocusedHeader, gutter: gutter))
                            .padding(.bottom, panelVisible && canUseShortPanel ? max(0, shortPanelHeight) : 0)
                            .opacity(panelVisible && panelFull ? 0 : 1)
                            .accessibilityHidden(panelVisible && panelFull)
                        if let selected {
                            AnyView(compactInspector(selected, full: panelFull, canExpand: canUseShortPanel))
                                .frame(height: panelFull ? bounds.size.height : max(0, shortPanelHeight))
                                .offset(y: panelVisible ? panelDrag : (reduceMotion ? 0 : panelExit))
                                .opacity(panelVisible ? 1 : 0)
                                .environment(\.mobileMixRevealed, panelVisible)
                                .allowsHitTesting(panelVisible)
                                .accessibilityHidden(!panelVisible)
                        }
                    }
                    .transition(.opacity)
                } else if inline && hasTracks {
                    AnyView(regularDesk(width: max(0, bounds.size.width - 2 * gutter), minX: bounds.frame(in: .global).minX + gutter))
                        .padding(.horizontal, gutter)
                        .padding(.top, 8)
                        .frame(maxHeight: .infinity, alignment: .top)
                        .transition(.opacity)
                } else {
                    ScrollView {
                        AnyView(emptyWorkspace(inline: inline))
                            .padding(.horizontal, gutter)
                            .padding(.top, 8)
                            .padding(.bottom, 28)
                    }
                    .transition(.opacity)
                }
            }
            // The first lane replaces the empty shelf (and the last one brings it back) as a cross-fade.
            .animation(MobileMixMotion.layout(reduceMotion), value: hasTracks)
            .clipped()
            .onChange(of: inline) { wasInline, isInline in
                if wasInline, !isInline {
                    mix.adjusting(false)
                    if !showingMixer, mix.selectedID != nil { showInspector() }
                }
            }
        }
        .background(StudioPalette.backdrop.ignoresSafeArea())
        // Delete is a menu command; the workspace offers it only while Mix is the current destination.
        .focusedSceneValue(\.mobileMix, mixActions)
        .overlay {
            // The drop outline answers a drag at hover speed, in and out.
            ZStack {
                if dropTargeted {
                    RoundedRectangle(cornerRadius: 18)
                        .strokeBorder(StudioPalette.ink, lineWidth: 2)
                        .padding(6)
                        .transition(.opacity)
                }
            }
            .animation(MobileStudioMotion.press, value: dropTargeted)
            .allowsHitTesting(false)
            .accessibilityHidden(true)
        }
        // Lanes and the slot below them take drops of their own; anywhere else adds the audio at the end.
        .dropDestination(for: URL.self) { urls, _ in
            dropAudio(urls, after: nil)
        } isTargeted: { dropTargeted = $0 }
        .sensoryFeedback(.impact(weight: .medium), trigger: drops)
        .toolbarVisibility(.hidden, for: .navigationBar)
        .fileImporter(isPresented: $pickingFiles,
                      allowedContentTypes: pickerPurpose == .audio ? [.audio] : [.folder],
                      allowsMultipleSelection: pickerPurpose == .audio) { result in
            switch result {
            case .success(let urls):
                if pickerPurpose == .audio { mix.importFiles(urls) }
                else if let folder = urls.first { mix.exportTracks(into: folder) }
            case .failure(let error) where (error as NSError).code != NSUserCancelledError:
                mix.errorMessage = error.localizedDescription
            case .failure:
                break
            }
        }
        .sheet(item: $editingTiming) { track in
            MobileMixTimingView(track: track, mix: mix)
        }
        .sheet(isPresented: $showingMixes) { savedMixes }
        .sheet(item: $checkRequest) { request in
            MobileMixCheckView(mix: mix, request: request) { setMixer(false) }
        }
        .alert(creatingMix ? "New mix" : "Rename mix", isPresented: $showingTitle) {
            TextField("Mix name", text: $draftTitle)
            Button("Cancel", role: .cancel) { }
            Button(creatingMix ? "Create" : "Rename") {
                if creatingMix { mix.createMix(title: draftTitle) }
                else { mix.renameMix(draftTitle) }
            }
            .disabled(draftTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        .alert("Mix", isPresented: Binding(get: { mix.errorMessage != nil }, set: { if !$0 { mix.errorMessage = nil } })) {
            Button("OK", role: .cancel) { mix.errorMessage = nil }
        } message: {
            Text(mix.errorMessage ?? "")
        }
        .onChange(of: isPresenting, initial: true) { _, presenting in self.presenting = presenting }
        .onDisappear {
            scrubPosition = nil
            resumeAfterScrub = false
            mix.adjusting(false)
        }
        .onChange(of: mix.session.id) { _, _ in
            inspectorRequested = false
            inspectorExpanded = false
            scrubPosition = nil
            resumeAfterScrub = false
        }
    }

    // MARK: Layouts

    /// Phone and narrow windows: the header line and transport stay in place while the ruler and lanes scroll.
    /// While the short inspector is up (`focused`), the lanes shorten so up to three stay in view above it;
    /// the same views reshape rather than being swapped, so the change reads as one movement.
    private func compactDesk(focused: Bool, showHeader: Bool, gutter: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: Self.compactTimelineSpacing) {
            if showHeader {
                compactHeader
                    .frame(minHeight: Self.focusedHeaderHeight)
                    .padding(.horizontal, gutter)
                    .disabled(mix.busy)
            }
            if !focused {
                // While the inspector is up it shows the operation itself.
                if let operation = mix.operation {
                    operationStatus(operation).padding(.horizontal, gutter)
                }
                exportNotes.padding(.horizontal, gutter)
            }
            transportBar
                .padding(.horizontal, gutter)
                .disabled(mix.busy)
            ScrollViewReader { scroll in
                ScrollView {
                    timeline(rail: 0, showsLaneButtons: false, offersNewLane: !focused,
                             waveformHeight: focused ? Self.focusedWaveformHeight : MobileMixTimeline.standardWaveformHeight)
                        .padding(.horizontal, gutter)
                        .padding(.bottom, focused ? Self.compactTimelineInset : 28)
                }
                .disabled(mix.busy)
                .onChange(of: focused) { _, focused in
                    // Keep the selected lane in view above the inspector.
                    let tracks = mix.session.tracks
                    guard focused, let index = tracks.firstIndex(where: { $0.id == mix.selectedID }), index > 2 else { return }
                    withAnimation(inspectorMotion) { scroll.scrollTo(tracks[index - 1].id, anchor: .top) }
                }
            }
        }
        .padding(.top, 8)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    /// Wide windows: the toolbar (one row when it fits, otherwise two), then lanes and the selected track's controls, each scrolling in place.
    /// `minX` is where the desk starts in global coordinates. A half-open hinge puts the inspector beside the
    /// lanes even below 830 pt, with the divider on the crease: lanes on one half, the track's controls on the other.
    private func regularDesk(width: CGFloat, minX: CGFloat) -> some View {
        let gutter: CGFloat = 41
        let hinge = MobileFold.leadingWidth(foldLine: foldLine, rowMinX: minX, rowWidth: width, gutter: gutter,
                                            minimumLeading: 330, minimumTrailing: 300)
        let foldedLanes = showingMixer ? nil : hinge
        let sideInspector = (width >= 830 || foldedLanes != nil) && !showingMixer
        let hasLaneButtons = !sideInspector && width >= 740
        let rail: CGFloat = hasLaneButtons ? 230 : 118
        return VStack(alignment: .leading, spacing: 14) {
            // The toolbar keeps its arrangement in both views, so switching to Mixer moves only the thumb;
            // the Mixer's position scrubber joins the row where it fits and otherwise takes a line below it.
            if let hinge {
                foldedToolbar(leading: hinge, gutter: gutter)
                if showingMixer {
                    // The scrubber stays under the transport, in the leading half, rather than running over the crease.
                    positionSlider.disabled(mix.busy)
                        .frame(width: hinge)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                regularToolbar
            }
            if let operation = mix.operation { operationStatus(operation) }
            exportNotes
            Divider().overlay(StudioPalette.rule)
            // A ZStack, so the outgoing view fades where it was instead of holding the incoming one down.
            ZStack(alignment: .top) {
                if showingMixer {
                    ScrollView {
                        MobileMixMixer(mix: mix, select: selectMixerTrack,
                                       hingeSplit: hinge.map { (leading: $0, gutter: gutter) })
                            .padding(.bottom, 28)
                    }
                    .transition(MobileMixMotion.swap(reduceMotion))
                } else if sideInspector, let track = mix.selectedTrack {
                    HStack(alignment: .top, spacing: 20) {
                        ScrollView {
                            timeline(rail: rail, showsLaneButtons: false, offersNewLane: true)
                                .padding(.bottom, 28)
                        }
                        Divider().overlay(StudioPalette.rule)
                        // The column scrolls on its own so its last control is never cut off by the window edge.
                        ScrollView {
                            channelDesk(track, side: true)
                                .padding(.bottom, 28)
                        }
                        .scrollBounceBehavior(.basedOnSize)
                        .frame(width: foldedLanes.map { width - gutter - $0 } ?? min(300, width * 0.29))
                    }
                    .transition(MobileMixMotion.swap(reduceMotion))
                } else {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 12) {
                            timeline(rail: rail, showsLaneButtons: hasLaneButtons, offersNewLane: true)
                            if let track = mix.selectedTrack {
                                Divider().overlay(StudioPalette.rule)
                                channelDesk(track, side: false)
                            }
                        }
                        .padding(.bottom, 28)
                    }
                    .transition(MobileMixMotion.swap(reduceMotion))
                }
            }
            .disabled(mix.busy)
            .frame(maxHeight: .infinity, alignment: .top)
        }
    }

    /// An empty mix keeps the studio masthead and offers the two ways to make a first lane.
    private func emptyWorkspace(inline: Bool) -> some View {
        VStack(alignment: .leading, spacing: inline ? 24 : 16) {
            VStack(alignment: .leading, spacing: 10) {
                MobileStudioHeader(lead: "Mix", accent: "editor.") {
                    mixTitle(font: .system(.title2, design: .serif, weight: .medium).italic(), muted: true)
                } artwork: {
                    StudioInstrument(page: .editor)
                }
                .environment(\.horizontalSizeClass, inline ? .regular : .compact)
                // Like the Mac masthead: the saved mixes sit under the title, the rest in the options menu.
                HStack(alignment: .center, spacing: 8) {
                    yourMixes
                    Spacer(minLength: 0)
                    mixOptions(showsMixCheck: false)
                }
            }
            .disabled(mix.busy)
            if let operation = mix.operation { operationStatus(operation) }
            MobileMixEmptyLanes(wide: inline,
                                demo: Bundle.main.url(forResource: "PianoSonata", withExtension: "m4a"),
                                addDemo: { mix.add($0) }) {
                importAudio
            }
            .disabled(mix.busy)
            // Across an unfolded hinge the invitation and its lanes keep to the leading half, so no sentence or
            // lane runs over the crease; the masthead still spans the page above them.
            .frame(maxWidth: foldLine.map { $0 - emptyMinX - 20 }.flatMap { $0 >= 300 ? $0 : nil }, alignment: .leading)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .onGeometryChange(for: CGFloat.self) { $0.frame(in: .global).minX } action: { emptyMinX = $0 }
    }

    /// A new selection cross-fades the track's controls in place: the column itself does not move.
    private func channelDesk(_ track: MixTrack, side: Bool) -> some View {
        ZStack(alignment: .topLeading) {
            VStack(alignment: .leading, spacing: 12) {
                inspectorTitle(track)
                inspector(track, inline: !side)
            }
            .id(track.id)
            .transition(.opacity)
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: track.id)
    }

    private func timeline(rail: CGFloat, showsLaneButtons: Bool, offersNewLane: Bool,
                          waveformHeight: CGFloat = MobileMixTimeline.standardWaveformHeight) -> some View {
        MobileMixTimeline(mix: mix, position: playhead, labelWidth: rail, showsLaneButtons: showsLaneButtons,
                          select: select, beginScrub: beginScrub, setPosition: setPlayhead, finishScrub: finishScrub,
                          addTrack: offersNewLane ? { pick(.audio) } : nil,
                          editTiming: { editingTiming = $0 },
                          reimagine: { track in
                              mix.adjusting(false)
                              mix.selectedID = track.id
                              mix.reimagineSelected(using: onReimagine)
                          },
                          dropAudio: { dropAudio($0, after: $1) },
                          waveformHeight: waveformHeight)
    }

    // MARK: Header and toolbar

    /// The mix name is the page title; renaming stays one tap away.
    private func mixTitle(font: Font, muted: Bool = false) -> some View {
        Button { titleAlert(new: false) } label: {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(mix.session.title)
                    .font(font)
                    .foregroundStyle(muted ? Color.secondary : Color.primary)
                    .lineLimit(typeSize.isAccessibilitySize ? 3 : 1)
                    // A longer name gives up a few points before it truncates.
                    .minimumScaleFactor(typeSize.isAccessibilitySize ? 1 : 0.78)
                Image(systemName: "pencil")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            .frame(minHeight: 44, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Rename mix")
        .accessibilityValue(mix.session.title)
        .accessibilityIdentifier("mix-title")
    }

    private var compactHeader: some View {
        HStack(spacing: 6) {
            mixTitle(font: Self.titleFont)
                .frame(maxWidth: .infinity, alignment: .leading)
            addAudioIcon
            exportMenu(compact: true)
            mixOptions(showsMixCheck: true)
        }
        .frame(minHeight: Self.focusedHeaderHeight)
    }

    /// The title, transport, editor modes, history and actions share one row when the window is wide enough,
    /// first with labelled actions and then with icons. Narrower windows split them into two rows.
    private var regularToolbar: some View {
        ViewThatFits(in: .horizontal) {
            regularRow(labelled: true, inlineScrubber: true)
            regularRow(labelled: true, inlineScrubber: false)
            regularRow(labelled: false, inlineScrubber: true)
            regularRow(labelled: false, inlineScrubber: false)
            VStack(alignment: .leading, spacing: 10) {
                ViewThatFits(in: .horizontal) {
                    regularActions(labelled: true)
                    regularActions(labelled: false)
                }
                ViewThatFits(in: .horizontal) {
                    regularTransport(includesScrubber: showingMixer)
                    VStack(alignment: .leading, spacing: 8) {
                        regularTransport(includesScrubber: false)
                        if showingMixer { positionSlider }
                    }
                }
            }
        }
        .disabled(mix.busy)
    }

    /// The toolbar of a desk split by a half-open hinge: the title and transport on the lanes' half, the
    /// actions, view switch and history on the inspector's, so no control is bent across the crease.
    private func foldedToolbar(leading: CGFloat, gutter: CGFloat) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: gutter) {
                mixTitle(font: Self.titleFont)
                    .frame(width: leading, alignment: .leading)
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) {
                        Spacer(minLength: 0)
                        actionButtons(labelled: true)
                        mixOptions(showsMixCheck: false)
                    }
                    HStack(spacing: 8) {
                        Spacer(minLength: 0)
                        actionButtons(labelled: false)
                        mixOptions(showsMixCheck: false)
                    }
                }
            }
            HStack(spacing: gutter) {
                HStack(spacing: 12) {
                    transportButtons
                    timeReadout
                    Spacer(minLength: 0)
                }
                .frame(width: leading)
                HStack(spacing: 12) {
                    editorModes
                    Spacer(minLength: 12)
                    historyButtons
                }
            }
        }
        .disabled(mix.busy)
    }

    /// One toolbar row. In Mixer view the position scrubber sits in the row (`inlineScrubber`) or on a
    /// line of its own below it, so the row's own arrangement is the same as in Timeline view.
    private func regularRow(labelled: Bool, inlineScrubber: Bool) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                mixTitle(font: Self.titleFont)
                    .layoutPriority(1)
                Spacer(minLength: 12)
                transportButtons
                timeReadout
                if showingMixer && inlineScrubber {
                    positionSlider
                        .frame(minWidth: 160, maxWidth: 320)
                }
                Spacer(minLength: 12)
                editorModes
                historyButtons
                HStack(spacing: 8) { actionButtons(labelled: labelled) }
                mixOptions(showsMixCheck: false)
            }
            if showingMixer && !inlineScrubber {
                positionSlider
            }
        }
    }

    private func regularActions(labelled: Bool) -> some View {
        HStack(spacing: 8) {
            mixTitle(font: Self.titleFont)
                .layoutPriority(1)
            Spacer(minLength: 12)
            actionButtons(labelled: labelled)
            mixOptions(showsMixCheck: false)
        }
    }

    @ViewBuilder private func actionButtons(labelled: Bool) -> some View {
        if labelled {
            importAudio
            mixCheck
            exportMenu(compact: false)
        } else {
            addAudioIcon
            Button(action: startMixCheck) { iconButton("Mix check", symbol: "waveform.path") }
                .buttonStyle(.plain)
            exportMenu(compact: true)
        }
    }

    /// Transport and time at the left, the Timeline/Mixer switch in the middle and history at the right.
    private func regularTransport(includesScrubber: Bool) -> some View {
        HStack(spacing: 12) {
            transportButtons
            timeReadout
            if includesScrubber {
                positionSlider
                    .frame(minWidth: 160, maxWidth: 420)
            }
            Spacer(minLength: 12)
            editorModes
            Spacer(minLength: 12)
            historyButtons
        }
    }

    private var editorModes: some View {
        // Switching a view: the paper thumb, like the Mac's Easy | Advanced.
        MobileStudioSegments(.view) {
            editorMode("Timeline", isMixer: false, id: "mix-timeline-mode")
            editorMode("Mixer", isMixer: true, id: "mix-mixer-mode")
        }
        .accessibilityLabel("Editor view")
    }

    private func editorMode(_ title: String, isMixer: Bool, id: String) -> some View {
        let selected = showingMixer == isMixer
        return Button { setMixer(isMixer) } label: {
            Text(title).padding(.horizontal, 15)
        }
        .buttonStyle(MobileStudioSegmentStyle(selected: selected))
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityIdentifier(id)
    }

    private func setMixer(_ visible: Bool) {
        guard showingMixer != visible else { return }
        mix.adjusting(false)
        withAnimation(MobileMixMotion.layout(reduceMotion)) {
            inspectorRequested = false
            showingMixer = visible
        }
    }

    private func selectMixerTrack(_ track: MixTrack) {
        mix.adjusting(false)
        mix.selectedID = track.id
    }

    private var importAudio: some View {
        Button { pick(.audio) } label: {
            MobileMixActionLabel("Add audio", symbol: "plus")
        }
        .buttonStyle(MobileStudioButtonStyle(.primary))
        .mobileMixHover()
        .accessibilityIdentifier("mix-import-audio")
    }

    private var addAudioIcon: some View {
        Button { pick(.audio) } label: {
            Image(systemName: "plus")
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(.white)
                .frame(width: 44, height: 44)
                .background(StudioPalette.cobalt, in: Circle())
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .mobileMixHover()
        .accessibilityLabel("Add audio")
        .accessibilityIdentifier("mix-import-audio")
    }

    private var yourMixes: some View {
        Menu {
            sessionActions
        } label: { MobileMixActionLabel("Your mixes", symbol: "folder", showsMenuMark: true) }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .mobileMixHover()
    }

    private var mixCheck: some View {
        Button(action: startMixCheck) {
            MobileMixActionLabel("Mix check", symbol: "waveform.path")
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .mobileMixHover()
    }

    @ViewBuilder private func exportMenu(compact: Bool) -> some View {
        if !mix.session.tracks.isEmpty {
            if compact {
                Menu { exportActions } label: { iconButton("Export", symbol: "square.and.arrow.up") }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Export")
            } else {
                Menu { exportActions } label: {
                    MobileMixActionLabel("Export", symbol: "square.and.arrow.up", showsMenuMark: true)
                }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .mobileMixHover()
            }
        }
    }

    @ViewBuilder private var exportActions: some View {
        if let wav = mix.exportedMix {
            ShareLink(item: wav) { Label("Share stereo WAV", systemImage: "square.and.arrow.up") }
        } else {
            Button { mix.exportMix() } label: { Label("Export stereo WAV", systemImage: "waveform") }
        }
        Button { pick(.exportFolder) } label: { Label("Export track WAVs to Files", systemImage: "folder.badge.plus") }
    }

    @ViewBuilder private var exportNotes: some View {
        if let folder = mix.exportedTracks {
            Label("Saved to \(folder.lastPathComponent)", systemImage: "checkmark.circle")
                .font(.subheadline)
                .foregroundStyle(.secondary)
        }
        if let wav = mix.exportedMix {
            ShareLink(item: wav) { MobileMixActionLabel("Share stereo WAV", symbol: "square.and.arrow.up") }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .mobileMixHover()
        }
    }

    private var historyButtons: some View {
        HStack(spacing: 4) {
            Button { mix.undo() } label: {
                iconButton("Undo", symbol: "arrow.uturn.backward")
            }
            .disabled(!mix.canUndo)
            Button { mix.redo() } label: {
                iconButton("Redo", symbol: "arrow.uturn.forward")
            }
            .disabled(!mix.canRedo)
        }
        .buttonStyle(.plain)
    }

    private func operationStatus(_ operation: String) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack {
                ProgressView(operation)
                Spacer(minLength: 8)
                Button("Cancel", role: .cancel) { mix.cancelOperation() }
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
            }
            VStack(alignment: .leading, spacing: 8) {
                ProgressView(operation)
                Button("Cancel", role: .cancel) { mix.cancelOperation() }
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
            }
        }
    }

    // MARK: Transport

    /// Rewind, play and the time. The ruler above the lanes is the position control.
    private var transportBar: some View {
        HStack(spacing: 12) {
            transportButtons
            timeReadout
            Spacer(minLength: 0)
        }
        .frame(minHeight: Self.compactTransportHeight)
    }

    private var transportButtons: some View {
        HStack(spacing: 2) {
            Button {
                resumeAfterScrub = false
                scrubPosition = nil
                mix.seek(to: 0)
            } label: { iconButton("Return to start", symbol: "backward.end.fill") }
            Button { mix.togglePlayback() } label: {
                Image(systemName: mix.isPlaying ? "pause.fill" : "play.fill")
                    .font(.system(size: 17, weight: .semibold))
                    .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                    .foregroundStyle(.white)
                    .frame(width: 44, height: 44)
                    .background(StudioPalette.cobalt, in: Circle())
                    .contentShape(Circle())
            }
            .mobileMixHover()
            .accessibilityLabel(mix.isPlaying ? "Pause mix" : "Play mix")
        }
        .buttonStyle(.plain)
    }

    private var timeReadout: some View {
        HStack(alignment: .firstTextBaseline, spacing: 5) {
            Text(MobileMixTimeline.time(playhead))
                .font(.title3.weight(.bold).monospacedDigit())
                .foregroundStyle(StudioPalette.pink)
            Text("/ \(MobileMixTimeline.time(mix.session.duration))")
                .font(.subheadline.monospacedDigit())
                .foregroundStyle(.secondary)
        }
        .lineLimit(1)
        .fixedSize()
        // The ruler (or the Mixer's position slider) speaks the same time and can be adjusted.
        .accessibilityHidden(true)
    }

    /// Mixer view has no ruler, so position is scrubbed here instead.
    private var positionSlider: some View {
        let duration = mix.session.duration
        return StudioSlider("Playhead", value: Binding(get: { playhead }, set: { setPlayhead($0) }), in: 0...max(0.001, duration),
                            style: .time,
                            valueText: "\(MobileMixTimeline.time(playhead, precise: true)) of \(MobileMixTimeline.time(duration, precise: true))",
                            identifier: "mix-playhead") { editing in
            if editing { beginScrub() } else { finishScrub() }
        }
    }

    private func beginScrub() {
        guard scrubPosition == nil else { return }
        resumeAfterScrub = mix.isPlaying
        if resumeAfterScrub { mix.playback.pause() }
        scrubPosition = mix.playback.position
    }

    private func setPlayhead(_ position: Double) {
        if scrubPosition != nil { scrubPosition = position }
        else { mix.seek(to: position) }
    }

    private func finishScrub() {
        guard let destination = scrubPosition else { return }
        let resume = resumeAfterScrub
        scrubPosition = nil
        resumeAfterScrub = false
        mix.seek(to: destination)
        if resume, destination < mix.session.duration { mix.togglePlayback() }
    }

    // MARK: Keyboard and drops

    /// Delete, ⌘Z and ⇧⌘Z for the menu commands; unavailable while the page is disabled, as during a render,
    /// or while one of its sheets or alerts is up.
    private var mixActions: MobileMixActions {
        let ready = isEnabled && !isPresenting && !mix.busy
        let remove: @MainActor () -> Void = { removeSelectedTrack() }
        let undo: @MainActor () -> Void = { mix.undo() }
        let redo: @MainActor () -> Void = { mix.redo() }
        return MobileMixActions(removeTrack: ready && mix.selectedTrack != nil ? remove : nil,
                                undo: ready && mix.canUndo ? undo : nil,
                                redo: ready && mix.canRedo ? redo : nil)
    }

    private func removeSelectedTrack() {
        guard let track = mix.selectedTrack else { return }
        mix.adjusting(false)
        mix.remove(track)
    }

    /// Takes only audio files. Anything else is declined, so it neither stops playback nor gives the drop haptic.
    private func dropAudio(_ urls: [URL], after lane: UUID?) -> Bool {
        let files = urls.filter { url in
            guard url.isFileURL else { return false }
            let type = (try? url.resourceValues(forKeys: [.contentTypeKey]).contentType)
                ?? UTType(filenameExtension: url.pathExtension)
            return type?.conforms(to: .audio) == true
        }
        guard isEnabled, !files.isEmpty else { return false }
        mix.importFiles(files, after: lane)
        drops += 1
        return true
    }

    // MARK: Inspector

    private func select(_ track: MixTrack) {
        mix.adjusting(false)
        mix.selectedID = track.id
        showInspector()
    }

    private func showInspector() {
        guard !inspectorRequested else { return }
        withAnimation(inspectorMotion) {
            inspectorExpanded = false
            inspectorRequested = true
            panelDrag = 0
        }
    }

    private func hideInspector() {
        mix.adjusting(false)
        // A panel already dragged down keeps going from where the finger left it.
        if panelDrag > MobileMixMotion.panelTravel { panelExit = panelDrag + 24 }
        withAnimation(inspectorMotion) {
            inspectorRequested = false
            panelDrag = 0
        } completion: {
            if !inspectorRequested { panelExit = MobileMixMotion.panelTravel }
        }
    }

    /// The grabber follows the finger: down one to one, up with resistance (or not at all once expanded).
    private func dragPanel(_ translation: CGFloat, canExpand: Bool) {
        guard !reduceMotion else { return }
        if translation >= 0 {
            panelDrag = translation
        } else {
            let give: CGFloat = canExpand && !inspectorExpanded ? 3 : 1.5
            panelDrag = -give * (-translation).squareRoot()
        }
    }

    private func releasePanel(_ value: DragGesture.Value, canExpand: Bool) {
        let travel = value.translation.height
        let predicted = value.predictedEndTranslation.height
        if travel > 60 || predicted > 140 {
            if inspectorExpanded && canExpand {
                withAnimation(inspectorMotion) {
                    inspectorExpanded = false
                    panelDrag = 0
                }
            } else {
                hideInspector()
            }
        } else if canExpand, travel < -32 || predicted < -100 {
            withAnimation(inspectorMotion) {
                inspectorExpanded = true
                panelDrag = 0
            }
        } else {
            withAnimation(inspectorMotion) { panelDrag = 0 }
        }
    }

    private func compactInspector(_ track: MixTrack, full: Bool, canExpand: Bool) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            if typeSize.isAccessibilitySize {
                inspectorDone
                    .padding(.top, 9)
            } else {
                VStack(spacing: 4) {
                    if canExpand {
                        Capsule()
                            .fill(.white.opacity(0.45))
                            .frame(width: 36, height: 4)
                            .accessibilityHidden(true)
                    }
                    HStack(spacing: 4) {
                        inspectorTitle(track)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .mobileMixReveal(order: 0)
                        if canExpand {
                            Button {
                                withAnimation(inspectorMotion) { inspectorExpanded.toggle() }
                            } label: {
                                iconButton(full ? "Collapse track controls" : "Expand track controls",
                                           symbol: full ? "chevron.down" : "chevron.up")
                            }
                        }
                        inspectorDone
                    }
                    .buttonStyle(.plain)
                }
                .padding(.top, 9)
                .contentShape(Rectangle())
                .simultaneousGesture(DragGesture(minimumDistance: 8)
                    .onChanged { dragPanel($0.translation.height, canExpand: canExpand) }
                    .onEnded { releasePanel($0, canExpand: canExpand) })
            }
            // Every detent scrolls inside the sheet's own height, so no row ends up under the tab bar.
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    if typeSize.isAccessibilitySize { inspectorTitle(track) }
                    if let operation = mix.operation { operationStatus(operation) }
                    inspector(track, inline: false, paired: !typeSize.isAccessibilitySize)
                        .disabled(mix.busy)
                }
                .padding(.top, 4)
                .padding(.bottom, 16)
            }
            .scrollBounceBehavior(.basedOnSize)
            .scrollIndicatorsFlash(trigger: inspectorRequested)
            .clipped()
        }
        .padding(.horizontal, 20)
        // The sheet runs on below its frame, so lifting it against the grabber's resistance shows no gap.
        .background {
            UnevenRoundedRectangle(topLeadingRadius: 24, topTrailingRadius: 24)
                .fill(StudioPalette.panel)
                .overlay {
                    UnevenRoundedRectangle(topLeadingRadius: 24, topTrailingRadius: 24)
                        .strokeBorder(StudioPalette.rule)
                }
                .padding(.bottom, -64)
                .allowsHitTesting(false)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("mix-track-inspector")
    }

    private func inspectorTitle(_ track: MixTrack) -> some View {
        Text(track.name)
            .font(.title2.weight(.semibold))
            .contentTransition(.opacity)
            .animation(MobileStudioMotion.quick, value: track.name)
            .accessibilityAddTraits(.isHeader)
    }

    private var inspectorDone: some View {
        Button("Done", action: hideInspector)
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .mobileMixHover()
            .accessibilityIdentifier("mix-inspector-done")
            .accessibilitySortPriority(2)
    }

    private func inspector(_ track: MixTrack, inline: Bool, paired: Bool = false) -> some View {
        MobileMixInspector(mix: mix, track: track, inline: inline,
                           editTiming: { editingTiming = track },
                           reimagine: { mix.reimagineSelected(using: onReimagine) },
                           paired: paired)
            .id(track.id)
    }

    private func iconButton(_ label: String, symbol: String) -> some View {
        Image(systemName: symbol)
            .frame(width: 44, height: 44)
            .background(.white.opacity(0.10), in: Circle())
            .contentShape(Circle())
            .contentShape(.hoverEffect, Circle())
            .hoverEffect(.highlight)
            .accessibilityLabel(label)
    }

    private func mixOptions(showsMixCheck: Bool) -> some View {
        Menu {
            sessionActions
            if showsMixCheck {
                Button("Mix check", systemImage: "waveform.path", action: startMixCheck)
            }
            Section {
                Button { mix.undo() } label: { Label("Undo", systemImage: "arrow.uturn.backward") }
                    .disabled(!mix.canUndo)
                Button { mix.redo() } label: { Label("Redo", systemImage: "arrow.uturn.forward") }
                    .disabled(!mix.canRedo)
            }
        } label: {
            iconButton("Mix options", symbol: "ellipsis")
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Mix options")
    }

    @ViewBuilder private var sessionActions: some View {
        Button { titleAlert(new: true) } label: { Label("New mix", systemImage: "plus") }
        Button { showingMixes = true } label: { Label("Open saved mix", systemImage: "folder") }
            .disabled(mix.savedMixes.isEmpty)
        Button { titleAlert(new: false) } label: { Label("Rename mix", systemImage: "pencil") }
    }

    private var savedMixes: some View {
        NavigationStack {
            List {
                ForEach(mix.savedMixes) { session in
                    Button {
                        mix.open(session.id)
                        showingMixes = false
                    } label: {
                        VStack(alignment: .leading) {
                            Text(session.title)
                            Text("\(session.tracks.count) tracks · \(seconds(session.duration))")
                                .font(.subheadline)
                                .foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(session.id == mix.session.id ? .isSelected : [])
                }
                .onDelete { offsets in
                    if let index = offsets.first { pendingRemoval = mix.savedMixes[index] }
                }
            }
            .disabled(mix.busy)
            .navigationTitle("Saved mixes")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Done") { showingMixes = false }
                }
                ToolbarItem(placement: .primaryAction) { EditButton().disabled(mix.busy || mix.savedMixes.isEmpty) }
            }
            .confirmationDialog("Remove \(pendingRemoval?.title ?? "mix")?",
                                isPresented: Binding(get: { pendingRemoval != nil }, set: { if !$0 { pendingRemoval = nil } }),
                                titleVisibility: .visible, presenting: pendingRemoval) { session in
                Button("Remove mix", role: .destructive) { mix.removeSavedMix(session.id) }
                Button("Cancel", role: .cancel) { }
            } message: { _ in
                Text("The mix and its local audio copies will be removed from this device.")
            }
        }
    }

    private func startMixCheck() {
        mix.adjusting(false)
        checkRequest = MobileMixCheckRequest(selectedID: mix.selectedID, position: mix.playback.position)
    }

    private func pick(_ purpose: PickerPurpose) {
        pickerPurpose = purpose
        pickingFiles = true
    }

    private func titleAlert(new: Bool) {
        creatingMix = new
        draftTitle = new ? "" : mix.session.title
        showingTitle = true
    }

    private func seconds(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(0...2))) + " s"
    }
}

struct MobileMixActionLabel: View {
    let title: String
    let symbol: String
    let stretches: Bool
    let showsMenuMark: Bool
    let singleLine: Bool

    init(_ title: String, symbol: String, stretches: Bool = false, showsMenuMark: Bool = false, singleLine: Bool = false) {
        self.title = title
        self.symbol = symbol
        self.stretches = stretches
        self.showsMenuMark = showsMenuMark
        self.singleLine = singleLine
    }

    var body: some View {
        HStack(spacing: 7) {
            Label(title, systemImage: symbol)
                .font(.subheadline.weight(.medium))
                .lineLimit(singleLine ? 1 : nil)
                .minimumScaleFactor(singleLine ? 0.8 : 1)
            if showsMenuMark {
                Image(systemName: "chevron.down")
                    .font(.caption2.weight(.semibold))
                    .accessibilityHidden(true)
            }
        }
        .frame(maxWidth: stretches ? .infinity : nil, alignment: .center)
    }
}
