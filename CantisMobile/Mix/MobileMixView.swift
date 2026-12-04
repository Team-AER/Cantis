import SwiftUI
import UniformTypeIdentifiers

struct MobileMixView: View {
    enum PickerPurpose { case audio, exportFolder }

    private static let compactTransportHeight: CGFloat = 44
    private static let compactTimelineSpacing: CGFloat = 12
    private static let compactTimelineInset: CGFloat = 8
    private static let focusedHeaderHeight: CGFloat = 44

    @Bindable var mix: MobileMixStudio
    let onReimagine: @MainActor (URL) async throws -> Void
    @Environment(\.horizontalSizeClass) private var widthClass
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
    @State private var showingMixer = false

    private var playhead: Double { scrubPosition ?? mix.playback.position }
    private var inspectorMotion: Animation? { reduceMotion ? nil : .easeInOut(duration: 0.16) }

    var body: some View {
        GeometryReader { bounds in
            let inline = widthClass == .regular && bounds.size.width >= 590 && !typeSize.isAccessibilitySize
            let gutter: CGFloat = inline ? 28 : 20
            let selected = mix.selectedTrack
            let panelVisible = !inline && inspectorRequested && selected != nil
            let laneCount = min(2, mix.session.tracks.count)
            let timelineHeight = MobileMixTimeline.compactHeight(lanes: laneCount)
                + Self.compactTransportHeight + Self.compactTimelineSpacing + 2 * Self.compactTimelineInset
            let availablePanelHeight = max(0, bounds.size.height - timelineHeight)
            let canUseShortPanel = !typeSize.isAccessibilitySize && availablePanelHeight >= 124
            let panelFull = inspectorExpanded || !canUseShortPanel
            let headerRoom = Self.focusedHeaderHeight + Self.compactTimelineSpacing
            let showFocusedHeader = bounds.size.width >= 320 && availablePanelHeight >= 280 + headerRoom
            let shortPanelHeight = min(332, availablePanelHeight - (showFocusedHeader ? headerRoom : 0))

            VStack(spacing: 0) {
                if panelVisible, let selected {
                    if !panelFull {
                        focusedTimeline(selected: selected, gutter: gutter, showHeader: showFocusedHeader)
                            .frame(maxHeight: .infinity)
                    }
                    compactInspector(selected, full: panelFull, canExpand: canUseShortPanel)
                        .frame(height: panelFull ? bounds.size.height : shortPanelHeight)
                        .transition(.move(edge: .bottom))
                } else {
                    ScrollView {
                        workspace(inline: inline, width: max(0, bounds.size.width - 2 * gutter))
                            .padding(.horizontal, gutter)
                            .padding(.top, 8)
                            .padding(.bottom, 28)
                    }
                }
            }
            .clipped()
            .onChange(of: inline) { wasInline, isInline in
                if wasInline, !isInline {
                    mix.adjusting(false)
                    if !showingMixer, mix.selectedID != nil { showInspector() }
                }
            }
        }
        .background(StudioPalette.backdrop.ignoresSafeArea())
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

    /// In the short inspector, the timeline and inspector occupy separate regions of the safe area.
    private func focusedTimeline(selected: MixTrack, gutter: CGFloat, showHeader: Bool) -> some View {
        VStack(alignment: .leading, spacing: Self.compactTimelineSpacing) {
            if showHeader {
                HStack(spacing: 8) {
                    StudioTitle(lead: "Music", accent: "editor.", size: 34)
                    Spacer(minLength: 0)
                    mixOptions(showsMixCheck: true)
                }
                .frame(height: Self.focusedHeaderHeight)
                .padding(.horizontal, gutter)
            }
            transportControls
                .padding(.horizontal, gutter)
            ScrollViewReader { scroll in
                ScrollView {
                    timeline(rail: 0, showsLaneButtons: false)
                        .padding(.horizontal, gutter)
                        .padding(.bottom, Self.compactTimelineInset)
                }
                .task {
                    let tracks = mix.session.tracks
                    if let index = tracks.firstIndex(where: { $0.id == selected.id }), index > 1 {
                        scroll.scrollTo(tracks[index - 1].id, anchor: .top)
                    }
                }
            }
        }
        .padding(.top, Self.compactTimelineInset)
        .disabled(mix.busy)
    }

    private func workspace(inline: Bool, width: CGFloat) -> some View {
        let hasTracks = !mix.session.tracks.isEmpty
        let mixerVisible = inline && showingMixer
        let sideInspector = inline && width >= 830 && !mixerVisible
        let hasLaneButtons = inline && !sideInspector && width >= 740
        let rail: CGFloat = inline ? (hasLaneButtons ? 230 : 118) : 0
        return VStack(alignment: .leading, spacing: inline ? 24 : 16) {
            VStack(alignment: .leading, spacing: 10) {
                MobileStudioHeader(lead: "Music", accent: "editor.") {
                    Button { titleAlert(new: false) } label: {
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Text(mix.session.title)
                                .font(.title3.weight(.semibold))
                                .foregroundStyle(.secondary)
                            Image(systemName: "pencil").font(.subheadline)
                        }
                        .frame(minHeight: 44, alignment: .leading)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Rename mix")
                    .accessibilityValue(mix.session.title)
                } artwork: {
                    StudioInstrument(page: .editor)
                }
                .environment(\.horizontalSizeClass, inline ? .regular : .compact)
                workspaceActions(inline: inline, hasTracks: hasTracks)
            }
            .disabled(mix.busy)

            if let operation = mix.operation { operationStatus(operation) }

            if hasTracks {
                Divider().overlay(StudioPalette.rule)
                VStack(alignment: .leading, spacing: 12) {
                    transport
                    if inline { editorControls }
                    if mixerVisible {
                        MobileMixMixer(mix: mix, select: selectMixerTrack)
                    } else if sideInspector, let track = mix.selectedTrack {
                        HStack(alignment: .top, spacing: 20) {
                            timeline(rail: rail, showsLaneButtons: false)
                            Divider().overlay(StudioPalette.rule)
                            channelDesk(track, side: true)
                                .frame(width: min(300, width * 0.29))
                        }
                    } else {
                        timeline(rail: rail, showsLaneButtons: hasLaneButtons)
                        if inline, let track = mix.selectedTrack {
                            Divider().overlay(StudioPalette.rule)
                            channelDesk(track, side: false)
                        }
                    }
                }
                .disabled(mix.busy)
            } else {
                emptyMix(wide: inline)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func channelDesk(_ track: MixTrack, side: Bool) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            inspectorTitle(track)
            inspector(track, inline: !side)
        }
        .id(track.id)
        .animation(inspectorMotion, value: mix.selectedID)
    }

    private func timeline(rail: CGFloat, showsLaneButtons: Bool) -> some View {
        MobileMixTimeline(mix: mix, position: playhead, labelWidth: rail, showsLaneButtons: showsLaneButtons,
                          select: select, scrub: scrub, finishScrub: finishScrub)
    }

    private func workspaceActions(inline: Bool, hasTracks: Bool) -> some View {
        HStack(alignment: .top, spacing: 8) {
            MobileMixActionRows {
                if inline { yourMixes }
                if hasTracks { importAudio }
                if inline && hasTracks { mixCheck }
                exportMenu
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            mixOptions(showsMixCheck: !inline && hasTracks)
        }
    }

    private var editorControls: some View {
        HStack(spacing: 8) {
            MobileStudioSegments {
                editorMode("Timeline", isMixer: false, id: "mix-timeline-mode")
                editorMode("Mixer", isMixer: true, id: "mix-mixer-mode")
            }
            .accessibilityLabel("Editor view")
            Spacer(minLength: 8)
            historyButtons
        }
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
        inspectorRequested = false
        showingMixer = visible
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
        .accessibilityIdentifier("mix-import-audio")
    }

    private var yourMixes: some View {
        Menu {
            sessionActions
        } label: { MobileMixActionLabel("Your mixes", symbol: "folder", showsMenuMark: true) }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
    }

    private var mixCheck: some View {
        Button(action: startMixCheck) {
            MobileMixActionLabel("Mix Check", symbol: "waveform.path")
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
    }

    @ViewBuilder private var exportMenu: some View {
        if !mix.session.tracks.isEmpty {
            Menu {
                if let wav = mix.exportedMix {
                    ShareLink(item: wav) { Label("Share stereo WAV", systemImage: "square.and.arrow.up") }
                } else {
                    Button { mix.exportMix() } label: { Label("Export stereo WAV", systemImage: "waveform") }
                }
                Button { pick(.exportFolder) } label: { Label("Export track WAVs to Files", systemImage: "folder.badge.plus") }
            } label: {
                MobileMixActionLabel("Export", symbol: "square.and.arrow.up", showsMenuMark: true)
            }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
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

    private func emptyMix(wide: Bool) -> some View {
        let layout = wide
            ? AnyLayout(HStackLayout(alignment: .center, spacing: 28))
            : AnyLayout(VStackLayout(alignment: .leading, spacing: 22))
        return layout {
            VStack(alignment: .leading, spacing: 12) {
                Text("Add your first track")
                    .font(.title2.weight(.semibold))
                Text("Import a recording from Files or add a take from Library.")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                importAudio
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            if let piano = Bundle.main.url(forResource: "PianoSonata", withExtension: "m4a") {
                Divider()
                Button { mix.add(piano) } label: {
                    HStack(spacing: 14) {
                        RecordSleeve(print: .grooves)
                            .frame(width: wide ? 92 : 66, height: wide ? 92 : 66)
                            .accessibilityHidden(true)
                        VStack(alignment: .leading, spacing: 5) {
                            Text("Piano recording")
                                .font(.system(.title3, design: .serif).italic())
                            Label("Add to mix", systemImage: "plus")
                                .font(.subheadline.weight(.medium))
                                .foregroundStyle(StudioPalette.ink)
                        }
                        .fixedSize(horizontal: false, vertical: true)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Try the piano recording")
            }
        }
        .padding(.vertical, 22)
        .overlay(alignment: .top) { Divider() }
        .overlay(alignment: .bottom) { Divider() }
        .disabled(mix.busy)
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

    private var transport: some View {
        VStack(alignment: .leading, spacing: 4) {
            transportControls
            if let folder = mix.exportedTracks {
                Label("Saved to \(folder.lastPathComponent)", systemImage: "checkmark.circle")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            if let wav = mix.exportedMix {
                ShareLink(item: wav) { MobileMixActionLabel("Share stereo WAV", symbol: "square.and.arrow.up") }
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
            }
        }
    }

    private var transportControls: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                transportButtons
                transportScrubber
            }
            VStack(alignment: .leading, spacing: 8) {
                transportButtons
                transportScrubber
            }
        }
    }

    private var transportButtons: some View {
        HStack(spacing: 2) {
            Button {
                resumeAfterScrub = false
                scrubPosition = nil
                mix.playback.seek(to: 0)
            } label: { iconButton("Return to start", symbol: "backward.end.fill") }
            Button { mix.togglePlayback() } label: {
                Image(systemName: mix.isPlaying ? "pause.fill" : "play.fill")
                    .font(.system(size: 17, weight: .semibold))
                    .foregroundStyle(.white)
                    .frame(width: 44, height: 44)
                    .background(StudioPalette.cobalt, in: Circle())
            }
            .accessibilityLabel(mix.isPlaying ? "Pause mix" : "Play mix")
        }
        .buttonStyle(.plain)
    }

    private var transportScrubber: some View {
        let duration = mix.session.duration
        return HStack(spacing: 8) {
            Text(MobileMixTimeline.time(playhead))
                .font(.title3.weight(.bold).monospacedDigit())
                .foregroundStyle(StudioPalette.pink)
            Slider(value: Binding(get: { playhead }, set: setPlayhead), in: 0...duration) {
                Text("Playhead")
            } onEditingChanged: { dragging in
                if dragging { beginScrub() }
                else { finishScrub() }
            }
            .tint(StudioPalette.cobalt)
            .frame(minWidth: 78, minHeight: 44)
            .accessibilityValue(MobileMixTimeline.time(playhead, precise: true))
            .accessibilityIdentifier("mix-playhead")
            Text(MobileMixTimeline.time(duration))
                .foregroundStyle(.secondary)
        }
        .font(.subheadline.monospacedDigit())
    }

    private func beginScrub() {
        guard scrubPosition == nil else { return }
        resumeAfterScrub = mix.isPlaying
        if resumeAfterScrub { mix.playback.pause() }
        scrubPosition = mix.playback.position
    }

    private func scrub(_ position: Double) {
        beginScrub()
        scrubPosition = position
    }

    private func setPlayhead(_ position: Double) {
        if scrubPosition != nil { scrubPosition = position }
        else { mix.playback.seek(to: position) }
    }

    private func finishScrub() {
        guard let destination = scrubPosition else { return }
        let resume = resumeAfterScrub
        scrubPosition = nil
        resumeAfterScrub = false
        mix.playback.seek(to: destination)
        if resume, destination < mix.session.duration { mix.togglePlayback() }
    }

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
        }
    }

    private func hideInspector() {
        mix.adjusting(false)
        withAnimation(inspectorMotion) { inspectorRequested = false }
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
                .simultaneousGesture(DragGesture(minimumDistance: 32).onEnded { value in
                    guard canExpand else { return }
                    if value.translation.height < -32 {
                        withAnimation(inspectorMotion) { inspectorExpanded = true }
                    } else if value.translation.height > 32 {
                        if inspectorExpanded {
                            withAnimation(inspectorMotion) { inspectorExpanded = false }
                        } else {
                            hideInspector()
                        }
                    }
                })
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    if typeSize.isAccessibilitySize { inspectorTitle(track) }
                    if let operation = mix.operation { operationStatus(operation) }
                    inspector(track, inline: false)
                        .disabled(mix.busy)
                }
                .padding(.bottom, 16)
            }
            .scrollIndicators(.hidden)
        }
        .padding(.horizontal, 20)
        .background(StudioPalette.panel,
                    in: UnevenRoundedRectangle(topLeadingRadius: 24, topTrailingRadius: 24))
        .overlay {
            UnevenRoundedRectangle(topLeadingRadius: 24, topTrailingRadius: 24)
                .strokeBorder(StudioPalette.rule)
                .allowsHitTesting(false)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("mix-track-inspector")
    }

    private func inspectorTitle(_ track: MixTrack) -> some View {
        Text(track.name)
            .font(.title2.weight(.semibold))
            .accessibilityAddTraits(.isHeader)
    }

    private var inspectorDone: some View {
        Button("Done", action: hideInspector)
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .accessibilityIdentifier("mix-inspector-done")
            .accessibilitySortPriority(2)
    }

    private func inspector(_ track: MixTrack, inline: Bool) -> some View {
        MobileMixInspector(mix: mix, track: track, inline: inline,
                           editTiming: { editingTiming = track },
                           reimagine: { mix.reimagineSelected(using: onReimagine) })
            .id(track.id)
    }

    private func iconButton(_ label: String, symbol: String) -> some View {
        Image(systemName: symbol)
            .frame(width: 44, height: 44)
            .background(.white.opacity(0.10), in: Circle())
            .contentShape(Circle())
            .accessibilityLabel(label)
    }

    private func mixOptions(showsMixCheck: Bool) -> some View {
        Menu {
            sessionActions
            if showsMixCheck {
                Button("Mix Check", systemImage: "waveform.path", action: startMixCheck)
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

    init(_ title: String, symbol: String, stretches: Bool = false, showsMenuMark: Bool = false) {
        self.title = title
        self.symbol = symbol
        self.stretches = stretches
        self.showsMenuMark = showsMenuMark
    }

    var body: some View {
        HStack(spacing: 7) {
            Label(title, systemImage: symbol)
                .font(.subheadline.weight(.medium))
            if showsMenuMark {
                Image(systemName: "chevron.down")
                    .font(.caption2.weight(.semibold))
                    .accessibilityHidden(true)
            }
        }
        .frame(maxWidth: stretches ? .infinity : nil, alignment: .center)
    }
}
