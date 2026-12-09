import AppKit
import SwiftData
import SwiftUI
import UniformTypeIdentifiers

/// Library takes no parameters, so a parent redrawing (as Compose does on every render update)
/// does not redraw the shelf.
///
/// Takes and recordings sit on one sleeve shelf under the pinned masthead, in the rhythm of Compose's presets. An
/// empty library is the same shelf with starter jackets and waiting slots, so the first take lands in the first slot.
struct HistoryBrowserView: View {
    @Environment(HistoryViewModel.self) private var viewModel
    @Environment(RecordingLibraryViewModel.self) private var recordings
    @Environment(PlayerViewModel.self) private var player
    @Environment(\.modelContext) private var modelContext
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(GenerationViewModel.self) private var draft
    @Environment(RecordRoomViewModel.self) private var recordRoom
    @Environment(MusicEditorViewModel.self) private var editor
    @Environment(StudioIntelligence.self) private var intelligence
    @Environment(\.undoManager) private var undoManager
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Query(sort: \Preset.updatedAt, order: .reverse) private var presets: [Preset]
    @State private var pendingDelete: GeneratedTrack?
    @State private var pendingRecordingDelete: LibraryRecording?
    /// A recording folder whose record can't be read, offered for deletion from its issue line.
    @State private var pendingUnreadableDelete: UUID?
    @State private var showDeleteAllConfirm = false
    @State private var choosingRecordings = false
    @State private var dropTargeted = false
    /// Columns on the shelf, for moving up and down with the arrow keys.
    @State private var columnCount = 4
    /// The shelf has scrolled under the masthead.
    @State private var scrolled = false
    @FocusState private var searchFocused: Bool
    @FocusState private var shelfFocused: Bool

    /// The slots a young shelf keeps open, as the empty shelf does.
    private static let slots = 6

    private enum Cell: Identifiable {
        case take(GeneratedTrack)
        case recording(LibraryRecording)
        case starter(StudioStarterPreset)
        case ghost(Int)

        var id: String {
            switch self {
            case .take(let track): "take." + track.id.uuidString
            case .recording(let recording): "recording." + recording.id.uuidString
            case .starter(let preset): "starter." + preset.id
            case .ghost(let slot): "ghost.\(slot)"
            }
        }
    }

    private var collection: LibraryCollection { viewModel.collection }

    private var shelfAnimation: Animation { reduceMotion ? StudioMotion.reduced : StudioMotion.layout }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 24) {
                LibraryMasthead(confirmingDeleteAll: $showDeleteAllConfirm, choosingRecordings: $choosingRecordings,
                                searchFocused: $searchFocused)
                Rectangle().fill(StudioPalette.rule).frame(height: 0.75)
            }
            .padding(.top, 24)
            .studioPageWidth()
            shelf
        }
        .background(StudioPalette.backdrop)
    }

    private var shelf: some View {
        ScrollViewReader { proxy in
            ScrollView {
                Group {
                    switch collection {
                    case .takes: takeShelf
                    case .recordings: recordingShelf
                    }
                }
                .padding(.top, 16)
                .padding(.bottom, 24)
                .studioPageWidth()
            }
            .onScrollGeometryChange(for: Bool.self) { $0.contentOffset.y + $0.contentInsets.top > 1 } action: { _, value in
                scrolled = value
            }
            // The shelf fades as it passes under the masthead's rule.
            .overlay(alignment: .top) {
                LinearGradient(colors: [StudioPalette.backdrop, StudioPalette.backdrop.opacity(0)],
                               startPoint: .top, endPoint: .bottom)
                    .frame(height: 22)
                    .opacity(scrolled ? 1 : 0)
                    .animation(reduceMotion ? nil : StudioMotion.quick, value: scrolled)
                    .allowsHitTesting(false)
                    .accessibilityHidden(true)
            }
            .focusable()
            .focused($shelfFocused)
            .focusEffectDisabled()
            .onKeyPress(keys: [.leftArrow, .rightArrow, .upArrow, .downArrow]) { press in
                guard let id = move(press.key) else { return .ignored }
                withAnimation(reduceMotion ? nil : StudioMotion.quick) { proxy.scrollTo(id) }
                return .handled
            }
            .onKeyPress(.return) {
                guard !searchFocused else { return .ignored }
                switch collection {
                case .takes:
                    guard let track = visibleTrack else { return .ignored }
                    play(track)
                case .recordings:
                    guard let recording = selectedRecording, !recordings.missingAudio.contains(recording.id) else { return .ignored }
                    togglePlayback(recording)
                }
                return .handled
            }
            .accessibilityLabel("Track library")
            .onDeleteCommand {
                guard !searchFocused else { return }
                switch collection {
                case .takes: pendingDelete = visibleTrack
                case .recordings: if let selectedRecording { requestDelete(selectedRecording) }
                }
            }
            // A recording dragged within its own shelf is already here, so it neither lights the outline
            // nor imports again.
            .onDrop(of: AudioDropDelegate.types, delegate: recordingsDrop)
            .studioDemoDropTarget("recordings-list", recordingsDrop)
            .overlay {
                if dropTargeted && collection == .recordings {
                    RoundedRectangle(cornerRadius: 14)
                        .strokeBorder(StudioPalette.ink, style: .init(lineWidth: 2, dash: [6, 4]))
                        .padding(.horizontal, 20).padding(.vertical, 6)
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
            }
        }
        .onAppear {
            viewModel.refresh(context: modelContext)
        }
        #if DEBUG
        .task(id: viewModel.tracks.count) {
            // --ui-demo-activate: the same handler double-click and Return call, muted.
            guard let index = DemoDriver.takeToActivate(among: viewModel.tracks.count) else { return }
            player.volume = 0
            play(viewModel.tracks[index])
        }
        #endif
        .task { await recordings.reload() }
        .onDisappear { recordings.cancelWaveforms() }
        .onChange(of: viewModel.query) { _, _ in
            withAnimation(shelfAnimation) { viewModel.refresh(context: modelContext) }
        }
        .task(id: recordings.notice) {
            guard recordings.notice != nil else { return }
            try? await Task.sleep(for: .seconds(5))
            if !Task.isCancelled { recordings.notice = nil }
        }
        .fileImporter(isPresented: $choosingRecordings, allowedContentTypes: [.audio], allowsMultipleSelection: true) { result in
            switch result {
            case .success(let urls): importRecordings(urls)
            case .failure(let error):
                if (error as NSError).code != NSUserCancelledError {
                    recordings.errorMessage = "Couldn’t import recordings. \(error.localizedDescription)"
                }
            }
        }
        .confirmationDialog(
            pendingDelete.map { "Delete \($0.title)?" } ?? "",
            isPresented: Binding(
                get: { pendingDelete != nil },
                set: { if !$0 { pendingDelete = nil } }
            ),
            presenting: pendingDelete
        ) { track in
            Button("Delete", role: .destructive) {
                withAnimation(shelfAnimation) { viewModel.delete(track, context: modelContext) }
            }
            Button("Cancel", role: .cancel) { }
        } message: { _ in
            Text("This removes the track and its audio file. This cannot be undone.")
        }
        .confirmationDialog(
            pendingRecordingDelete.map { "Delete \($0.title)?" } ?? "",
            isPresented: Binding(
                get: { pendingRecordingDelete != nil },
                set: { if !$0 { pendingRecordingDelete = nil } }
            ),
            presenting: pendingRecordingDelete
        ) { recording in
            Button("Delete", role: .destructive) { delete(recording.id) }
            Button("Cancel", role: .cancel) { }
        } message: { recording in
            let folder = recordings.folder(for: recording.id)
            if [draft.sourceAudioURL, draft.referAudioURL].contains(where: { inside($0, folder) }) {
                Text("This removes the Cantis copy, and your Compose draft will need another clip. Mixes keep their own copy. This cannot be undone.")
            } else {
                Text("This removes the Cantis copy of \(recording.originalName). Mixes keep their own copy. This cannot be undone.")
            }
        }
        .confirmationDialog(
            "Delete this unreadable recording?",
            isPresented: Binding(
                get: { pendingUnreadableDelete != nil },
                set: { if !$0 { pendingUnreadableDelete = nil } }
            ),
            presenting: pendingUnreadableDelete
        ) { id in
            Button("Delete", role: .destructive) { delete(id) }
            Button("Cancel", role: .cancel) { }
        } message: { _ in
            Text("Cantis can’t read this recording’s details. Deleting removes its folder and any audio in it. This cannot be undone.")
        }
        .confirmationDialog(
            "Delete all history?",
            isPresented: $showDeleteAllConfirm
        ) {
            Button("Delete all", role: .destructive) {
                withAnimation(shelfAnimation) { viewModel.deleteAll(context: modelContext) }
            }
            Button("Cancel", role: .cancel) { }
        } message: {
            Text("Removes every generated track and its audio file. This cannot be undone.")
        }
        .alert("Library", isPresented: Binding(
            get: { recordings.errorMessage != nil },
            set: { if !$0 { recordings.errorMessage = nil } }
        )) {
            Button("OK") { recordings.errorMessage = nil }
        } message: { Text(recordings.errorMessage ?? "") }
    }

    /// The Recordings list takes audio from Finder and takes from Library, but not its own recordings back.
    private var recordingsDrop: AudioDropDelegate {
        AudioDropDelegate(enabled: collection == .recordings, refusesLibraryRecordings: true,
                          targeted: { dropTargeted = $0 }) { audio, _ in
            let incoming = audio.filter { !recordings.store.holds($0) }
            if !incoming.isEmpty { importRecordings(incoming) }
        }
    }

    /// A shelf's heading and grid. The cells arrive and leave with the shelf transition and their neighbours
    /// reflow on the layout curve.
    private func shelfGrid<Heading: View>(_ cells: [Cell], @ViewBuilder heading: () -> Heading) -> some View {
        VStack(alignment: .leading, spacing: StudioShelf.rowSpacing) {
            heading()
            LazyVGrid(columns: StudioShelf.columns, alignment: .leading, spacing: StudioShelf.rowSpacing) {
                ForEach(cells) { cell in
                    self.cell(cell)
                        .transition(StudioShelf.transition(reduceMotion: reduceMotion))
                }
            }
            // With Reduce Motion nothing travels: the shelf cross-fades to its new arrangement as a whole, so
            // neighbours never slide into a removed cell's place.
            .id(reduceMotion ? cells.map(\.id).joined(separator: "|") : "")
            .transition(.opacity)
            .onGeometryChange(for: Int.self) { StudioShelf.columnCount(for: $0.size.width) } action: { columnCount = $0 }
        }
        .animation(shelfAnimation, value: cells.map(\.id))
    }

    @ViewBuilder private func cell(_ cell: Cell) -> some View {
        switch cell {
        case .take(let track): takeCell(track)
        case .recording(let recording): recordingCell(recording)
        case .starter(let preset):
            StudioPresetJacket(preset: preset, ghost: true, hint: "Opens Compose with this brief.") { compose(preset) }
        case .ghost: StudioShelfGhost()
        }
    }

    /// Waiting slots after the shelf's own cells, so a young shelf keeps the shape of the empty one: one full row,
    /// of up to six slots.
    private func ghosts(after count: Int) -> [Cell] {
        let row = min(Self.slots, columnCount)
        guard viewModel.query.isEmpty, count < row else { return [] }
        return (count..<row).map(Cell.ghost)
    }

    // MARK: - Takes

    private var takeCells: [Cell] {
        let takes = viewModel.tracks.map(Cell.take)
        guard takes.isEmpty, viewModel.query.isEmpty else { return takes + ghosts(after: takes.count) }
        let starters = StudioStarterPreset.shelf(from: presets, limit: 3).map(Cell.starter)
        return starters + ghosts(after: starters.count)
    }

    private var takeShelf: some View {
        let tracks = viewModel.tracks
        let empty = tracks.isEmpty && viewModel.query.isEmpty
        return shelfGrid(takeCells) {
            StudioShelfHeading(title: takeTitle, message: takeMessage) {
                if empty {
                    Button("Create first track", systemImage: "plus") { sidebar.open(.generate, in: draft) }
                        .buttonStyle(.studioPrimary)
                        .fixedSize()
                        .studioDemoCell("button", name: "create-first-track")
                        .transition(.opacity)
                }
            }
        }
    }

    private var takeTitle: String {
        if !viewModel.tracks.isEmpty { return viewModel.query.isEmpty ? "Your takes" : "Matching takes" }
        return viewModel.query.isEmpty ? "Press your first take" : "No takes match"
    }

    private var takeMessage: String {
        let tracks = viewModel.tracks
        if tracks.isEmpty {
            return viewModel.query.isEmpty
                ? "Tracks you generate appear here. Start from a preset, or write your own brief."
                : "Nothing in your library matches “\(viewModel.query)”."
        }
        let total = Duration.seconds(tracks.reduce(0) { $0 + $1.duration })
            .formatted(.time(pattern: tracks.reduce(0) { $0 + $1.duration } >= 3600 ? .hourMinuteSecond : .minuteSecond))
        let count = tracks.count == 1 ? "1 take" : "\(tracks.count.formatted()) takes"
        return count + " · " + total
    }

    private func takeCell(_ track: GeneratedTrack) -> some View {
        let playing = player.loadedTrack?.id == track.id && player.isPlaying
        return HistoryItemView(track: track, selected: visibleTrack?.id == track.id, playing: playing)
            .studioDemoCell("take", viewModel.tracks.firstIndex { $0.id == track.id })
            .onTapGesture { select(track) }
            // A double-click also plays; the first click has already chosen the take.
            .simultaneousGesture(TapGesture(count: 2).onEnded { play(track) })
            .accessibilityAction { select(track) }
            .accessibilityAction(named: "Open in player") { select(track) }
            .accessibilityAction(named: playing ? "Pause" : "Play") { play(track) }
            .accessibilityAction(named: "Add to Mix") { addTakeToMix(track) }
            .accessibilityAction(named: track.isFavorite ? "Remove favorite" : "Favorite") {
                viewModel.toggleFavorite(track, context: modelContext)
            }
            .accessibilityActions {
                if track.audioFilePath != nil {
                    ForEach(intelligence.coverActions(hasCover: track.coverURL != nil), id: \.self) { action in
                        Button(action.title) { cover(track, action) }
                    }
                }
            }
            .accessibilityAction(named: "Delete") { pendingDelete = track }
            .contextMenu {
                Button(playing ? "Pause" : "Play", systemImage: playing ? "pause.fill" : "play.fill") { play(track) }
                    .disabled(track.audioFilePath == nil)
                Button("Add to Mix", systemImage: "slider.horizontal.3") { addTakeToMix(track) }
                    .disabled(track.audioFilePath == nil)
                Button(track.isFavorite ? "Remove favorite" : "Favorite") {
                    viewModel.toggleFavorite(track, context: modelContext)
                }
                if track.audioFilePath != nil {
                    Divider()
                    TakeCoverMenuItems(track: track, actions: intelligence.coverActions(hasCover: track.coverURL != nil),
                                       capability: intelligence.coverCapability) {
                        cover(track, $0)
                    }
                }
                Divider()
                Button("Delete…", role: .destructive) { pendingDelete = track }
            }
            .libraryDraggable(viewModel.audioURL(stored: track.audioFilePath ?? ""), title: track.title,
                              enabled: track.audioFilePath != nil) {
                RecordSleeve(name: track.title, tags: track.tags, cover: track.coverURL).frame(width: 64, height: 64)
            }
    }

    /// Covers are made on the take's jacket in the player, so making one opens the take there first.
    private func cover(_ track: GeneratedTrack, _ action: TakeCoverAction) {
        switch action {
        case .make, .replace:
            select(track)
            intelligence.makeCover(for: track, in: modelContext, undoManager: undoManager)
        case .chooseImage:
            select(track)
            intelligence.chooseImage(for: track, from: .files)
        case .choosePhoto:
            select(track)
            intelligence.chooseImage(for: track, from: .photos)
        case .remove:
            intelligence.removeCover(from: track, in: modelContext, undoManager: undoManager)
        }
    }

    private func compose(_ preset: StudioStarterPreset) {
        if draft.mode.requiresSourceAudio || draft.mode.requiresReferAudio { draft.mode = .text2music }
        // Lyrics being written for the old brief would land on the new one.
        intelligence.lyricDesk.briefReplaced(in: draft)
        preset.apply(to: draft)
        sidebar.open(.generate, in: draft)
    }

    /// Moves the chosen cell with the arrow keys and returns the cell to scroll to.
    private func move(_ key: KeyEquivalent) -> String? {
        guard !searchFocused else { return nil }
        let step = switch key {
        case .leftArrow: -1
        case .rightArrow: 1
        case .upArrow: -columnCount
        default: columnCount
        }
        switch collection {
        case .takes:
            let tracks = viewModel.tracks
            guard !tracks.isEmpty else { return nil }
            let current = visibleTrack.flatMap { selected in tracks.firstIndex { $0.id == selected.id } }
            let index = current.map { min(max($0 + step, 0), tracks.count - 1) } ?? 0
            guard index != current else { return nil }
            select(tracks[index])
            return Cell.take(tracks[index]).id
        case .recordings:
            let entries = matchingRecordings
            guard !entries.isEmpty else { return nil }
            let current = entries.firstIndex { $0.id == recordings.selectedID }
            let index = current.map { min(max($0 + step, 0), entries.count - 1) } ?? 0
            guard index != current else { return nil }
            recordings.selectedID = entries[index].id
            return Cell.recording(entries[index]).id
        }
    }

    private func select(_ track: GeneratedTrack) {
        shelfFocused = true
        openInPlayer(track)
    }

    /// Opens the take in the player and plays it, or pauses it if it is already playing.
    private func play(_ track: GeneratedTrack) {
        guard track.audioFilePath != nil else { return select(track) }
        select(track)
        player.load(track: track)
        if player.loadedTrack?.id == track.id { player.playPause() }
    }

    private var visibleTrack: GeneratedTrack? {
        guard let selected = viewModel.selectedTrack else { return nil }
        return viewModel.tracks.first { $0.id == selected.id }
    }

    private func addTakeToMix(_ track: GeneratedTrack) {
        guard let path = track.audioFilePath, let url = FileUtilities.resolveAudioPath(path) else {
            recordings.errorMessage = "The audio file for this take is missing."
            return
        }
        addToMix(url, title: track.title)
    }

    private func addToMix(_ url: URL, title: String) {
        sidebar.selectedSection = .musicEditor
        editor.addAudio(url, name: title)
    }

    private func openInPlayer(_ track: GeneratedTrack) {
        viewModel.selectedTrack = track
        withAnimation(reduceMotion ? nil : StudioMotion.layout) { sidebar.showPlayer = true }
    }

    // MARK: - Recordings

    private var matchingRecordings: [LibraryRecording] {
        let text = viewModel.query.trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? recordings.recordings : recordings.recordings.filter { $0.title.localizedStandardContains(text) }
    }

    private var selectedRecording: LibraryRecording? {
        matchingRecordings.first { $0.id == recordings.selectedID }
    }

    private var recordingCells: [Cell] {
        let entries = matchingRecordings.map(Cell.recording)
        return entries + ghosts(after: entries.count)
    }

    @ViewBuilder private var recordingShelf: some View {
        // Until the first listing returns the shelf stays blank rather than claiming to be empty.
        if recordings.loaded {
            let empty = recordings.recordings.isEmpty && viewModel.query.isEmpty
            VStack(alignment: .leading, spacing: StudioShelf.rowSpacing) {
                shelfGrid(recordingCells) {
                    StudioShelfHeading(title: recordingTitle, message: recordingMessage) {
                        if empty && !recordings.importing {
                            Button("Import recording…", systemImage: "plus") { choosingRecordings = true }
                                .buttonStyle(.studioPrimary)
                                .fixedSize()
                                .transition(.opacity)
                        }
                    }
                }
                issueLines
            }
        }
    }

    private var recordingTitle: String {
        if !matchingRecordings.isEmpty { return viewModel.query.isEmpty ? "Your recordings" : "Matching recordings" }
        return viewModel.query.isEmpty ? "Bring in your first recording" : "No recordings match"
    }

    private var recordingMessage: String {
        let entries = matchingRecordings
        if entries.isEmpty {
            return viewModel.query.isEmpty
                ? "Import audio or drop it here to listen, use as a source in Compose, or add to Mix. Clips you choose in Compose are kept here too."
                : "Nothing in your recordings matches “\(viewModel.query)”."
        }
        let count = entries.count == 1 ? "1 recording" : "\(entries.count.formatted()) recordings"
        return count + " · drop audio here to add more"
    }

    private func recordingCell(_ recording: LibraryRecording) -> some View {
        let url = recordings.url(for: recording)
        let available = !recordings.missingAudio.contains(recording.id)
        return RecordingRowView(recording: recording, audio: url, peaks: recordings.waveforms[recording.id],
                                showsTime: recordings.showsTime.contains(recording.id), available: available,
                                selected: recordings.selectedID == recording.id) {
            togglePlayback(recording)
        }
        .studioDemoCell("recording", recordings.recordings.firstIndex { $0.id == recording.id })
        .onTapGesture {
            shelfFocused = true
            recordings.selectedID = recording.id
        }
        .simultaneousGesture(TapGesture(count: 2).onEnded { if available { togglePlayback(recording) } })
        .onAppear { recordings.loadWaveform(for: recording) }
        .accessibilityActions {
            if available {
                Button("Play or pause") { togglePlayback(recording) }
                if !draft.state.isBusy {
                    Button("Use as source in Compose") { useAsSource(url) }
                }
                Button("Add to Mix") { addToMix(url, title: recording.title) }
            }
            Button("Delete") { requestDelete(recording) }
        }
        .contextMenu { recordingMenu(recording, url: url, available: available) }
        .libraryDraggable(url, title: recording.title, isRecording: true, enabled: available) {
            RecordingSleeve(title: recording.title, peaks: recordings.waveforms[recording.id])
                .frame(width: 64, height: 64)
        }
    }

    @ViewBuilder private var issueLines: some View {
        ForEach(recordings.issues) { issue in
            HStack(spacing: 10) {
                Text(issue.message).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if let id = issue.recordingID {
                    Spacer(minLength: 0)
                    Button("Delete…") { requestDelete(id) }
                        .buttonStyle(.plain).font(.caption.weight(.medium)).foregroundStyle(StudioPalette.ink)
                        .accessibilityLabel("Delete unreadable recording")
                }
            }
        }
    }

    @ViewBuilder private func recordingMenu(_ recording: LibraryRecording, url: URL, available: Bool) -> some View {
        let playing = player.loadedPath == url.path && player.isPlaying
        Button(playing ? "Pause" : "Play", systemImage: playing ? "pause.fill" : "play.fill") { togglePlayback(recording) }
            .disabled(!available)
        Button("Use as source in Compose", systemImage: "waveform") { useAsSource(url) }
            .disabled(!available || draft.state.isBusy)
        if available && draft.state.isBusy {
            Text("Compose can take a new source when the current track finishes.")
        }
        Button("Add to Mix", systemImage: "slider.horizontal.3") { addToMix(url, title: recording.title) }
            .disabled(!available)
        Button("Show in Finder", systemImage: "folder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
            .disabled(!available)
        Divider()
        let blocker = deleteBlocker(recording.id)
        Button("Delete…", systemImage: "trash", role: .destructive) { requestDelete(recording) }
            .disabled(blocker != nil)
        if let blocker { Text(blocker) }
    }

    private func inside(_ url: URL?, _ folder: URL) -> Bool {
        url.map { RecordingLibraryStore.file($0, isInside: folder) } ?? false
    }

    /// Why a recording can't be deleted yet: a render or a Mix import is still reading a file in its
    /// folder. Matching by folder also covers recordings whose details can't be read.
    private func deleteBlocker(_ id: UUID) -> String? {
        let folder = recordings.folder(for: id)
        if draft.renderingInputs.contains(where: { inside($0, folder) }) {
            return "Compose is generating from this recording. Delete it after the track finishes or you cancel."
        }
        if recordRoom.isRendering, recordRoom.recording?.id == id {
            return "Record is reimagining this recording. Delete it after the take finishes or you stop it."
        }
        if editor.filesBeingAdded.contains(where: { inside($0, folder) }) {
            return "Mix is still adding this recording. Delete it when Mix finishes."
        }
        return nil
    }

    private func requestDelete(_ recording: LibraryRecording) {
        if let blocker = deleteBlocker(recording.id) {
            recordings.errorMessage = blocker
        } else {
            pendingRecordingDelete = recording
        }
    }

    private func requestDelete(_ unreadable: UUID) {
        if let blocker = deleteBlocker(unreadable) {
            recordings.errorMessage = blocker
        } else {
            pendingUnreadableDelete = unreadable
        }
    }

    private func importRecordings(_ urls: [URL]) {
        viewModel.query = ""
        Task { await recordings.importFiles(urls) }
    }

    /// Recordings play in the shared player. Its take panel closes, and the toolbar keeps the transport.
    private func togglePlayback(_ recording: LibraryRecording) {
        let path = recordings.url(for: recording).path
        recordings.selectedID = recording.id
        if player.loadedPath != path {
            viewModel.selectedTrack = nil
            withAnimation(reduceMotion ? nil : StudioMotion.layout) { sidebar.showPlayer = false }
            player.load(path: path)
        }
        if player.loadedPath == path {
            player.playPause()
        } else if let error = player.errorMessage {
            recordings.errorMessage = error
        }
    }

    /// Changing the draft mid-render would not change what renders, so this waits for the render.
    private func useAsSource(_ url: URL) {
        guard !draft.state.isBusy else { return }
        if draft.mode.requiresReferAudio {
            draft.referAudioURL = url
        } else {
            if !draft.mode.requiresSourceAudio { draft.mode = .cover }
            draft.sourceAudioURL = url
        }
        sidebar.open(.audioToAudio, in: draft)
    }

    /// Readable or not, a recording goes the same way: checked again (a render or import may have
    /// started while the dialog was open), let go by the player and the draft, then removed.
    private func delete(_ id: UUID) {
        if let blocker = deleteBlocker(id) {
            recordings.errorMessage = blocker
            return
        }
        let folder = recordings.folder(for: id)
        if let path = player.loadedPath, inside(URL(fileURLWithPath: path), folder) { player.load(path: nil) }
        if inside(draft.sourceAudioURL, folder) { draft.sourceAudioURL = nil }
        if inside(draft.referAudioURL, folder) { draft.referAudioURL = nil }
        Task { await recordings.delete(id) }
    }
}
