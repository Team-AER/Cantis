import AppKit
import SwiftData
import SwiftUI
import UniformTypeIdentifiers

struct HistoryBrowserView: View {
    let addToMix: (GeneratedTrack) -> Void
    let addRecordingToMix: (URL, String) -> Void
    @Environment(HistoryViewModel.self) private var viewModel
    @Environment(RecordingLibraryViewModel.self) private var recordings
    @Environment(PlayerViewModel.self) private var player
    @Environment(\.modelContext) private var modelContext
    @Environment(SidebarViewModel.self) private var sidebar
    @Environment(GenerationViewModel.self) private var draft
    @Environment(MusicEditorViewModel.self) private var editor
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var pendingDelete: GeneratedTrack?
    @State private var pendingRecordingDelete: LibraryRecording?
    /// A recording folder whose record can't be read, offered for deletion from its issue line.
    @State private var pendingUnreadableDelete: UUID?
    @State private var showDeleteAllConfirm = false
    @State private var choosingRecordings = false
    @State private var dropTargeted = false
    @FocusState private var searchFocused: Bool

    /// One list shows either collection, so the masthead and segmented control keep their place and focus.
    private enum Row: Hashable {
        case take(GeneratedTrack)
        case recording(UUID)
    }

    private var collection: LibraryCollection { viewModel.collection }

    var body: some View {
        List(selection: selection) {
            VStack(alignment: .leading, spacing: 24) {
                introduction
                Divider()
            }
            .padding(.top, 24)
            .padding(.bottom, 16)
            .selectionDisabled()
            .listRowInsets(EdgeInsets())
            .listRowSeparator(.hidden)
            .listRowBackground(Color.clear)

            switch collection {
            case .takes: takeRows
            case .recordings: recordingRows
            }
        }
        .listStyle(.plain)
        .scrollContentBackground(.hidden)
        .contentMargins(.horizontal, 0, for: .scrollContent)
        .contentMargins(.bottom, 24, for: .scrollContent)
        .accessibilityLabel("Track library")
        .onDeleteCommand {
            guard !searchFocused else { return }
            switch collection {
            case .takes: pendingDelete = visibleTrack
            case .recordings: if let selectedRecording { requestDelete(selectedRecording) }
            }
        }
        .onKeyPress(.return) {
            guard collection == .recordings, !searchFocused, let recording = selectedRecording,
                  !recordings.missingAudio.contains(recording.id) else { return .ignored }
            togglePlayback(recording)
            return .handled
        }
        .onDrop(of: [.url], delegate: AudioDropDelegate(enabled: collection == .recordings && !recordings.importing,
                                                        targeted: { dropTargeted = $0 }) { audio, _ in
            // A row dragged back onto its own list is already here.
            let incoming = audio.filter { !recordings.store.holds($0) }
            if !incoming.isEmpty { importRecordings(incoming) }
        })
        .overlay {
            if dropTargeted && collection == .recordings {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(StudioPalette.ink, style: .init(lineWidth: 2, dash: [6, 4]))
                    .padding(.horizontal, 8).padding(.vertical, 6)
                    .allowsHitTesting(false)
                    .accessibilityHidden(true)
            }
        }
        // A plain macOS List adds 8 points around its rows even with zero row insets.
        .padding(.horizontal, -8)
        .studioPageWidth()
        .background(StudioPalette.backdrop)
        .onAppear {
            viewModel.refresh(context: modelContext)
        }
        .task { await recordings.reload() }
        .onChange(of: viewModel.query) { _, _ in
            viewModel.refresh(context: modelContext)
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
                viewModel.delete(track, context: modelContext)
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
            Button("Delete", role: .destructive) { delete(recording) }
            Button("Cancel", role: .cancel) { }
        } message: { recording in
            let url = recordings.url(for: recording)
            if draft.sourceAudioURL == url || draft.referAudioURL == url {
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
            Button("Delete", role: .destructive) { Task { await recordings.delete(id) } }
            Button("Cancel", role: .cancel) { }
        } message: { _ in
            Text("Cantis can’t read this recording’s details. Deleting removes its folder and any audio in it. This cannot be undone.")
        }
        .confirmationDialog(
            "Delete all history?",
            isPresented: $showDeleteAllConfirm
        ) {
            Button("Delete All", role: .destructive) {
                viewModel.deleteAll(context: modelContext)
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

    // MARK: - Header

    private var introduction: some View {
        StudioMasthead(lead: "Track", accent: "library.") {
            Text(collection == .takes
                 ? "Listen to your generated tracks, export them, or add them to a mix."
                 : "Audio you bring in. Play it, use it as a source in Compose, or add it to a mix.")
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) {
                    collectionPicker
                    tools
                }
                VStack(alignment: .leading, spacing: 8) {
                    collectionPicker
                    HStack(spacing: 8) { tools }
                }
            }
            if collection == .recordings, let notice = recordings.notice {
                Label(notice, systemImage: "checkmark.circle")
                    .font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        } artwork: {
            StudioInstrument(page: .history)
        }
    }

    private var collectionPicker: some View {
        Picker("Library collection", selection: Bindable(viewModel).collection) {
            ForEach(LibraryCollection.allCases) { Text($0.rawValue).tag($0) }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .fixedSize()
        .help("Show generated takes or the recordings you brought in")
    }

    @ViewBuilder private var tools: some View {
        switch collection {
        case .takes:
            if !viewModel.tracks.isEmpty || !viewModel.query.isEmpty {
                searchField
                Menu("Library actions", systemImage: "ellipsis.circle") {
                    Button("Refresh") { viewModel.refresh(context: modelContext) }
                    Button("Delete all tracks…", role: .destructive) { showDeleteAllConfirm = true }
                        .disabled(viewModel.tracks.isEmpty)
                }
                .fixedSize()
                .help("Library actions")
            }
        case .recordings:
            if !recordings.recordings.isEmpty || !viewModel.query.isEmpty {
                searchField
                Button("Import recording…", systemImage: "plus") { choosingRecordings = true }
                    .buttonStyle(.studioSecondary)
                    .fixedSize()
                    .disabled(recordings.importing)
                    .help("Copy audio files into your recordings")
            }
        }
    }

    private var searchField: some View {
        let prompt = collection == .takes ? "Search takes" : "Search recordings"
        return HStack(spacing: 8) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary).accessibilityHidden(true)
            TextField(prompt, text: Bindable(viewModel).query)
                .textFieldStyle(.plain)
                .accessibilityLabel(prompt)
                .focused($searchFocused)
            if !viewModel.query.isEmpty {
                Button("Clear search", systemImage: "xmark.circle.fill") { viewModel.query = "" }
                    .labelStyle(.iconOnly).buttonStyle(.plain)
            }
        }
        .padding(.horizontal, 9)
        .frame(minHeight: 28)
        .frame(minWidth: 150, idealWidth: 220, maxWidth: 275)
        .background(.white.opacity(0.055), in: .rect(cornerRadius: 6))
    }

    // MARK: - Takes

    @ViewBuilder private var takeRows: some View {
        if viewModel.tracks.isEmpty {
            Group {
                if viewModel.query.isEmpty {
                    emptyLibrary
                } else {
                    Text("No tracks match “\(viewModel.query)”.")
                        .foregroundStyle(.secondary)
                }
            }
            .padding(.top, 8)
            .selectionDisabled()
            .listRowInsets(EdgeInsets())
            .listRowSeparator(.hidden)
            .listRowBackground(Color.clear)
        } else {
            ForEach(viewModel.tracks) { track in
                HistoryItemView(track: track, selected: viewModel.selectedTrack?.id == track.id && sidebar.showPlayer)
                    .tag(Row.take(track))
                    .onTapGesture { openInPlayer(track) }
                    .accessibilityAction(named: "Open in player") { openInPlayer(track) }
                    .contextMenu {
                        Button("Add to mix", systemImage: "slider.horizontal.3") { addToMix(track) }
                            .disabled(track.audioFilePath == nil)
                        Button(track.isFavorite ? "Remove Favorite" : "Favorite") {
                            viewModel.toggleFavorite(track, context: modelContext)
                        }
                        Divider()
                        Button("Delete", role: .destructive) { pendingDelete = track }
                    }
                    .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                        Button(role: .destructive) { pendingDelete = track } label: {
                            Label("Delete", systemImage: "trash")
                        }
                    }
                    .audioDraggable(viewModel.audioURLs[track.id]) {
                        RecordSleeve(name: track.title, tags: track.tags).frame(width: 64, height: 64)
                    }
                    .listRowInsets(EdgeInsets())
                    .listRowSeparator(.visible, edges: .bottom)
                    .listRowSeparatorTint(StudioPalette.rule)
                    .listRowBackground(Color.clear)
            }
        }
    }

    private var visibleTrack: GeneratedTrack? {
        guard let selected = viewModel.selectedTrack else { return nil }
        return viewModel.tracks.first { $0.id == selected.id }
    }

    private var selection: Binding<Row?> {
        Binding {
            switch collection {
            case .takes: visibleTrack.map(Row.take)
            case .recordings: selectedRecording.map { Row.recording($0.id) }
            }
        } set: { row in
            switch row {
            case .take(let track): viewModel.selectedTrack = track
            case .recording(let id): recordings.selectedID = id
            // An absent take is a valid search result. Keep its player open.
            case nil: if collection == .recordings { recordings.selectedID = nil }
            }
        }
    }

    private func openInPlayer(_ track: GeneratedTrack) {
        viewModel.selectedTrack = track
        withAnimation(reduceMotion ? nil : .smooth(duration: 0.3)) { sidebar.showPlayer = true }
    }

    private var emptyLibrary: some View {
        StudioEmptyShelf(title: "Press your first take",
                         message: "Tracks you generate land here. Start from a jacket, or write your own brief.") {
            Button("Create first track", systemImage: "plus") { sidebar.open(.generate, in: draft) }
                .buttonStyle(.studioPrimary)
                .fixedSize()
        }
    }

    // MARK: - Recordings

    private var matchingRecordings: [LibraryRecording] {
        let text = viewModel.query.trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? recordings.recordings : recordings.recordings.filter { $0.title.localizedStandardContains(text) }
    }

    private var selectedRecording: LibraryRecording? {
        matchingRecordings.first { $0.id == recordings.selectedID }
    }

    @ViewBuilder private var recordingRows: some View {
        let entries = matchingRecordings
        if recordings.importing {
            ProgressView("Importing recordings…")
                .controlSize(.small)
                .padding(.vertical, 8)
                .selectionDisabled()
                .listRowInsets(EdgeInsets())
                .listRowSeparator(.hidden)
                .listRowBackground(Color.clear)
        }
        if entries.isEmpty {
            Group {
                if !viewModel.query.isEmpty {
                    Text("No recordings match “\(viewModel.query)”.")
                        .foregroundStyle(.secondary)
                } else if !recordings.importing {
                    emptyRecordings
                }
            }
            .padding(.top, 8)
            .selectionDisabled()
            .listRowInsets(EdgeInsets())
            .listRowSeparator(.hidden)
            .listRowBackground(Color.clear)
        } else {
            ForEach(entries) { recording in
                let url = recordings.url(for: recording)
                let available = !recordings.missingAudio.contains(recording.id)
                RecordingRowView(recording: recording, audio: url, peaks: recordings.waveforms[recording.id],
                                 showsTime: recordings.showsTime.contains(recording.id), available: available) {
                    togglePlayback(recording)
                }
                .tag(Row.recording(recording.id))
                // Draggable rows can swallow the List's own selecting click. Double-click plays.
                .onTapGesture(count: 2) { if available { togglePlayback(recording) } }
                .onTapGesture { recordings.selectedID = recording.id }
                .task(id: recording.id) { await recordings.loadWaveform(for: recording) }
                .accessibilityActions {
                    if available {
                        Button("Play or pause") { togglePlayback(recording) }
                        if !draft.state.isBusy {
                            Button("Use as source in Compose") { useAsSource(url) }
                        }
                        Button("Add to Mix") { addRecordingToMix(url, recording.title) }
                    }
                    Button("Delete") { requestDelete(recording) }
                }
                .contextMenu { recordingMenu(recording, url: url, available: available) }
                .audioDraggable(available ? url : nil) {
                    RecordingSleeve(title: recording.title, peaks: recordings.waveforms[recording.id])
                        .frame(width: 64, height: 64)
                }
                .listRowInsets(EdgeInsets())
                .listRowSeparator(.visible, edges: .bottom)
                .listRowSeparatorTint(StudioPalette.rule)
                .listRowBackground(Color.clear)
            }
        }
        ForEach(recordings.issues) { issue in
            HStack(spacing: 10) {
                Text(issue.message).font(.caption).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if let id = issue.recordingID {
                    Spacer(minLength: 0)
                    Button("Delete…") { pendingUnreadableDelete = id }
                        .buttonStyle(.link).font(.caption)
                        .accessibilityLabel("Delete unreadable recording")
                }
            }
                .selectionDisabled()
                .listRowInsets(EdgeInsets(top: 6, leading: 0, bottom: 0, trailing: 0))
                .listRowSeparator(.hidden)
                .listRowBackground(Color.clear)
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
        Button("Add to Mix", systemImage: "slider.horizontal.3") { addRecordingToMix(url, recording.title) }
            .disabled(!available)
        Button("Show in Finder", systemImage: "folder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }
            .disabled(!available)
        Divider()
        let blocker = deleteBlocker(url)
        Button("Delete…", systemImage: "trash", role: .destructive) { requestDelete(recording) }
            .disabled(blocker != nil)
        if let blocker { Text(blocker) }
    }

    /// Why a recording can't be deleted yet: a render or a Mix import is still reading it.
    private func deleteBlocker(_ url: URL) -> String? {
        if draft.renderingInputs.contains(url) {
            return "Compose is generating from this recording. Delete it after the track finishes or you cancel."
        }
        if editor.isAdding(url) {
            return "Mix is still adding this recording. Delete it when Mix finishes."
        }
        return nil
    }

    private func requestDelete(_ recording: LibraryRecording) {
        if let blocker = deleteBlocker(recordings.url(for: recording)) {
            recordings.errorMessage = blocker
        } else {
            pendingRecordingDelete = recording
        }
    }

    private var emptyRecordings: some View {
        StudioEmptyShelf(title: "Bring in your first recording",
                         message: "Import audio or drop it here to listen, use as a source in Compose, or add to Mix. Clips you choose in Compose are kept here too.",
                         showsStarters: false) {
            Button("Import recording…", systemImage: "plus") { choosingRecordings = true }
                .buttonStyle(.studioPrimary)
                .fixedSize()
                .disabled(recordings.importing)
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
            withAnimation(reduceMotion ? nil : .smooth(duration: 0.3)) { sidebar.showPlayer = false }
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

    private func delete(_ recording: LibraryRecording) {
        let url = recordings.url(for: recording)
        // A render or import may have started while the dialog was open.
        if let blocker = deleteBlocker(url) {
            recordings.errorMessage = blocker
            return
        }
        if player.loadedPath == url.path { player.load(path: nil) }
        if draft.sourceAudioURL == url { draft.sourceAudioURL = nil }
        if draft.referAudioURL == url { draft.referAudioURL = nil }
        Task { await recordings.delete(recording.id) }
    }
}
