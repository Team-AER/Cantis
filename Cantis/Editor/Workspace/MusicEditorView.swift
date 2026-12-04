import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct MusicEditorView: View {
    @Bindable var model: MusicEditorViewModel
    let generate: (MixTrack?, Bool) -> Void
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var importing = false
    @State private var isTargeted = false
    @SceneStorage("studio.editorShowsMixer") private var showingMixer = false
    @State private var sheet: EditorSheet?
    @State private var mixCheck: MixCheckRequest?
    @State private var seekDraft: Double?
    @State private var isSeeking = false
    @State private var mixToTrash: MixSession?
    @State private var additionalSelection: Set<UUID> = []
    @State private var selectionAnchor: UUID?
    @State private var trackInsertion: TrackInsertion?
    @State private var timelineWidth: CGFloat = 0
    @Namespace private var trackReorderSpace
    @FocusState private var focusedTrack: UUID?
    @FocusState private var emptyUndoFocused: Bool

    private struct TrackInsertion: Equatable {
        let trackID: UUID
        let edge: VerticalEdge
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                header
                Divider()
                if let label = model.operation {
                    HStack(spacing: 12) {
                        if let progress = model.progress {
                            ProgressView(value: progress).frame(width: 90).accessibilityLabel(label)
                        } else { ProgressView().controlSize(.small).accessibilityLabel(label) }
                        Text(label).font(.callout).lineLimit(1)
                        Spacer()
                        Button("Cancel") { model.cancel() }
                    }
                    .accessibilityElement(children: .contain)
                }
                if model.session.tracks.isEmpty { empty }
                else {
                    transport
                    if let mixCheck {
                        EditorMixCheckPanel(model: model, selectedID: mixCheck.trackID, position: mixCheck.position,
                                            showTimeline: { showingMixer = false }, close: {
                                                model.endMixAudition()
                                                self.mixCheck = nil
                                            })
                            .id(mixCheck.id)
                    }
                    if showingMixer { mixer } else { timeline }
                    if selectedTrackIDs.count == 1, let track = model.selectedTrack { inspector(track) }
                }
                if let url = model.lastExport {
                    HStack {
                        Label("Exported \(url.lastPathComponent)", systemImage: "checkmark.circle")
                            .lineLimit(1)
                        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([url]) }.buttonStyle(.link)
                    }.font(.callout).foregroundStyle(.secondary)
                }
            }
            .padding(.vertical, 24)
            .studioPageWidth()
        }
        .background(StudioPalette.backdrop)
        .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: showingMixer)
        .overlay {
            if isTargeted {
                RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.ink, style: .init(lineWidth: 2, dash: [6, 4]))
                    .padding(8).allowsHitTesting(false)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            let audio = AudioDrop.audioFiles(urls)
            guard !model.busy, !audio.isEmpty else { return false }
            model.importFiles(audio)
            return true
        } isTargeted: { isTargeted = $0 }
        .fileImporter(isPresented: $importing, allowedContentTypes: [.audio], allowsMultipleSelection: true) { result in
            switch result {
            case .success(let urls): model.importFiles(urls)
            case .failure(let error):
                if (error as NSError).code != NSUserCancelledError { model.errorMessage = error.localizedDescription }
            }
        }
        .sheet(item: $sheet) { item in
            switch item {
            case .rename:
                EditorRenameSheet(title: model.session.title, save: model.rename)
            case .renameTrack(let track):
                EditorRenameSheet(title: track.name, target: "track") { name in model.rename(track.id, title: name) }
            case .timing(let track):
                let references = model.session.tracks.filter { $0.id != track.id }
                EditorTimingSheet(track: track, references: references) { referenceID, start, end, position in
                    try await model.timingHint(for: track.id, referenceID: referenceID, start: start,
                                               end: end, position: position)
                } matchBPM: { start, end, hint in
                    model.matchBPM(track.id, start: start, end: end, hint: hint)
                } apply: { start, end, position in
                    model.setTiming(track.id, start: start, end: end, offset: position)
                }
            case .separate(let track):
                EditorSeparationSheet(track: track, modelAvailable: MusicStemSeparator.canExtractInstruments,
                                      modelBusy: !engine.canBeginModelOperation, splitChannels: { model.splitChannels(track) }) { method in
                    model.separate(track, method: method, engine: engine)
                }
            }
        }
        .alert("Mix editor", isPresented: Binding(get: { model.errorMessage != nil }, set: { if !$0 { model.errorMessage = nil } })) {
            Button("OK") { model.errorMessage = nil }
        } message: { Text(model.errorMessage ?? "") }
        .alert("Move mix to Trash?", isPresented: Binding(
            get: { mixToTrash != nil }, set: { if !$0 { mixToTrash = nil } }
        ), presenting: mixToTrash) { mix in
            Button("Move to Trash", role: .destructive) { model.trashMix(mix.id) }
            Button("Cancel", role: .cancel) {}
        } message: { mix in
            Text("“\(mix.title)” and its editor audio copies will move to the macOS Trash. Your original recordings and tracks in the library stay in place.")
        }
        .onDisappear { model.adjusting(false) }
        .onChange(of: model.session.id) { _, _ in
            mixCheck = nil
            selectionAnchor = nil
            additionalSelection.removeAll()
            trackInsertion = nil
        }
        .onChange(of: trackIDs) { _, ids in
            additionalSelection.formIntersection(ids)
            if let selectionAnchor, !ids.contains(selectionAnchor) { self.selectionAnchor = model.selectedID }
        }
        .onChange(of: model.session.tracks.isEmpty) { _, isEmpty in if isEmpty { mixCheck = nil } }
    }

    private var header: some View {
        StudioMasthead(lead: "Mix", accent: "editor.") {
            if model.session.tracks.isEmpty {
                Text("Arrange recordings, stems, and generated tracks.")
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                mixesMenu
            } else {
                mixTitle
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) { mixesMenu; fileActions }
                    VStack(alignment: .leading, spacing: 8) { mixesMenu; fileActions }
                }
            }
        } artwork: {
            StudioInstrument(page: .editor)
        }
    }

    private var mixesMenu: some View {
        Menu {
            Button("New mix", systemImage: "plus") { model.createMix() }
            if !model.savedMixes.isEmpty {
                Divider()
                ForEach(model.savedMixes) { mix in
                    Button {
                        model.open(mix)
                    } label: {
                        if model.session.id == mix.id { Label(mix.title, systemImage: "checkmark") }
                        else { Text(mix.title) }
                    }
                }
            }
            if model.canTrashMix {
                Divider()
                Button("Move current mix to Trash…", systemImage: "trash", role: .destructive) {
                    mixToTrash = model.session
                }
            }
        } label: { Label("Your mixes", systemImage: "folder") }
        .fixedSize().disabled(model.busy).accessibilityIdentifier("editor-mixes")
    }

    private var mixTitle: some View {
        Button { sheet = .rename } label: {
            HStack(spacing: 7) {
                Text(model.session.title).lineLimit(1).truncationMode(.tail)
                Image(systemName: "pencil").font(.caption)
            }
            .font(.headline).foregroundStyle(.secondary)
        }
        .buttonStyle(.plain).disabled(model.busy).help("Rename mix")
        .accessibilityLabel("Rename mix, \(model.session.title)")
    }

    private var fileActions: some View {
        HStack(spacing: 8) {
            Button("Add audio…", systemImage: "plus") { importing = true }
                .accessibilityIdentifier("editor-import")
            Button("Generate…", systemImage: "waveform.badge.plus") { generate(nil, false) }
                .accessibilityIdentifier("editor-generate")
            Menu {
                Button("Check mix…", systemImage: "waveform.path") {
                    model.endMixAudition()
                    mixCheck = MixCheckRequest(trackID: model.selectedID, position: model.playback.position)
                }.accessibilityIdentifier("editor-check-mix")
                Divider()
                Button("Export stereo mix…") { exportMix() }.accessibilityIdentifier("editor-export-stereo")
                Button("Export individual tracks…") { exportTracks() }.accessibilityIdentifier("editor-export-tracks")
            } label: { Label("Export", systemImage: "square.and.arrow.up") }
            .accessibilityIdentifier("editor-export")
        }.fixedSize().disabled(model.busy)
    }

    private var empty: some View {
        VStack(spacing: 15) {
            RecordSleeve(print: .grooves, lifted: true).frame(width: 92, height: 92).padding(.trailing, 16)
            Text("Start a mix").font(.title.weight(.semibold)).accessibilityAddTraits(.isHeader)
            Text("Drop your recordings or stems here, or generate a track to edit.")
                .font(.body).foregroundStyle(.secondary).multilineTextAlignment(.center)
            HStack(spacing: 10) {
                Button("Add audio…", systemImage: "folder") { importing = true }
                    .buttonStyle(.studioPrimary).accessibilityIdentifier("editor-import")
                Button("Generate a track…", systemImage: "waveform.badge.plus") { generate(nil, false) }
                    .accessibilityIdentifier("editor-generate")
            }.controlSize(.large).disabled(model.busy)
            if model.canUndo {
                Button("Undo last edit", systemImage: "arrow.uturn.backward") { undoTrackEdit() }
                    .buttonStyle(.link).disabled(model.busy)
                    .focusable().focused($emptyUndoFocused)
                    .onKeyPress(keys: ["z"], phases: .down, action: handleEditKey)
            }
        }
        .padding(.horizontal, 16).padding(.vertical, 46)
        .frame(maxWidth: .infinity)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 16))
        .overlay { RoundedRectangle(cornerRadius: 16).strokeBorder(StudioPalette.rule) }
    }

    private var transport: some View {
        let position = seekDraft ?? model.playback.position
        let time = mixCheck == nil ? PlayerTime.string(position) : EditorMixCheckPanel.time(position)
        return Group {
            HStack(spacing: 10) {
                Button { model.seek(0) } label: { Image(systemName: "backward.end.fill") }
                    .buttonStyle(.plain).accessibilityLabel("Return to start").help("Return to start")
                Button(action: model.togglePlayback) {
                    Image(systemName: model.isPlaybackRequested ? "pause.fill" : "play.fill")
                        .contentTransition(reduceMotion ? .identity : .symbolEffect(.replace))
                        .font(.system(size: 15, weight: .semibold)).frame(width: 34, height: 32)
                        .foregroundStyle(.black).background(.white, in: .circle)
                }.buttonStyle(.plain)
                    .accessibilityLabel(model.isPlaybackRequested ? "Pause mix" : "Play mix")
                    .accessibilityIdentifier("editor-play")
                    .keyboardShortcut(.space, modifiers: [])
                Text(time)
                    .font(.callout.monospacedDigit().weight(.semibold)).frame(minWidth: 31).accessibilityHidden(true)
                StudioSlider("Playback position", value: Binding(get: { seekDraft ?? model.playback.position }, set: { value in
                    if isSeeking { seekDraft = value } else { model.seek(value) }
                }), in: 0...max(0.001, model.session.duration), style: .time,
                    valueText: "\(time) of \(PlayerTime.string(model.session.duration))") { editing in
                    isSeeking = editing
                    if !editing, let target = seekDraft { model.seek(target); seekDraft = nil }
                }
                Text(PlayerTime.string(model.session.duration)).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                EditorOutputMeter(left: model.playback.leftPeak, right: model.playback.rightPeak)
            }
        }
    }

    private var sectionPicker: some View {
        HStack {
            Picker("Display", selection: $showingMixer) {
                Text("Timeline").tag(false)
                Text("Mixer").tag(true)
            }.pickerStyle(.segmented).labelsHidden().fixedSize().accessibilityLabel("Editor view")
            Spacer()
            selectionMenu
            Button { undoTrackEdit() } label: { Image(systemName: "arrow.uturn.backward") }
                .disabled(!model.canUndo || model.busy).help("Undo mix edit").accessibilityLabel("Undo mix edit")
                .accessibilityIdentifier("editor-undo")
            Button { undoTrackEdit(redo: true) } label: { Image(systemName: "arrow.uturn.forward") }
                .disabled(!model.canRedo || model.busy).help("Redo mix edit").accessibilityLabel("Redo mix edit")
        }
    }

    private var trackIDs: [UUID] { model.session.tracks.map(\.id) }

    private var selectedTrackIDs: Set<UUID> {
        var ids = additionalSelection
        if let primary = model.selectedID { ids.insert(primary) }
        return ids.intersection(trackIDs)
    }

    private var selectionMenu: some View {
        let ids = selectedTrackIDs
        let tracks = model.session.tracks.filter { ids.contains($0.id) }
        let multiple = ids.count > 1
        let title = multiple ? "\(ids.count) selected" : "Select tracks"
        return Menu {
            Button("Select all tracks", action: selectAllTracks)
                .disabled(ids.count == model.session.tracks.count)
            if multiple {
                Button("Clear multiple selection") { if let primary = model.selectedID { selectTrack(primary) } }
                Divider()
                Button("Mute selected tracks") { model.setMuted(true, for: ids) }
                    .disabled(tracks.allSatisfy(\.isMuted))
                Button("Unmute selected tracks") { model.setMuted(false, for: ids) }
                    .disabled(!tracks.contains(where: \.isMuted))
                Button("Solo selected tracks") { model.soloTracks(ids) }
                Button("Clear solo") { model.soloTracks([]) }
                    .disabled(!model.session.tracks.contains(where: \.isSolo))
                Divider()
                Button("Move selection up") { model.moveTracks(ids, down: false) }
                    .disabled(!model.canMoveTracks(ids, down: false))
                Button("Move selection down") { model.moveTracks(ids, down: true) }
                    .disabled(!model.canMoveTracks(ids, down: true))
                Divider()
                Button("Remove selected tracks", systemImage: "trash", role: .destructive) { removeTracks(ids, refocus: true) }
            }
        } label: {
            Label(title, systemImage: "checkmark.circle")
        }
        .fixedSize()
        .help("Select multiple tracks and edit them together")
        .accessibilityIdentifier("editor-selection")
    }

    private var timeline: some View {
        let selection = selectedTrackIDs
        return VStack(spacing: 8) {
            sectionPicker
            EditorTimelineRuler(duration: model.session.duration, seek: model.seek)
            VStack(spacing: EditorTimelineLayout.rowSpacing) {
                ForEach(Array(model.session.tracks.enumerated()), id: \.element.id) { index, track in
                    let selected = selection.contains(track.id)
                    EditorTimelineRow(track: track, index: index, duration: model.session.duration,
                                      position: model.playback.position, selected: selected,
                                      reorderSpace: trackReorderSpace,
                                      insertionEdge: trackInsertion?.trackID == track.id ? trackInsertion?.edge : nil,
                                      selection: trackSelector(track, index: index), actions: trackMenu(track),
                                      select: { selectTrack(track.id) },
                                      mute: { model.update(track.id) { $0.isMuted.toggle() } },
                                      solo: { model.update(track.id) { $0.isSolo.toggle() } },
                                      seek: model.seek, move: { offset in model.update(track.id) { $0.offset = offset } },
                                      adjusting: model.adjusting,
                                      reorder: { updateTrackDrag($0, moving: selected ? selection : [track.id]) })
                    .contextMenu { trackActions(track) }
                }
            }
            .coordinateSpace(.named(trackReorderSpace))
            .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { timelineWidth = $0 }
            .onDrop(of: [.url], delegate: LaneDropDelegate(enabled: !model.busy, hover: { location in
                let target = location.flatMap { insertion(at: $0, moving: []) }
                if target != trackInsertion { trackInsertion = target }
            }, drop: { urls, location in
                let audio = AudioDrop.audioFiles(urls)
                guard !audio.isEmpty else { return }
                let target = insertion(at: location, moving: [])
                let index = target.flatMap { target in
                    trackIDs.firstIndex(of: target.trackID).map { $0 + (target.edge == .bottom ? 1 : 0) }
                }
                model.importFiles(audio, at: index)
            }))
        }.disabled(model.busy)
    }

    private func updateTrackDrag(_ drag: EditorTrackDrag, moving ids: Set<UUID>) {
        switch drag {
        case .moving(let location):
            let target = insertion(at: location, moving: ids)
            if target != trackInsertion { trackInsertion = target }
        case .dropped(let location):
            trackInsertion = nil
            guard let target = insertion(at: location, moving: ids) else { return }
            withAnimation(reduceMotion ? nil : .smooth(duration: 0.24)) {
                model.reorderTracks(ids, beside: target.trackID, after: target.edge == .bottom)
            }
        case .cancelled:
            trackInsertion = nil
        }
    }

    private func insertion(at point: CGPoint, moving ids: Set<UUID>) -> TrackInsertion? {
        let order = trackIDs
        let stride = EditorTimelineLayout.rowHeight + EditorTimelineLayout.rowSpacing
        guard !order.isEmpty, point.x >= 0, point.x <= timelineWidth,
              point.y >= 0, point.y <= CGFloat(order.count) * stride else { return nil }
        let index = min(order.count - 1, Int(point.y / stride))
        let trackID = order[index]
        guard !ids.contains(trackID) else { return nil }
        let rowOffset = point.y - CGFloat(index) * stride
        return TrackInsertion(trackID: trackID, edge: rowOffset < EditorTimelineLayout.rowHeight / 2 ? .top : .bottom)
    }

    private var mixer: some View {
        let selection = selectedTrackIDs
        return VStack(spacing: 12) {
            sectionPicker
            LazyVGrid(columns: [.init(.adaptive(minimum: 215, maximum: 400), spacing: 12)], spacing: 12) {
                ForEach(Array(model.session.tracks.enumerated()), id: \.element.id) { index, track in
                    VStack(alignment: .leading, spacing: 12) {
                        HStack {
                            trackSelector(track, index: index)
                            trackMenu(track)
                        }
                        fader(track, pan: false)
                        fader(track, pan: true)
                        HStack {
                            channelButton("Mute", selected: track.isMuted) { model.update(track.id) { $0.isMuted.toggle() } }
                            channelButton("Solo", selected: track.isSolo) { model.update(track.id) { $0.isSolo.toggle() } }
                        }
                    }
                    .padding(14).frame(maxWidth: .infinity, alignment: .leading)
                    .background(StudioPalette.panel, in: .rect(cornerRadius: 10))
                    .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(selection.contains(track.id) ? StudioPalette.ink : StudioPalette.rule) }
                }
            }
        }.disabled(model.busy)
    }

    private func trackSelector(_ track: MixTrack, index: Int) -> some View {
        let selected = selectedTrackIDs.contains(track.id)
        return Button {
            let modifiers = NSEvent.modifierFlags.union(NSApp.currentEvent?.modifierFlags ?? [])
            if modifiers.contains(.shift) { extendSelection(to: track.id) }
            else if modifiers.contains(.command) { toggleTrackSelection(track.id) }
            else { selectTrack(track.id) }
        } label: {
            HStack(spacing: 8) {
                Capsule().fill(EditorTrackColor.color(for: track.id)).frame(width: 3, height: 32)
                VStack(alignment: .leading, spacing: 3) {
                    Text(track.name).font(.callout.weight(.semibold)).lineLimit(1).truncationMode(.middle)
                    Text(track.channelCount == 1 ? "Mono" : "Stereo").font(.caption2).foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading).contentShape(.rect)
        }
        .buttonStyle(.plain)
        .focusable().focused($focusedTrack, equals: track.id)
        .onKeyPress(keys: [.upArrow, .downArrow]) { press in
            if press.modifiers == .option {
                model.moveTracks(selected ? selectedTrackIDs : [track.id], down: press.key == .downArrow)
                return .handled
            }
            let next = index + (press.key == .upArrow ? -1 : 1)
            guard trackIDs.indices.contains(next) else { return .handled }
            if press.modifiers.contains(.shift) { extendSelection(to: trackIDs[next]) }
            else { selectTrack(trackIDs[next]) }
            return .handled
        }
        .onKeyPress(keys: ["a", "z"], phases: .down, action: handleEditKey)
        .onDeleteCommand {
            // The responder command handles both Delete keys. A held key must
            // not keep deleting as focus advances to the next track.
            if let event = NSApp.currentEvent, event.type == .keyDown, event.isARepeat { return }
            if !selected { selectTrack(track.id) }
            removeTracks(selectedTrackIDs, refocus: true)
        }
        .help("Shift-click for a range · Command-click to toggle · Delete to remove")
        .accessibilityLabel(track.name)
        .accessibilityValue(track.channelCount == 1 ? "Mono" : "Stereo")
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityAction(named: Text(selected ? "Remove from selection" : "Add to selection")) { toggleTrackSelection(track.id) }
        .accessibilityAction(named: "Remove track") { removeTracks([track.id], refocus: focusedTrack == track.id) }
        .accessibilityIdentifier("editor-track-\(index)")
    }

    private func trackMenu(_ track: MixTrack) -> some View {
        let title = "Actions for \(track.name)"
        return Menu { trackActions(track) } label: {
            Label(title, systemImage: "ellipsis")
                .labelStyle(.iconOnly).frame(width: 28, height: 28).contentShape(.rect)
        }
        .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
        .accessibilityLabel(title).help(title)
    }

    private func selectTrack(_ id: UUID) {
        selectionAnchor = id
        setSelection([id], primary: id, focus: id)
    }

    private func setSelection(_ ids: Set<UUID>, primary: UUID?, focus: UUID) {
        additionalSelection = ids.subtracting(primary.map { [$0] } ?? [])
        model.selectedID = primary
        focusedTrack = focus
    }

    private func selectAllTracks() {
        guard let primary = model.selectedID ?? focusedTrack ?? trackIDs.first else { return }
        selectionAnchor = primary
        setSelection(Set(trackIDs), primary: primary, focus: primary)
    }

    private func toggleTrackSelection(_ id: UUID) {
        var ids = selectedTrackIDs
        let primary: UUID?
        if ids.remove(id) != nil {
            primary = trackIDs.first(where: ids.contains)
        } else {
            ids.insert(id)
            primary = id
        }
        selectionAnchor = id
        setSelection(ids, primary: primary, focus: id)
    }

    private func extendSelection(to id: UUID) {
        let ids = trackIDs
        let anchor = selectionAnchor ?? model.selectedID ?? id
        guard let first = ids.firstIndex(of: anchor), let last = ids.firstIndex(of: id) else {
            selectTrack(id)
            return
        }
        selectionAnchor = anchor
        setSelection(Set(ids[min(first, last)...max(first, last)]), primary: id, focus: id)
    }

    private func removeTracks(_ ids: Set<UUID>, refocus: Bool) {
        model.removeTracks(ids)
        if refocus, ids.isDisjoint(with: trackIDs) {
            focusedTrack = model.selectedID
            emptyUndoFocused = model.session.tracks.isEmpty
        }
    }

    private func handleEditKey(_ press: KeyPress) -> KeyPress.Result {
        guard press.modifiers == .command || press.modifiers == [.command, .shift] else { return .ignored }
        if press.key == "a" {
            guard press.modifiers == .command else { return .ignored }
            selectAllTracks()
        } else {
            undoTrackEdit(redo: press.modifiers.contains(.shift))
        }
        return .handled
    }

    private func undoTrackEdit(redo: Bool = false) {
        let shouldRefocus = focusedTrack != nil || emptyUndoFocused
        if redo { model.redo() } else { model.undo() }
        if shouldRefocus {
            focusedTrack = model.selectedID
            emptyUndoFocused = model.session.tracks.isEmpty && model.canUndo
        }
    }

    private func inspector(_ track: MixTrack) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            Divider()
            HStack {
                VStack(alignment: .leading, spacing: 3) {
                    Text(track.name).font(.title3.weight(.semibold)).lineLimit(2)
                    Text("\(track.channelCount == 1 ? "Mono" : "Stereo") · \(PlayerTime.string(track.duration))")
                        .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                }
                Spacer()
                Menu { trackActions(track) } label: { Image(systemName: "ellipsis.circle").font(.title3) }
                    .menuStyle(.borderlessButton).fixedSize().accessibilityLabel("More track actions")
            }
            if !showingMixer {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 26) {
                        fader(track, pan: false).frame(minWidth: 170)
                        fader(track, pan: true).frame(minWidth: 170)
                    }
                    VStack(alignment: .leading, spacing: 10) { fader(track, pan: false); fader(track, pan: true) }
                }
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) { editActions(track) }
                VStack(alignment: .leading, spacing: 7) { editActions(track) }
            }
        }.disabled(model.busy)
    }

    @ViewBuilder private func editActions(_ track: MixTrack) -> some View {
        Button("Trim & position…", systemImage: "scissors") { sheet = .timing(track) }
            .accessibilityIdentifier("editor-timing")
        Button("Separate…", systemImage: "square.split.2x1") { sheet = .separate(track) }
            .accessibilityIdentifier("editor-separate")
        Button("Redraw…", systemImage: "waveform.path") { generate(track, true) }
            .help("Use this clip to create a new track beside it")
            .accessibilityIdentifier("editor-redraw")
        Button("Reimagine…", systemImage: "sparkles") { generate(track, false) }
            .accessibilityIdentifier("editor-reimagine")
    }

    @ViewBuilder private func trackActions(_ track: MixTrack) -> some View {
        Button(selectedTrackIDs.contains(track.id) ? "Remove from selection" : "Add to selection") {
            toggleTrackSelection(track.id)
        }
        Button("Move track up") { model.moveTracks([track.id], down: false) }
            .disabled(!model.canMoveTracks([track.id], down: false))
        Button("Move track down") { model.moveTracks([track.id], down: true) }
            .disabled(!model.canMoveTracks([track.id], down: true))
        Divider()
        Button("Rename track…", systemImage: "pencil") { sheet = .renameTrack(track) }
        Button("Trim & position…", systemImage: "scissors") { sheet = .timing(track) }
        Button("Split at playhead") { model.cut(track) }
            .disabled(model.playback.position <= track.offset || model.playback.position >= track.offset + track.duration)
        if track.channelCount == 2 {
            Button("Split left and right channels") { model.splitChannels(track) }
        }
        let polarity = track.isPolarityInverted == true ? "Restore" : "Reverse"
        Button(track.channelCount == 2 ? "\(polarity) right-channel polarity" : "\(polarity) polarity") {
            model.update(track.id) { $0.isPolarityInverted = track.isPolarityInverted == true ? nil : true }
        }
        Button("Separate sounds…") { sheet = .separate(track) }
        Button("Redraw as new track…") { generate(track, true) }
        Button("Reimagine as new track…") { generate(track, false) }
        Divider()
        Button("Remove track", systemImage: "trash", role: .destructive) {
            removeTracks([track.id], refocus: focusedTrack == track.id)
        }
    }

    private func fader(_ track: MixTrack, pan: Bool) -> some View {
        let value = pan ? track.pan : track.gainDB
        let label = pan ? "Pan" : "Volume"
        let detail = pan
            ? (abs(value) < 0.01 ? "Center" : "\(Int((abs(value) * 100).rounded()))% \(value < 0 ? "left" : "right")")
            : String(format: "%+.1f dB", value)
        return VStack(spacing: 4) {
            HStack {
                Text(label).font(.callout)
                Spacer()
                Text(detail).font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            StudioSlider("\(track.name) \(label)", value: Binding(get: {
                let current = model.session.tracks.first { $0.id == track.id } ?? track
                return pan ? current.pan : current.gainDB
            }, set: { value in
                model.update(track.id) { edit in if pan { edit.pan = value } else { edit.gainDB = value } }
            }), in: pan ? -1...1 : min(-60, track.gainDB)...max(12, track.gainDB), detent: 0, fill: .fromDetent,
                valueText: detail, onEditingChanged: model.adjusting)
        }
    }

    private func channelButton(_ title: String, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(title, action: action).buttonStyle(.bordered)
            .tint(selected ? StudioPalette.ink : .secondary)
            .accessibilityValue(selected ? "On" : "Off")
            .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private func exportTracks() {
        let panel = NSOpenPanel()
        panel.title = "Export individual tracks"
        panel.message = "Choose a folder for the time-aligned WAV tracks."
        panel.prompt = "Export tracks"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url { model.exportTracks(to: url) }
    }

    private func exportMix() {
        let panel = NSSavePanel()
        panel.title = "Export stereo mix"
        panel.allowedContentTypes = [.wav]
        panel.nameFieldStringValue = MixSessionStore.exportName(model.session.title) + ".wav"
        panel.canCreateDirectories = true
        if panel.runModal() == .OK, let url = panel.url { model.export(to: url) }
    }
}

private enum EditorSheet: Identifiable {
    case rename, renameTrack(MixTrack), timing(MixTrack), separate(MixTrack)
    var id: String {
        switch self {
        case .rename: "rename"
        case .renameTrack(let track): "rename" + track.id.uuidString
        case .timing(let track): "timing" + track.id.uuidString
        case .separate(let track): "separate" + track.id.uuidString
        }
    }
}

/// Audio dropped on the lanes lands between them: the hovered half of a lane shows the
/// insertion line, and a drop below the last lane adds to the end.
private struct LaneDropDelegate: DropDelegate {
    let enabled: Bool
    let hover: (CGPoint?) -> Void
    let drop: ([URL], CGPoint) -> Void

    // File URLs conform to `.url`, which also covers in-app drags that declare only a URL.
    func validateDrop(info: DropInfo) -> Bool { enabled && info.hasItemsConforming(to: [.url]) }

    func dropUpdated(info: DropInfo) -> DropProposal? {
        hover(info.location)
        return DropProposal(operation: .copy)
    }

    func dropExited(info: DropInfo) { hover(nil) }

    func performDrop(info: DropInfo) -> Bool {
        hover(nil)
        let providers = info.itemProviders(for: [.url])
        guard enabled, !providers.isEmpty else { return false }
        let location = info.location
        Task { @MainActor in
            var urls: [URL] = []
            for provider in providers {
                if let url = await Self.fileURL(from: provider) { urls.append(url) }
            }
            drop(urls, location)
        }
        return true
    }

    @MainActor private static func fileURL(from provider: NSItemProvider) async -> URL? {
        await withCheckedContinuation { continuation in
            _ = provider.loadObject(ofClass: URL.self) { url, _ in continuation.resume(returning: url) }
        }
    }
}

private struct MixCheckRequest {
    let id = UUID()
    let trackID: UUID?
    let position: Double
}


private struct EditorOutputMeter: View {
    let left: Double
    let right: Double

    var body: some View {
        VStack(spacing: 3) {
            channel("L", peak: left)
            channel("R", peak: right)
        }
        .frame(width: 64)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Stereo output peak")
        .accessibilityValue("Left " + decibels(left) + ", right " + decibels(right))
        .help("Output peaks before export headroom is applied")
    }

    private func decibels(_ peak: Double) -> String {
        peak > 0.001 ? String(format: "%.0f dB", 20 * log10(peak)) : "silent"
    }

    private func channel(_ label: String, peak: Double) -> some View {
        HStack(spacing: 3) {
            Text(label).font(.system(size: 8, weight: .medium, design: .monospaced)).foregroundStyle(.secondary)
            GeometryReader { geometry in
                let value = max(0, min(1, 1 + 20 * log10(max(0.001, peak)) / 54))
                Capsule().fill(.white.opacity(0.085))
                Capsule().fill(peak > 1 ? .orange : StudioPalette.ink)
                    .frame(width: geometry.size.width * value)
            }.frame(height: 4)
        }
    }
}
