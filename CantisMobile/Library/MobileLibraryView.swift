import SwiftUI
import UniformTypeIdentifiers

struct MobileLibraryView: View {
    nonisolated static let sleeveSpace = "mobile-library-sleeves"

    let studio: MobileStudio
    let player: MobilePlayer
    @Binding var requestedTake: UUID?
    let compose: () -> Void
    let reuse: (RenderMeasurement) -> Void
    let useReference: (MobilePersonalRecording) -> Void
    let addToMix: (URL) -> Void

    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var compactTransition
    @FocusState private var searchFocused: Bool
    @AccessibilityFocusState private var focusedTake: UUID?
    @SceneStorage("library.collection") private var scope: Scope = .takes
    @SceneStorage("library.query") private var query = ""
    @SceneStorage("library.take") private var takeID: String?
    @SceneStorage("library.recording") private var recordingID: String?
    @SceneStorage("library.detail") private var compactDetail: String?
    @SceneStorage("library.scroll-target") private var scrollTarget: String?
    @SceneStorage("library.favorites-only") private var favoritesOnly = false
    @State private var favorites: Set<UUID> = []
    @State private var recordings: [MobilePersonalRecording] = []
    @State private var showingImporter = false
    @State private var importing = false
    @State private var issues: [String] = []
    @State private var libraryError: String?
    @State private var sleeveFlight: SleeveFlight?

    private enum Scope: String, CaseIterable, Identifiable {
        case takes = "Takes"
        case recordings = "Recordings"
        var id: Self { self }
    }

    private struct SleeveFlight {
        let token = UUID()
        let take: RenderMeasurement
        let origin: CGRect
        var destination: CGRect?
    }

    init(studio: MobileStudio, player: MobilePlayer, requestedTake: Binding<UUID?> = .constant(nil),
         compose: @escaping () -> Void, reuse: @escaping (RenderMeasurement) -> Void,
         useReference: @escaping (MobilePersonalRecording) -> Void, addToMix: @escaping (URL) -> Void) {
        self.studio = studio
        self.player = player
        _requestedTake = requestedTake
        self.compose = compose
        self.reuse = reuse
        self.useReference = useReference
        self.addToMix = addToMix
    }

    private var store: MobileLibraryStore { studio.libraryStore }
    private var search: String { query.trimmingCharacters(in: .whitespacesAndNewlines) }
    private var selectedTake: RenderMeasurement? { studio.history.first { $0.id.uuidString == takeID } }
    private var selectedRecording: MobilePersonalRecording? { recordings.first { $0.id.uuidString == recordingID } }
    private var canImport: Bool { !importing && !studio.importingAudio }

    private var matchingTakes: [RenderMeasurement] {
        let text = search
        return studio.history.filter { run in
            guard !favoritesOnly || favorites.contains(run.id) else { return false }
            return text.isEmpty || run.libraryTitle.localizedStandardContains(text)
                || run.lyrics.localizedStandardContains(text)
                || run.status.libraryTitle.localizedStandardContains(text)
                || (run.composition?.tagsText.localizedStandardContains(text) ?? false)
        }
    }

    private var matchingRecordings: [MobilePersonalRecording] {
        search.isEmpty ? recordings : recordings.filter { $0.originalName.localizedStandardContains(search) }
    }

    var body: some View {
        GeometryReader { proxy in
            let wide = proxy.size.width >= 760 && !typeSize.isAccessibilitySize
            ZStack {
                if wide && !(scope == .takes ? studio.history.isEmpty : recordings.isEmpty) {
                    HStack(spacing: 0) {
                        collection(wide: true)
                            .frame(width: proxy.size.width * 0.54)
                        Rectangle()
                            .fill(StudioPalette.rule)
                            .frame(width: 1)
                            .accessibilityHidden(true)
                        regularPlayer
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    }
                } else if wide {
                    collection(wide: true)
                        .frame(maxWidth: 680)
                } else {
                    compactNavigation
                }
            }
            .coordinateSpace(name: Self.sleeveSpace)
            .overlay(alignment: .topLeading) {
                if let flight = sleeveFlight {
                    let frame = flight.destination ?? flight.origin
                    RecordSleeve(name: flight.take.libraryTitle, tags: flight.take.libraryTags, lifted: false)
                        .frame(width: frame.width, height: frame.height)
                        .position(x: frame.midX, y: frame.midY)
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
            }
            .onChange(of: wide) { sleeveFlight = nil }
            .onChange(of: player.url) { _, url in
                if wide, scope == .takes, let take = selectedTake ?? matchingTakes.first, take.audio == url {
                    takeID = take.id.uuidString
                    compactDetail = Scope.takes.rawValue
                }
            }
        }
        .background(StudioPalette.backdrop)
        .ignoresSafeArea(.keyboard, edges: searchFocused ? [] : .bottom)
        .fileImporter(isPresented: $showingImporter, allowedContentTypes: [.audio],
                      allowsMultipleSelection: true, onCompletion: importRecordings)
        .task(id: studio.recordingsRevision) { await reload() }
        .task(id: sleeveFlight?.token) {
            guard let token = sleeveFlight?.token else { return }
            try? await Task.sleep(for: .milliseconds(380))
            if !Task.isCancelled, sleeveFlight?.token == token, sleeveFlight?.destination == nil { sleeveFlight = nil }
        }
        .onAppear(perform: refreshTakes)
        .onChange(of: requestedTake, initial: true) { openRequestedTake() }
        .onChange(of: studio.history.map(\.id)) { openRequestedTake() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { refreshTakes() } else { sleeveFlight = nil }
        }
        .onChange(of: reduceMotion) { _, reduced in
            if reduced { sleeveFlight = nil }
        }
        .alert("Library", isPresented: Binding(
            get: { libraryError != nil }, set: { if !$0 { libraryError = nil } }
        )) {
            Button("OK", role: .cancel) { libraryError = nil }
        } message: {
            Text(libraryError ?? "")
        }
    }

    private var compactNavigation: some View {
        NavigationStack {
            collection(wide: false)
                .background(StudioPalette.backdrop.ignoresSafeArea())
                .navigationTitle("Library")
                .toolbarVisibility(.hidden, for: .navigationBar)
                .navigationDestination(isPresented: Binding(
                    get: { hasCompactDetail },
                    set: { if !$0 { closeDetail() } }
                )) {
                    Group {
                        if scope == .takes, let selectedTake, !reduceMotion, !typeSize.isAccessibilitySize {
                            compactPlayer.navigationTransition(.zoom(sourceID: selectedTake.id, in: compactTransition))
                        } else {
                            compactPlayer
                        }
                    }
                    .navigationBarTitleDisplayMode(.inline)
                    .toolbarVisibility(.visible, for: .navigationBar)
                }
        }
    }

    private var hasCompactDetail: Bool {
        (compactDetail == Scope.takes.rawValue && selectedTake != nil)
            || (compactDetail == Scope.recordings.rawValue && selectedRecording != nil)
    }

    @ViewBuilder private var compactPlayer: some View {
        if compactDetail == Scope.takes.rawValue, let run = selectedTake {
            takePlayer(run, wide: false)
        } else if let recording = selectedRecording {
            recordingPlayer(recording, wide: false)
        }
    }

    @ViewBuilder private var regularPlayer: some View {
        switch scope {
        case .takes:
            if let run = selectedTake ?? matchingTakes.first {
                takePlayer(run, wide: true)
            } else {
                ContentUnavailableView("No take selected", systemImage: "waveform")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        case .recordings:
            if let recording = selectedRecording ?? matchingRecordings.first {
                recordingPlayer(recording, wide: true)
            } else {
                ContentUnavailableView("No recording selected", systemImage: "waveform")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
    }

    private func takePlayer(_ run: RenderMeasurement, wide: Bool) -> some View {
        MobileTakeDetail(run: run, studio: studio, player: player, store: store, favorites: $favorites,
                         wide: wide, focusTitle: !wide || selectedTake?.id == run.id,
                         sleeveInFlight: sleeveFlight?.take.id == run.id,
                         onSleeveFrame: { finishSleeveFlight(for: run, frame: $0) },
                         reuse: { reuse(run) }, addToMix: { addToMix(run.audio) })
            .id(run.id)
    }

    private func recordingPlayer(_ recording: MobilePersonalRecording, wide: Bool) -> some View {
        let url = store.recordingURL(recording)
        return MobileRecordingDetail(recording: recording, url: url, studio: studio, player: player, wide: wide,
                                     useReference: { useReference(recording) },
                                     addToMix: { addToMix(url) }, importRecording: {
                                         closeDetail()
                                         showingImporter = true
                                     }, onDelete: {
                                         recordingID = nil
                                         closeDetail()
                                     })
            .id(recording.id)
    }

    private func collection(wide: Bool) -> some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 0) {
                MobileStudioHeader(lead: scope == .takes ? "Track" : "Sound", accent: "library.") {
                    EmptyView()
                } artwork: {
                    StudioInstrument(page: .library)
                }
                .environment(\.horizontalSizeClass, wide ? .regular : .compact)
                .padding(.bottom, 14)
                .id("library-header")
                collectionPicker.padding(.bottom, 14)
                if scope == .recordings && !recordings.isEmpty {
                    Button { showingImporter = true } label: {
                        Label("Import recording", systemImage: "plus")
                    }
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
                    .disabled(!canImport)
                    .padding(.bottom, 14)
                }
                if !(scope == .takes ? studio.history.isEmpty : recordings.isEmpty) || !query.isEmpty {
                    searchField.padding(.bottom, 14)
                }
                if scope == .takes { takeRows(wide: wide) } else { recordingRows(wide: wide) }
                if !issues.isEmpty {
                    ForEach(issues, id: \.self) { Text($0).font(.footnote).foregroundStyle(.secondary) }
                }
            }
            .scrollTargetLayout()
            .padding(.horizontal, wide ? 28 : 20)
            .padding(.top, wide ? 26 : 16)
            .padding(.bottom, 24)
        }
        .scrollPosition(id: $scrollTarget, anchor: .top)
        .scrollDismissesKeyboard(.interactively)
        .refreshable {
            refreshTakes()
            await reload()
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            if !wide, studio.active == nil, let url = player.url {
                transport(at: url)
            }
        }
        .accessibilityIdentifier("library-workspace")
    }

    private var collectionPicker: some View {
        MobileStudioSegments {
            ForEach(Scope.allCases) { option in
                Button {
                    guard scope != option else { return }
                    scrollTarget = "library-header"
                    scope = option
                    compactDetail = nil
                    sleeveFlight = nil
                } label: {
                    Text(option.rawValue).frame(maxWidth: .infinity)
                }
                .buttonStyle(MobileStudioSegmentStyle(selected: scope == option))
                .accessibilityAddTraits(scope == option ? .isSelected : [])
            }
        }
        .accessibilityLabel("Library collection")
    }

    private var searchField: some View {
        HStack(spacing: 8) {
            HStack(spacing: 10) {
                Image(systemName: "magnifyingglass").accessibilityHidden(true)
                TextField(scope == .takes ? "Search takes" : "Search recordings", text: $query)
                    .focused($searchFocused)
                    .submitLabel(.search)
                    .accessibilityIdentifier("library-search")
                if !query.isEmpty {
                    Button {
                        query = ""
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .frame(minWidth: 44, minHeight: 44)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Clear search")
                }
            }
            .font(.body)
            .frame(minHeight: 44)
            .padding(.horizontal, 14)
            .background(StudioPalette.panel, in: Capsule())
            .overlay { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
            if scope == .takes {
                Button {
                    favoritesOnly.toggle()
                } label: {
                    Image(systemName: favoritesOnly ? "star.fill" : "star")
                        .foregroundStyle(favoritesOnly ? StudioPalette.pink : .secondary)
                        .frame(width: 44, height: 44)
                }
                .buttonStyle(.plain)
                .background(StudioPalette.panel, in: Circle())
                .overlay { Circle().strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
                .accessibilityLabel(favoritesOnly ? "Show all takes" : "Show favorites")
                .accessibilityAddTraits(favoritesOnly ? .isSelected : [])
            }
        }
    }

    @ViewBuilder private func takeRows(wide: Bool) -> some View {
        let entries = matchingTakes
        let highlighted = wide ? (selectedTake ?? entries.first)?.id : selectedTake?.id
        if entries.isEmpty {
            if !search.isEmpty {
                emptySearch
            } else if favoritesOnly {
                ContentUnavailableView("No favorites", systemImage: "star",
                                       description: Text("Open a take to add it to favorites."))
            } else {
                emptyCollection(recording: false)
            }
        } else {
            LazyVGrid(columns: sleeveColumns, alignment: .leading, spacing: 20) {
                ForEach(entries) { take in
                    MobileLibraryTakeRow(run: take, favored: favorites.contains(take.id), selected: highlighted == take.id,
                                         sleeveHidden: sleeveFlight?.take.id == take.id,
                                         open: { open(take, source: $0, wide: wide) })
                        .matchedTransitionSource(id: take.id, in: compactTransition)
                        .accessibilityFocused($focusedTake, equals: take.id)
                        .id(take.id.uuidString)
                }
            }
        }
    }

    @ViewBuilder private func recordingRows(wide: Bool) -> some View {
        let entries = matchingRecordings
        if importing { ProgressView("Importing recordings…").padding(.vertical, 15) }
        if entries.isEmpty && !importing {
            if !search.isEmpty {
                emptySearch
            } else {
                emptyCollection(recording: true)
            }
        } else {
            Divider().overlay(StudioPalette.rule)
            ForEach(entries) { recording in
                recordingRow(recording, wide: wide)
                    .overlay(alignment: .bottom) { Divider().overlay(StudioPalette.rule).allowsHitTesting(false) }
                    .id("recording-" + recording.id.uuidString)
            }
        }
    }

    private var sleeveColumns: [GridItem] {
        typeSize.isAccessibilitySize ? [GridItem(.flexible())] : [GridItem(.adaptive(minimum: 135, maximum: 205), spacing: 16, alignment: .top)]
    }

    private func emptyCollection(recording: Bool) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(recording ? "No recordings yet" : "No takes yet")
                .font(.system(.title, design: .serif).italic())
                .accessibilityAddTraits(.isHeader)
            Text(recording ? "Bring in an audio file to listen or use as a reference." : "Generate a take in Compose to start your collection.")
                .foregroundStyle(.secondary)
            Button(action: recording ? { showingImporter = true } : compose) {
                Label(recording ? "Import recording" : "Open Compose", systemImage: recording ? "plus" : "music.note")
            }
            .buttonStyle(MobileStudioButtonStyle(.primary))
            .disabled(recording && !canImport)
        }
        .padding(.vertical, 30)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var emptySearch: some View {
        ContentUnavailableView {
            Label("No matches", systemImage: "magnifyingglass")
        } actions: {
            Button("Clear search") { query = "" }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
        }
    }

    private func recordingRow(_ recording: MobilePersonalRecording, wide: Bool) -> some View {
        let selected = wide ? recording.id == (selectedRecording ?? matchingRecordings.first)?.id : recording.id.uuidString == recordingID
        let available = MobileLibraryStore.hasFile(at: store.recordingURL(recording))
        return VStack(alignment: .leading, spacing: 8) {
            Button {
                searchFocused = false
                recordingID = selected && !wide ? nil : recording.id.uuidString
                compactDetail = wide ? Scope.recordings.rawValue : nil
            } label: {
                HStack(spacing: 12) {
                    RecordSleeve(name: recording.title, tags: [])
                        .frame(width: 66, height: 66)
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 4) {
                        Text(recording.title).font(.headline).lineLimit(2)
                        Text(recording.createdAt, format: .dateTime.month(.abbreviated).day())
                            .font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 6)
                    Text(MobilePreviewControls.timeLabel(recording.duration))
                        .font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
                }
                .frame(maxWidth: .infinity, minHeight: 54, alignment: .leading)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityAddTraits(selected ? .isSelected : [])
            .accessibilityIdentifier("recording-row-\(recording.id.uuidString)")
            if selected && !wide {
                if studio.active == nil && available {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) { recordingActions(recording, available: available) }
                        VStack(alignment: .leading, spacing: 8) { recordingActions(recording, available: available) }
                    }
                }
                Button {
                    compactDetail = Scope.recordings.rawValue
                } label: {
                    Label("Recording details", systemImage: "info.circle")
                        .frame(minHeight: 44, alignment: .leading)
                }
                .buttonStyle(.plain)
                .foregroundStyle(StudioPalette.ink)
            }
        }
        .padding(.horizontal, 10)
        .padding(.bottom, selected && !wide ? 4 : 0)
        .background(selected ? StudioPalette.cobalt.opacity(0.12) : .clear, in: RoundedRectangle(cornerRadius: 11))
        .overlay { RoundedRectangle(cornerRadius: 11).strokeBorder(selected ? StudioPalette.ink : .clear).allowsHitTesting(false) }
        .padding(.vertical, 5)
    }

    @ViewBuilder private func recordingActions(_ recording: MobilePersonalRecording, available: Bool) -> some View {
        Button {
            useReference(recording)
        } label: {
            Label("Use as reference", systemImage: "waveform")
                .font(.subheadline).fixedSize(horizontal: true, vertical: false)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .disabled(!available || studio.active != nil || studio.importingAudio)
        Button {
            addToMix(store.recordingURL(recording))
        } label: {
            Label("Add to Mix", systemImage: "slider.horizontal.3")
                .font(.subheadline).fixedSize(horizontal: true, vertical: false)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .disabled(!available || studio.active != nil)
    }

    private func transport(at url: URL) -> some View {
        let title = studio.history.first { $0.audio == url }?.libraryTitle ?? url.deletingPathExtension().lastPathComponent
        return MobilePlaybackStrip(title: title, elapsed: player.currentTime, playing: player.isPlaying) {
            do { try player.toggle(url) } catch { libraryError = "Playback unavailable. \(error.localizedDescription)" }
        }
    }

    private func open(_ run: RenderMeasurement, source: CGRect, wide: Bool) {
        let selected = wide ? (selectedTake ?? matchingTakes.first)?.id == run.id : hasCompactDetail
        if wide, !selected, !reduceMotion, !typeSize.isAccessibilitySize, scenePhase == .active,
           !source.isEmpty, !source.isInfinite, !source.isNull {
            sleeveFlight = SleeveFlight(take: run, origin: source)
        } else {
            sleeveFlight = nil
        }
        searchFocused = false
        takeID = run.id.uuidString
        compactDetail = Scope.takes.rawValue
        studio.acknowledgeResult(run.id)
    }

    private func finishSleeveFlight(for run: RenderMeasurement, frame: CGRect) {
        guard let flight = sleeveFlight, flight.take.id == run.id, flight.destination == nil, !frame.isEmpty else { return }
        Task { @MainActor in
            await Task.yield()
            guard sleeveFlight?.token == flight.token else { return }
            withAnimation(.easeInOut(duration: 0.28), completionCriteria: .removed) {
                sleeveFlight?.destination = frame
            } completion: {
                if sleeveFlight?.token == flight.token { sleeveFlight = nil }
            }
        }
    }

    private func closeDetail() {
        let returningTake = compactDetail == Scope.takes.rawValue ? selectedTake?.id : nil
        sleeveFlight = nil
        compactDetail = nil
        if let returningTake {
            Task { @MainActor in
                await Task.yield()
                focusedTake = returningTake
            }
        }
    }

    private func openRequestedTake() {
        guard let requestedTake, studio.history.contains(where: { $0.id == requestedTake }) else { return }
        searchFocused = false
        sleeveFlight = nil
        scope = .takes
        takeID = requestedTake.uuidString
        compactDetail = Scope.takes.rawValue
        studio.acknowledgeResult(requestedTake)
        self.requestedTake = nil
    }

    private func reload() async {
        let contents = await store.contents()
        guard !Task.isCancelled else { return }
        favorites = contents.favorites
        recordings = contents.recordings
        issues = contents.issues
    }

    private func refreshTakes() {
        studio.refreshHistory()
        if let url = player.url, !MobileLibraryStore.hasFile(at: url) { player.stop() }
    }

    private func importRecordings(_ result: Result<[URL], Error>) {
        switch result {
        case .failure(let error as CocoaError) where error.code == .userCancelled:
            break
        case .failure(let error):
            libraryError = "Couldn’t import recordings. \(error.localizedDescription)"
        case .success(let urls):
            guard !urls.isEmpty, canImport else { return }
            scope = .recordings
            query = ""
            importing = true
            Task {
                defer { importing = false }
                var failures: [String] = []
                var firstImported: UUID?
                for url in urls {
                    do {
                        let imported = try await store.importRecording(from: url)
                        if firstImported == nil { firstImported = imported.id }
                    }
                    catch { failures.append("\(url.lastPathComponent) — \(error.localizedDescription)") }
                }
                if let firstImported {
                    recordingID = firstImported.uuidString
                    studio.recordingsDidChange()
                }
                if !failures.isEmpty { libraryError = failures.joined(separator: "\n") }
            }
        }
    }
}

private struct MobileLibraryTakeRow: View {
    let run: RenderMeasurement
    let favored: Bool
    let selected: Bool
    let sleeveHidden: Bool
    let open: (CGRect) -> Void

    @Environment(\.dynamicTypeSize) private var typeSize
    @State private var sleeveFrame = CGRect.zero

    var body: some View {
        Button {
            open(sleeveFrame)
        } label: {
            VStack(alignment: .leading, spacing: 7) {
                if !typeSize.isAccessibilitySize {
                    RecordSleeve(name: run.libraryTitle, tags: run.libraryTags)
                        .opacity(sleeveHidden ? 0 : 1)
                        .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .named(MobileLibraryView.sleeveSpace)) }) {
                            sleeveFrame = $0
                        }
                }
                Text(run.libraryTitle)
                    .font(.headline)
                    .lineLimit(typeSize.isAccessibilitySize ? nil : 2)
                HStack(spacing: 6) {
                    Text(MobilePreviewControls.timeLabel(Double(run.preset.rawValue)))
                        .font(.caption.monospacedDigit())
                    if run.status != .complete {
                        Label(run.status.libraryTitle, systemImage: run.status.librarySymbol).font(.caption)
                    } else {
                        Text(run.started, format: .dateTime.month(.abbreviated).day()).font(.caption)
                    }
                    if favored {
                        Image(systemName: "star.fill").font(.caption).foregroundStyle(StudioPalette.pink)
                            .accessibilityLabel("Favorite")
                    }
                }
                .foregroundStyle(.secondary)
            }
            .padding(6)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background(selected ? StudioPalette.cobalt.opacity(0.14) : .clear, in: RoundedRectangle(cornerRadius: 10))
        .overlay {
            RoundedRectangle(cornerRadius: 10).strokeBorder(selected ? StudioPalette.ink.opacity(0.75) : .clear)
                .allowsHitTesting(false)
        }
        .padding(.vertical, 3)
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityIdentifier("take-row-\(run.id.uuidString)")
    }
}

extension View {
    func mobileLibraryControl() -> some View {
        background(StudioPalette.panel, in: RoundedRectangle(cornerRadius: 10))
            .overlay { RoundedRectangle(cornerRadius: 10).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
    }
}
