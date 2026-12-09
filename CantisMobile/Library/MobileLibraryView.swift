import SwiftUI
import UniformTypeIdentifiers

struct MobileLibraryView: View {

    let studio: MobileStudio
    let player: MobilePlayer
    @Binding var requestedTake: UUID?
    /// Set by another page, such as Record's "All recordings", to open the recordings collection.
    @Binding var requestedRecordings: Bool
    /// True while this page shows a sheet, dialog, alert or file picker, so the workspace's shortcuts stand aside.
    @Binding var presenting: Bool
    let compose: () -> Void
    let reuse: (RenderMeasurement) -> Void
    let useReference: (MobilePersonalRecording) -> Void
    let addToMix: (URL) -> Void

    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.mobileFoldLine) private var foldLine
    @Environment(\.mobileHingeLine) private var hingeLine
    @Environment(\.mobileStatusLane) private var statusLane
    /// The wide control row in global coordinates, so an unfolded hinge can split it.
    @State private var controlRow = CGRect.zero
    @Environment(MobileSleeveSession.self) private var sleeveSession: MobileSleeveSession?
    @Environment(MobileIntelligence.self) private var intelligence: MobileIntelligence?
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
    /// A take page opened from outside the collection, which fades in rather than sliding or zooming.
    @State private var fadingIn: UUID?
    /// A take page opened from outside hasn't appeared yet, so the collection under it stays out of sight.
    @State private var awaitingPage = false
    /// Whether the collection and the player sit side by side, so a take opens in place rather than being pushed.
    @State private var wideLayout = false
    @State private var waveforms = MobileSleeveWaveforms()
    @State private var notice: String?
    @State private var importResult: ImportFeedback?
    @State private var favoriteToggles = 0
    @State private var exportTake: RenderMeasurement?
    @State private var pendingDeletion: MobilePersonalRecording?
    @State private var pendingTakeDeletion: RenderMeasurement?
    @State private var deleting = false
    /// Recordings that share a name and day with another, so their rows add the time of day.
    @State private var recordingsShowingTime: Set<UUID> = []
    @State private var recordingsMissingAudio: Set<UUID> = []
    @State private var takesWithAudio: Set<UUID> = []
    /// The sleeve grid's row in global coordinates, so its columns can keep a gutter on an unfolded hinge.
    @State private var gridRow = MobileGridRow()

    private enum Scope: String, CaseIterable, Identifiable {
        case takes = "Takes"
        case recordings = "Recordings"
        var id: Self { self }
    }

    private struct TakeAudioCheck: Hashable {
        let takes: [UUID]
        let active: Bool
    }

    private struct ImportFeedback: Equatable {
        let token = UUID()
        let succeeded: Bool
    }

    /// A sleeve on its way into a take page's jacket. The workspace draws it, above the pages and their status
    /// pills, so a sleeve leaving the take-ready pill is never under the pill it left.
    private var sleeveFlight: MobileSleeveFlight? {
        get { sleeveSession?.flight }
        nonmutating set { sleeveSession?.flight = newValue }
    }

    init(studio: MobileStudio, player: MobilePlayer, requestedTake: Binding<UUID?> = .constant(nil),
         requestedRecordings: Binding<Bool> = .constant(false), presenting: Binding<Bool> = .constant(false), compose: @escaping () -> Void, reuse: @escaping (RenderMeasurement) -> Void,
         useReference: @escaping (MobilePersonalRecording) -> Void, addToMix: @escaping (URL) -> Void) {
        self.studio = studio
        self.player = player
        _requestedTake = requestedTake
        _requestedRecordings = requestedRecordings
        _presenting = presenting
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
    private var isPresenting: Bool {
        showingImporter || exportTake != nil || pendingDeletion != nil || pendingTakeDeletion != nil || libraryError != nil
    }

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
                    // While a take's cover desk is open the collection steps aside, so the page has the width to set
                    // its crate and guidance beside the jacket; it slides back when the desk closes. On an open
                    // iPhone Duo the page then spans the hinge, and its own spread puts the jacket and crate in one
                    // half and the guidance in the other.
                    let darkroom = scope == .takes && intelligence?.deskTake != nil
                        && intelligence?.deskTake == (selectedTake ?? matchingTakes.first)?.id
                    HStack(spacing: 0) {
                        // A half-open hinge takes the rule between the collection and the player.
                        let frame = proxy.frame(in: .global)
                        collection(wide: true)
                            .frame(width: darkroom ? 0 : MobileFold.leadingWidth(foldLine: foldLine, rowMinX: frame.minX,
                                                                  rowWidth: frame.width, gutter: 1, minimumLeading: 340,
                                                                  minimumTrailing: 340) ?? proxy.size.width * 0.54)
                            .clipped()
                            .opacity(darkroom ? 0 : 1)
                            .allowsHitTesting(!darkroom)
                            .accessibilityHidden(darkroom)
                            // A status pill keeps to the collection, clear of the player's rows beside it.
                            .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { statusLane?.pane = $0 }
                            .onDisappear { statusLane?.pane = nil }
                        Rectangle()
                            .fill(StudioPalette.rule)
                            .frame(width: darkroom ? 0 : 1)
                            .accessibilityHidden(true)
                        regularPlayer
                            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                    }
                    .animation(reduceMotion ? nil : MobileStudioMotion.panel, value: darkroom)
                } else if wide {
                    collection(wide: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                } else {
                    compactNavigation
                }
            }
            .onChange(of: wide) { sleeveFlight = nil }
            .onChange(of: wide, initial: true) { _, wide in wideLayout = wide }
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
        // A desk opened on the take a wide page shows by default becomes the chosen take, so a fold or a narrower
        // window brings its page (and the desk) back rather than leaving the desk working out of sight.
        .onChange(of: intelligence?.deskTake) { _, id in
            guard let id else { return }
            takeID = id.uuidString
            compactDetail = Scope.takes.rawValue
        }
        .task(id: studio.recordingsRevision) { await reload() }
        .task(id: TakeAudioCheck(takes: studio.history.map(\.id), active: scenePhase == .active)) {
            let audio = studio.history.map { ($0.id, $0.audio) }
            let present = await Task.detached(priority: .utility) {
                Set(audio.filter { MobileLibraryStore.hasFile(at: $0.1) }.map(\.0))
            }.value
            if !Task.isCancelled { takesWithAudio = present }
        }
        .task(id: sleeveFlight?.token) {
            guard let token = sleeveFlight?.token else { return }
            // A page that is still being built, as when Library opens from the pill, gets a moment to lay out.
            try? await Task.sleep(for: .milliseconds(700))
            if !Task.isCancelled, sleeveFlight?.token == token, sleeveFlight?.destination == nil { sleeveFlight = nil }
        }
        .onAppear(perform: refreshTakes)
        .onChange(of: requestedTake, initial: true) { openRequestedTake() }
        .onChange(of: requestedRecordings, initial: true) { _, requested in
            guard requested else { return }
            requestedRecordings = false
            requestedTake = nil
            scope = .recordings
        }
        .onChange(of: studio.history.map(\.id)) { openRequestedTake() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { refreshTakes() } else { sleeveFlight = nil }
        }
        .onChange(of: reduceMotion) { _, reduced in
            if reduced { sleeveFlight = nil }
        }
        .sensoryFeedback(trigger: importResult) { _, result in
            result.map { $0.succeeded ? .success : .error }
        }
        .sensoryFeedback(.impact(weight: .light), trigger: favoriteToggles)
        .sheet(item: $exportTake) { take in
            NavigationStack { MobileAudioExportView(url: take.audio, title: take.libraryTitle) }
        }
        .confirmationDialog("Delete this recording?", isPresented: Binding(
            get: { pendingDeletion != nil }, set: { if !$0 { pendingDeletion = nil } }
        ), titleVisibility: .visible, presenting: pendingDeletion) { recording in
            Button("Delete recording", role: .destructive) { delete(recording) }
            Button("Cancel", role: .cancel) {}
        } message: { recording in
            if MobileRecordingDetail.isReferenced(store.recordingURL(recording), in: studio) {
                Text("This removes the Cantis copy. Any draft, preset, or take brief that uses it will need a replacement recording.")
            } else {
                Text("This removes the Cantis copy of \(recording.originalName).")
            }
        }
        .confirmationDialog("Delete this take?", isPresented: Binding(
            get: { pendingTakeDeletion != nil }, set: { if !$0 { pendingTakeDeletion = nil } }
        ), titleVisibility: .visible, presenting: pendingTakeDeletion) { take in
            Button("Delete take", role: .destructive) { delete(take) }
            Button("Cancel", role: .cancel) {}
        } message: { take in
            Text("This removes \(take.libraryTitle), its audio and its brief from this device. Mixes keep their own copy.")
        }
        .onChange(of: isPresenting, initial: true) { _, presenting in self.presenting = presenting }
        .task(id: notice) {
            guard notice != nil else { return }
            try? await Task.sleep(for: .seconds(5))
            if !Task.isCancelled { notice = nil }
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
                // A take asked for from outside opens over the collection, which stays out of sight meanwhile.
                .opacity(requestedTake == nil && !awaitingPage ? 1 : 0)
                .background(StudioPalette.backdrop.ignoresSafeArea())
                .navigationTitle("Library")
                .toolbarVisibility(.hidden, for: .navigationBar)
                .navigationDestination(isPresented: Binding(
                    get: { hasCompactDetail },
                    set: { if !$0 { closeDetail() } }
                )) {
                    Group {
                        // A page opened from the pill arrives with its sleeve or a fade, not by zooming from the grid.
                        if scope == .takes, let selectedTake, !reduceMotion, !typeSize.isAccessibilitySize,
                           fadingIn != selectedTake.id {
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
                         sleeveInFlight: sleeveFlight?.id == run.id,
                         fadesIn: fadingIn == run.id,
                         appeared: { if awaitingPage { Task { @MainActor in releasePush() } } },
                         onSleeveFrame: { finishSleeveFlight(for: run, frame: $0) },
                         reuse: { reuse(run) }, addToMix: { addToMix(run.audio) })
            .id(run.id)
    }

    private func recordingPlayer(_ recording: MobilePersonalRecording, wide: Bool) -> some View {
        let url = store.recordingURL(recording)
        return MobileRecordingDetail(recording: recording, url: url, studio: studio, player: player, wide: wide,
                                     waveforms: waveforms,
                                     useReference: { useReference(recording) },
                                     addToMix: { addToMix(url) }, importRecording: {
                                         closeDetail()
                                         showingImporter = true
                                     }, onDelete: {
                                         waveforms.forget(url)
                                         recordingID = nil
                                         closeDetail()
                                     })
            .id(recording.id)
    }

    private func collection(wide: Bool) -> some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 0) {
                MobileStudioHeader(lead: "Track", accent: "library.") {
                    EmptyView()
                } artwork: {
                    StudioInstrument(page: .library)
                }
                .environment(\.horizontalSizeClass, wide ? .regular : .compact)
                .padding(.bottom, 14)
                .id("library-header")
                let searchable = !(scope == .takes ? studio.history.isEmpty : recordings.isEmpty) || !query.isEmpty
                if sizeClass == .regular && !typeSize.isAccessibilitySize {
                    // With room to spare, the switch hugs its segments and search runs on beside it. Across an
                    // unfolded hinge the switch keeps to the leading side and search starts past the crease, on
                    // the same gutter as the grid below.
                    let split = MobileFold.leadingWidth(foldLine: hingeLine, rowMinX: controlRow.minX,
                                                        rowWidth: controlRow.width, gutter: 32,
                                                        minimumLeading: 200, minimumTrailing: 200)
                    HStack(spacing: split == nil ? 12 : 32) {
                        collectionPicker
                            .frame(width: split, alignment: .leading)
                        if searchable { searchField } else { Spacer(minLength: 0) }
                    }
                    .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { controlRow = $0 }
                    .padding(.bottom, 14)
                } else {
                    collectionPicker.padding(.bottom, 14)
                }
                if scope == .recordings && !recordings.isEmpty {
                    Button { showingImporter = true } label: {
                        Label("Import recording", systemImage: "plus")
                    }
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
                    .disabled(!canImport)
                    .padding(.bottom, 14)
                }
                if scope == .recordings, let notice {
                    Label(notice, systemImage: "checkmark.circle")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .padding(.bottom, 14)
                        .accessibilityIdentifier("library-notice")
                }
                if searchable && (sizeClass != .regular || typeSize.isAccessibilitySize) {
                    searchField.padding(.bottom, 14)
                }
                // Switching collections, the outgoing one fades and the incoming one fades in with a small rise.
                Group {
                    if scope == .takes { takeRows(wide: wide) } else { recordingRows(wide: wide) }
                }
                .id(scope)
                .transition(reduceMotion ? .opacity : .asymmetric(insertion: .opacity.combined(with: .offset(y: 6)),
                                                                  removal: .opacity))
                if deleting { ProgressView("Deleting recording…").padding(.vertical, 12) }
                if !issues.isEmpty {
                    ForEach(issues, id: \.self) { Text($0).font(.footnote).foregroundStyle(.secondary) }
                }
            }
            .scrollTargetLayout()
            .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout, value: scope)
            .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout, value: matchingRecordings.map(\.id))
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
        MobileStudioSegments(.view, width: .fitWhenRegular) {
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
            } else if favoritesOnly && !studio.history.isEmpty {
                ContentUnavailableView("No favorites", systemImage: "star",
                                       description: Text("Open a take to add it to favorites."))
            } else {
                MobileLibraryEmptyTakes(starters: Array(studio.starterPresets.reversed()),
                                        columns: sleeveColumns(wide: wide),
                                        startersEnabled: studio.active == nil,
                                        choose: { preset in
                                            studio.loadPreset(preset)
                                            compose()
                                        }, compose: compose)
            }
        } else {
            LazyVGrid(columns: sleeveColumns(wide: wide), alignment: .leading, spacing: 20) {
                ForEach(entries) { take in
                    MobileLibraryTakeRow(run: take, favored: favorites.contains(take.id), selected: highlighted == take.id,
                                         sleeveHidden: sleeveFlight.map { $0.fromGrid && $0.id == take.id } ?? false,
                                         open: { open(take, source: $0, wide: wide) })
                        // The drag sits inside the menu, so a take whose menu is already open can still be dragged
                        // away from it, the sleeve leaving the menu behind.
                        .mobileLibraryDraggable(take.status == .complete && takesWithAudio.contains(take.id) ? take.audio : nil,
                                                sleeve: 96) {
                            RecordSleeve(name: take.libraryTitle, tags: take.libraryTags, cover: take.coverURL)
                        }
                        .contextMenu { takeMenu(take) }
                        .matchedTransitionSource(id: take.id, in: compactTransition)
                        .accessibilityFocused($focusedTake, equals: take.id)
                        .id(take.id.uuidString)
                        .transition(cellTransition)
                }
            }
            // A take arriving, leaving, or filtered by favourites or search scales in or out while the rest reflow.
            .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout, value: entries.map(\.id))
            .frame(maxWidth: .infinity, alignment: .leading)
            .onGeometryChange(for: MobileGridRow.self) { MobileGridRow($0.frame(in: .global)) } action: { gridRow = $0 }
        }
    }

    @ViewBuilder private func recordingRows(wide: Bool) -> some View {
        let entries = matchingRecordings
        if importing { ProgressView("Importing recordings…").padding(.vertical, 15) }
        if entries.isEmpty && !importing {
            if !search.isEmpty {
                emptySearch
            } else {
                MobileLibraryEmptyRecordings(canImport: canImport) { showingImporter = true }
                    // Across an unfolded hinge the invitation keeps to the leading half, so its sentence and
                    // ghost rows never run over the crease.
                    .frame(maxWidth: foldedColumnWidth, alignment: .leading)
            }
        } else {
            Divider().overlay(StudioPalette.rule)
            ForEach(entries) { recording in
                recordingRow(recording, wide: wide, showsTime: recordingsShowingTime.contains(recording.id))
                    .overlay(alignment: .bottom) { Divider().overlay(StudioPalette.rule).allowsHitTesting(false) }
                    .id("recording-" + recording.id.uuidString)
                    .transition(cellTransition)
            }
        }
    }

    /// The width of the page's leading half when an unfolded hinge splits the wide control row, or nil.
    private var foldedColumnWidth: CGFloat? {
        guard let hingeLine, controlRow.width > 0 else { return nil }
        let width = hingeLine - controlRow.minX - 16
        return width >= 280 && width < controlRow.width ? width : nil
    }

    /// How a grid cell or row comes and goes as the collection changes.
    private var cellTransition: AnyTransition {
        reduceMotion ? .opacity : .scale(scale: 0.92).combined(with: .opacity)
    }

    /// Sleeves fill the row: larger in the wide layout, where the row is long. A wide collection kept to one half
    /// of an unfolded iPhone Duo, beside its player, is too short a row for two large sleeves, so it takes the
    /// smaller ones and keeps a pair rather than one lone jacket. Across an unfolded iPhone Duo the columns are
    /// sized so a gutter runs down the hinge rather than a jacket.
    private func sleeveColumns(wide: Bool) -> [GridItem] {
        guard !typeSize.isAccessibilitySize else { return [GridItem(.flexible())] }
        let large = wide && gridRow.maxX - gridRow.minX >= 2 * 170 + 16
        let minimum: CGFloat = large ? 170 : 135
        let maximum: CGFloat = large ? 240 : 205
        if let columns = MobileFold.hingeColumns(hinge: hingeLine, rowMinX: gridRow.minX, rowMaxX: gridRow.maxX,
                                                  minimum: minimum, maximum: maximum, spacing: 16, hingeGutter: 32) {
            return columns.map { GridItem(.fixed($0.width), spacing: $0.spacing, alignment: .top) }
        }
        return [GridItem(.adaptive(minimum: minimum, maximum: maximum), spacing: 16, alignment: .top)]
    }

    private var emptySearch: some View {
        ContentUnavailableView {
            Label("No matches", systemImage: "magnifyingglass")
        } actions: {
            Button("Clear search") { query = "" }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
        }
    }

    private func recordingRow(_ recording: MobilePersonalRecording, wide: Bool, showsTime: Bool) -> some View {
        let selected = wide ? recording.id == (selectedRecording ?? matchingRecordings.first)?.id : recording.id.uuidString == recordingID
        let url = store.recordingURL(recording)
        let available = !recordingsMissingAudio.contains(recording.id)
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 12) {
                MobileSleevePlayButton(recording: recording, audio: url, cache: store.waveformCacheURL(recording),
                                       waveforms: waveforms, player: player,
                                       enabled: available && studio.active == nil) { error in
                    libraryError = "Playback unavailable. \(error.localizedDescription)"
                }
                Button {
                    searchFocused = false
                    recordingID = selected && !wide ? nil : recording.id.uuidString
                    compactDetail = wide ? Scope.recordings.rawValue : nil
                } label: {
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 4) {
                            Text(recording.title).font(.headline).lineLimit(2)
                            Group {
                                if showsTime {
                                    Text(recording.createdAt, format: .dateTime.month(.abbreviated).day().hour().minute())
                                } else {
                                    Text(recording.createdAt, format: .dateTime.month(.abbreviated).day())
                                }
                            }
                            .font(.caption).foregroundStyle(.secondary)
                        }
                        Spacer(minLength: 6)
                        Text(MobilePreviewControls.timeLabel(recording.duration))
                            .font(.subheadline.monospacedDigit()).foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, minHeight: 66, alignment: .leading)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(selected ? .isSelected : [])
                .accessibilityIdentifier("recording-row-\(recording.id.uuidString)")
            }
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
        // The same inset on every side keeps the sleeve clear of the selection outline.
        .padding(10)
        .background(selected ? StudioPalette.cobalt.opacity(0.12) : .clear, in: RoundedRectangle(cornerRadius: 11))
        .overlay { RoundedRectangle(cornerRadius: 11).strokeBorder(selected ? StudioPalette.ink : .clear).allowsHitTesting(false) }
        .contentShape(.contextMenuPreview, RoundedRectangle(cornerRadius: 11))
        // Inside the menu, so a row whose menu is already open can still be dragged away from it.
        .mobileLibraryDraggable(available ? url : nil, sleeve: 80) {
            RecordSleeve(name: recording.title, tags: [])
        }
        .contextMenu { recordingMenu(recording, url: url, available: available) }
        .padding(.vertical, 3)
    }

    @ViewBuilder private func recordingMenu(_ recording: MobilePersonalRecording, url: URL, available: Bool) -> some View {
        if available {
            if studio.active == nil {
                let playing = player.url == url && player.isPlaying
                Button(playing ? "Pause" : "Play", systemImage: playing ? "pause.fill" : "play.fill") {
                    do { try player.toggle(url) } catch { libraryError = "Playback unavailable. \(error.localizedDescription)" }
                }
                Button("Use as reference", systemImage: "waveform") { useReference(recording) }
                    .disabled(studio.importingAudio)
                Button("Add to Mix", systemImage: "slider.horizontal.3") { addToMix(url) }
            }
            ShareLink(item: url) {
                Label("Share recording", systemImage: "square.and.arrow.up")
            }
        }
        if studio.active == nil && !studio.importingAudio && !deleting {
            Divider()
            Button("Delete recording", systemImage: "trash", role: .destructive) { pendingDeletion = recording }
        }
    }

    /// The same actions the take player offers, without opening it.
    @ViewBuilder private func takeMenu(_ run: RenderMeasurement) -> some View {
        let audio = takesWithAudio.contains(run.id)
        let idle = studio.active == nil
        if idle && run.status != .running {
            if audio && run.status == .complete {
                Button("Reuse brief", systemImage: "arrow.triangle.2.circlepath") { reuse(run) }
            } else {
                Button("Open brief in Compose", systemImage: "pencil") { reuse(run) }
            }
        }
        if idle && audio {
            Button("Add to Mix", systemImage: "slider.horizontal.3") { addToMix(run.audio) }
        }
        if audio {
            Button("Export audio", systemImage: "square.and.arrow.up") { exportTake = run }
        }
        let favored = favorites.contains(run.id)
        Button(favored ? "Remove from favorites" : "Add to favorites", systemImage: favored ? "star.slash" : "star") {
            toggleFavorite(run)
        }
        if run.status == .complete, let intelligence, intelligence.isEligible, intelligence.offersCovers {
            // Opens the take's page with its cover desk, so the new cover develops on the jacket in view.
            Button(run.coverURL == nil ? "Make cover" : "Replace cover", systemImage: "apple.intelligence") {
                intelligence.requestDesk(for: run.id)
                open(run, source: .zero, wide: wideLayout)
            }
        }
        if idle {
            Divider()
            Button("Delete take", systemImage: "trash", role: .destructive) { pendingTakeDeletion = run }
        }
    }

    private func toggleFavorite(_ run: RenderMeasurement) {
        let favorite = !favorites.contains(run.id)
        Task {
            do {
                try await store.setFavorite(run.id, isFavorite: favorite)
                if favorite { favorites.insert(run.id) } else { favorites.remove(run.id) }
                favoriteToggles += 1
            } catch {
                libraryError = "Couldn’t save favorite. \(error.localizedDescription)"
            }
        }
    }

    private func delete(_ take: RenderMeasurement) {
        guard studio.active == nil else {
            libraryError = "Finish or cancel the render before deleting a take."
            return
        }
        if player.url == take.audio { player.stop() }
        // Its desk closes and a cover being drawn for it is dropped, so nothing writes into a deleted take.
        intelligence?.takeWillBeDeleted(take.id)
        Task {
            do {
                try await store.deleteTake(take.id, in: take.folder)
                favorites.remove(take.id)
                studio.acknowledgeResult(take.id)
                if takeID == take.id.uuidString {
                    takeID = nil
                    closeDetail()
                }
            } catch {
                libraryError = "Couldn’t delete take. \(error.localizedDescription)"
            }
            studio.refreshHistory()
        }
    }

    private func delete(_ recording: MobilePersonalRecording) {
        guard !deleting, studio.active == nil, !studio.importingAudio else { return }
        deleting = true
        Task {
            defer { deleting = false }
            do {
                try await MobileRecordingDetail.delete(recording, from: studio, player: player)
                waveforms.forget(store.recordingURL(recording))
                if recordingID == recording.id.uuidString {
                    recordingID = nil
                    closeDetail()
                }
            } catch {
                libraryError = "Couldn’t delete recording. \(error.localizedDescription)"
            }
        }
    }

    /// Recordings whose title and calendar day match another recording's.
    private static func sharingNameAndDay(_ recordings: [MobilePersonalRecording]) -> Set<UUID> {
        let calendar = Calendar.current
        let groups = Dictionary(grouping: recordings) {
            "\($0.title.lowercased())|\(calendar.startOfDay(for: $0.createdAt).timeIntervalSinceReferenceDate)"
        }
        return Set(groups.values.filter { $0.count > 1 }.flatMap { $0.map(\.id) })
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
            sleeveFlight = MobileSleeveFlight(take: run, origin: source, arrival: MobileStudioMotion.layout, fromGrid: true)
        } else {
            sleeveFlight = nil
        }
        fadingIn = nil
        searchFocused = false
        takeID = run.id.uuidString
        compactDetail = Scope.takes.rawValue
        studio.acknowledgeResult(run.id)
    }

    /// Sends the sleeve to the page's jacket once the jacket is laid out on screen. A page still settling in, as
    /// one pushed from the pill, can report its jacket off screen first; the sleeve waits for, or turns towards,
    /// where the jacket comes to rest.
    private func finishSleeveFlight(for run: RenderMeasurement, frame: CGRect) {
        guard let flight = sleeveFlight, flight.id == run.id, !frame.isEmpty, frame.maxX > 0, frame.maxY > 0 else { return }
        if let destination = flight.destination {
            if destination != frame { withAnimation(flight.arrival) { sleeveFlight?.destination = frame } }
            return
        }
        Task { @MainActor in
            await Task.yield()
            guard sleeveFlight?.token == flight.token else { return }
            withAnimation(flight.arrival, completionCriteria: .logicallyComplete) {
                sleeveFlight?.destination = frame
            } completion: {
                if sleeveFlight?.token == flight.token { sleeveFlight = nil }
            }
        }
    }

    private func closeDetail() {
        let returningTake = compactDetail == Scope.takes.rawValue ? selectedTake?.id : nil
        sleeveFlight = nil
        fadingIn = nil
        compactDetail = nil
        if let returningTake {
            Task { @MainActor in
                await Task.yield()
                focusedTake = returningTake
            }
        }
    }

    /// Opens a take asked for from outside Library, such as from the take-ready pill. A sleeve handed over from the
    /// pill flies into the page's jacket as the page fades in; with Reduce Motion the page only fades in.
    private func openRequestedTake() {
        guard let requestedTake, let take = studio.history.first(where: { $0.id == requestedTake }) else { return }
        let opening = sleeveSession?.opening.flatMap { $0.id == requestedTake ? $0 : nil }
        searchFocused = false
        if let opening, !reduceMotion, !typeSize.isAccessibilitySize {
            sleeveFlight = MobileSleeveFlight(take: take, origin: opening.origin, arrival: MobileWorkspace.handoffSpring,
                                              fromGrid: false)
        } else {
            sleeveFlight = nil
        }
        let quiet = opening != nil || reduceMotion
        fadingIn = quiet ? requestedTake : nil
        var transaction = Transaction(animation: nil)
        // The page is pushed in place: the sleeve, or the fade, is the transition.
        transaction.disablesAnimations = quiet
        if quiet && !hasCompactDetail && !wideLayout {
            // The navigation controller pushes in an update of its own, after this transaction, so its slide is held
            // off at the source until the page has appeared, or for a moment at most.
            awaitingPage = true
            UIView.setAnimationsEnabled(false)
            Task { @MainActor in
                try? await Task.sleep(for: .milliseconds(600))
                releasePush()
            }
        }
        withTransaction(transaction) {
            scope = .takes
            takeID = requestedTake.uuidString
            compactDetail = Scope.takes.rawValue
        }
        withAnimation(MobileStudioMotion.quick) { studio.acknowledgeResult(requestedTake) }
        self.requestedTake = nil
    }

    /// Lets UIKit animate again once a quiet push has happened.
    private func releasePush() {
        guard awaitingPage else { return }
        awaitingPage = false
        UIView.setAnimationsEnabled(true)
    }

    private func reload() async {
        let contents = await store.contents()
        guard !Task.isCancelled else { return }
        favorites = contents.favorites
        recordings = contents.recordings
        recordingsMissingAudio = contents.missingAudio
        recordingsShowingTime = Self.sharingNameAndDay(contents.recordings)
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
            importResult = ImportFeedback(succeeded: false)
        case .success(let urls):
            guard !urls.isEmpty, canImport else { return }
            scope = .recordings
            query = ""
            importing = true
            notice = nil
            Task {
                defer { importing = false }
                var failures: [String] = []
                var firstImported: UUID?
                var reused: [String] = []
                for url in urls {
                    do {
                        let result = try await store.importRecordingReusingDuplicates(from: url)
                        if firstImported == nil { firstImported = result.recording.id }
                        if result.reused { reused.append(result.recording.title) }
                    }
                    catch { failures.append("\(url.lastPathComponent): \(error.localizedDescription)") }
                }
                if let firstImported {
                    recordingID = firstImported.uuidString
                    studio.recordingsDidChange()
                }
                if !reused.isEmpty {
                    let message = if urls.count == 1 {
                        "\(reused[0]) is already in your library, so Cantis selected it."
                    } else if reused.count == 1 {
                        "\(reused[0]) was already in your library and wasn’t added again."
                    } else {
                        "\(reused.count) files were already in your library and weren’t added again."
                    }
                    notice = message
                    AccessibilityNotification.Announcement(message).post()
                }
                importResult = ImportFeedback(succeeded: failures.isEmpty)
                if !failures.isEmpty { libraryError = failures.joined(separator: "\n") }
            }
        }
    }
}

extension View {
    /// Offers the audio file to drag targets in the app, such as a Mix lane or a Compose slot, as a sleeve `sleeve`
    /// points square. Views without playable audio stay put.
    @ViewBuilder func mobileLibraryDraggable<Preview: View>(_ url: URL?, sleeve: CGFloat,
                                                            @ViewBuilder preview: @escaping () -> Preview) -> some View {
        if let url {
            modifier(MobileLibraryDrag(url: url, sleeve: sleeve, preview: preview))
        } else {
            self
        }
    }
}

/// A Library sleeve lifted for dragging.
private struct MobileLibraryDrag<Preview: View>: ViewModifier {
    let url: URL
    let sleeve: CGFloat
    let preview: () -> Preview
    /// Counts drags let go on nothing, so the source settles back once for each.
    @State private var settles = 0
    @State private var settled: DragSession.ID?
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func body(content: Content) -> some View {
        content
            .keyframeAnimator(initialValue: 1.0, trigger: settles) { source, scale in
                source.scaleEffect(reduceMotion ? 1 : scale)
            } keyframes: { _ in
                // Set back down: pressed in on the quick curve, then home on the selection spring.
                CubicKeyframe(0.96, duration: 0.11)
                SpringKeyframe(1.0, duration: 0.32, spring: Spring(duration: 0.32, bounce: 0.08))
            }
            .onDrag {
                // Offered to this app only: the file lives in the app's own container, and offered to the system,
                // a sleeve carried to the screen's edge on iPad (where the sidebar rail is) would be taken as a
                // request to open it in a new window, dimming the app mid-drag.
                let provider = NSItemProvider()
                provider.registerObject(url as NSURL, visibility: .ownProcess)
                provider.suggestedName = url.deletingPathExtension().lastPathComponent
                return provider
            } preview: {
                preview().frame(width: sleeve, height: sleeve)
            }
            .onDragSessionUpdated { session in
                // A drag let go on nothing: once the lifted sleeve has faded, the source settles back into place,
                // once per drag. UIKit runs the fade and reports the end only after it, so the settle follows it.
                let operation: DropOperation? = switch session.phase {
                case .ending(let operation), .ended(let operation): operation
                default: nil
                }
                guard let operation, operation == .cancel || operation == .forbidden, settled != session.id else { return }
                settled = session.id
                settles &+= 1
            }
    }
}

/// A grid's horizontal extent. Vertical scrolling leaves it unchanged, so following it costs nothing while scrolling.
private struct MobileGridRow: Equatable {
    var minX: CGFloat = 0
    var maxX: CGFloat = 0

    init() {}

    init(_ frame: CGRect) {
        minX = frame.minX.rounded()
        maxX = frame.maxX.rounded()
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
                    RecordSleeve(name: run.libraryTitle, tags: run.libraryTags, cover: run.coverURL)
                        .opacity(sleeveHidden ? 0 : 1)
                        .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) {
                            sleeveFrame = $0
                        }
                }
                Text(run.libraryTitle)
                    .font(.headline)
                    .lineLimit(typeSize.isAccessibilitySize ? nil : 2)
                HStack(spacing: 6) {
                    Text(MobilePreviewControls.timeLabel(run.takeSeconds))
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
        .hoverEffect(.lift)
        .background(selected ? StudioPalette.cobalt.opacity(0.14) : .clear, in: RoundedRectangle(cornerRadius: 10))
        .overlay {
            RoundedRectangle(cornerRadius: 10).strokeBorder(selected ? StudioPalette.ink.opacity(0.75) : .clear)
                .allowsHitTesting(false)
        }
        .animation(MobileStudioMotion.press, value: selected)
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
