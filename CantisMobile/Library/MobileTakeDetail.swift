import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

struct MobileTakeDetail: View {
    let run: RenderMeasurement
    let studio: MobileStudio
    let player: MobilePlayer
    let store: MobileLibraryStore
    @Binding var favorites: Set<UUID>
    let wide: Bool
    let focusTitle: Bool
    let sleeveInFlight: Bool
    /// The page arrives by fading in, while a sleeve flies into its jacket or under Reduce Motion.
    var fadesIn = false
    var appeared: () -> Void = {}
    let onSleeveFrame: (CGRect) -> Void
    let reuse: () -> Void
    let addToMix: () -> Void

    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.mobileHingeLine) private var hingeLine
    @Environment(MobileIntelligence.self) private var intelligence: MobileIntelligence?
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.undoManager) private var undoManager
    @AccessibilityFocusState private var titleFocused: Bool
    @ScaledMetric(relativeTo: .title) private var compactTitle = 34.0
    @ScaledMetric(relativeTo: .largeTitle) private var regularTitle = 46.0
    @ScaledMetric(relativeTo: .title2) private var longTitle = 28.0
    @State private var savingFavorite = false
    @State private var favoriteError: String?
    @State private var showingDetails = false
    @State private var showingExport = false
    @State private var favoriteSaves = 0
    @State private var arrived = false
    /// Whether the page faded in when it first appeared. A page already on screen when asked to fade stays put.
    @State private var enteredFading: Bool?
    /// The page's frame in global coordinates, to find where an unfolded hinge crosses it.
    @State private var pageFrame = CGRect.zero
    /// The candidate chosen in the cover desk's crate, kept by `MobileIntelligence` so a fold or a size change
    /// that rebuilds this page keeps it.
    private var coverSelection: CoverArtist.Candidate.ID? {
        get { intelligence?.coverSelection }
        nonmutating set { intelligence?.coverSelection = newValue }
    }
    private var coverSelectionBinding: Binding<CoverArtist.Candidate.ID?> {
        Binding(get: { coverSelection }, set: { coverSelection = $0 })
    }
    @State private var choosingPhoto = false
    @State private var choosingFile = false
    @State private var photo: PhotosPickerItem?
    @State private var coverError: String?
    @State private var coversMade = 0
    /// The desk sheet's content height, which its first detent fits so Use cover is always in reach.
    @State private var deskSheetHeight: CGFloat = 460
    @State private var deskSheetWidth: CGFloat = 350

    /// Where an unfolded iPhone Duo's hinge splits the page, as the leading half's width, or nil when no hinge
    /// crosses it with room for a half on either side. Split, the page reads as a spread: the jacket and its
    /// record on one side, the take's words, player and actions on the other, so the crease runs between them.
    private var hingeSplit: CGFloat? {
        guard !typeSize.isAccessibilitySize, let hingeLine, pageFrame.width > 0 else { return nil }
        let leading = hingeLine - pageFrame.minX
        guard leading >= 240, pageFrame.maxX - hingeLine >= 300 else { return nil }
        return leading
    }

    private var isFavorite: Bool { favorites.contains(run.id) }
    private var playbackEnabled: Bool { studio.active == nil }

    private var hasPlayableAudio: Bool {
        MobileLibraryStore.hasFile(at: run.audio)
    }

    var body: some View {
        Group {
            if let split = hingeSplit {
                HStack(spacing: 0) {
                    // The jacket's half holds its cover desk too, under it, so the crease runs between the
                    // sleeve's work and the take's words.
                    ScrollView {
                        jacketBlock(wide: false, room: split - 48)
                            .padding(.horizontal, 24)
                            .padding(.vertical, 28)
                            .frame(minHeight: pageFrame.height, alignment: .center)
                    }
                    .scrollBounceBehavior(.basedOnSize)
                    .frame(width: split)
                    // With the desk open the crate stays with the jacket, and the far half becomes its inspector:
                    // the crease runs between the covers and the musician's steering.
                    if deskOpen {
                        coverInspector
                            .padding(24)
                            .transition(reduceMotion ? .opacity : .opacity.combined(with: .offset(x: 18)))
                    } else {
                        details(jacket: false, wide: false)
                            .transition(.opacity)
                    }
                }
                .animation(reduceMotion ? nil : MobileStudioMotion.layout, value: deskOpen)
            } else {
                details(jacket: true, wide: wide)
            }
        }
        .onGeometryChange(for: CGRect.self) { $0.frame(in: .global) } action: { pageFrame = $0 }
        .opacity((enteredFading ?? fadesIn) && !arrived ? 0 : 1)
        .background(StudioPalette.backdrop)
        .onAppear {
            appeared()
            enteredFading = fadesIn
            guard fadesIn else { return }
            withAnimation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout) { arrived = true }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("take-player")
        .task {
            if reduceMotion && focusTitle {
                await Task.yield()
                titleFocused = true
            }
        }
        .alert("Couldn’t save favorite", isPresented: Binding(
            get: { favoriteError != nil }, set: { if !$0 { favoriteError = nil } }
        )) {
            Button("OK", role: .cancel) { favoriteError = nil }
        } message: {
            Text(favoriteError ?? "")
        }
        .sensoryFeedback(.impact(weight: .light), trigger: favoriteSaves)
        .sheet(isPresented: $showingExport) {
            NavigationStack { MobileAudioExportView(url: run.audio, title: run.libraryTitle) }
        }
        .sheet(isPresented: $showingDetails) {
            NavigationStack { detailSheet }
        }
        .sheet(isPresented: deskSheetBinding) { deskSheet }
        .photosPicker(isPresented: $choosingPhoto, selection: $photo, matching: .images)
        .fileImporter(isPresented: $choosingFile, allowedContentTypes: [.image]) { result in
            if case .success(let url) = result { adoptFile(url) }
        }
        .onChange(of: photo) { _, item in
            guard let item else { return }
            photo = nil
            Task { await adoptPhoto(item) }
        }
        .task(id: intelligence?.deskRequest) {
            guard let intelligence, intelligence.deskRequest == run.id else { return }
            #if DEBUG
            if let path = MobileIntelligence.Debug.autoCoverTreat {
                intelligence.deskRequest = nil
                try? await Task.sleep(for: .milliseconds(450))
                if let image = TakeCoverFile.load(URL(filePath: path), maxPixelSize: TakeCoverFile.maximumSide) {
                    await treat(image)
                    Task { await automateCover() }
                } else {
                    MobileIntelligence.Debug.report("cover treat", "couldn't read \(path)")
                }
                return
            }
            #endif
            guard offersCover else {
                intelligence.deskRequest = nil
                return
            }
            // Library's context menu opens the page first; the desk follows once the page has arrived.
            try? await Task.sleep(for: .milliseconds(450))
            guard !Task.isCancelled, intelligence.deskRequest == run.id else {
                // The page went, or another take took its place: the request is stale.
                if intelligence.deskRequest == run.id { intelligence.deskRequest = nil }
                return
            }
            openDesk()
            #if DEBUG
            Task { await automateCover() }
            #endif
        }
        .alert("Couldn’t change the cover", isPresented: Binding(
            get: { coverError != nil }, set: { if !$0 { coverError = nil } }
        )) {
            Button("OK", role: .cancel) { coverError = nil }
        } message: {
            Text(coverError ?? "")
        }
        .sensoryFeedback(.success, trigger: coversMade)
        .sensoryFeedback(.selection, trigger: coverSelection) { old, new in old != nil && new != nil }
        // A desk whose page has gone for good (popped, or another take chosen) closes; a fold or a resize that
        // rebuilds the page keeps it.
        .onAppear { intelligence?.takePageAppeared(run.id) }
        .onDisappear { intelligence?.takePageDisappeared(run.id) }
    }

    // MARK: Cover

    private var deskOpen: Bool { intelligence?.deskTake == run.id }

    /// Apple Intelligence can make this take a cover here.
    private var offersCover: Bool {
        guard let intelligence, intelligence.isEligible else { return false }
        return intelligence.offersCovers && run.status == .complete
    }

    /// A phone, or a closed iPhone Duo: the crate rises in a sheet over the page's foot with the guidance under it,
    /// the jacket in view above. Wider pages keep the desk on the page.
    /// Image Playground is never shown in a sheet: on its route the desk stays on the page, under the jacket.
    private var deskAsSheet: Bool { sizeClass != .regular && hingeSplit == nil && !drawsInPlayground }

    private var deskSheetBinding: Binding<Bool> {
        Binding(get: { deskOpen && deskAsSheet }, set: { if !$0 && deskOpen { closeDesk() } })
    }

    /// Apple Intelligence is drawing this take's cover, on its desk or because it was just made.
    private var coverWorking: Bool {
        guard let intelligence else { return false }
        return (deskOpen && intelligence.artist.isWorking)
            || (intelligence.pressTake == run.id && intelligence.pressArtist.isWorking)
    }

    /// The jacket with its cover actions under it, or, with the desk open on the page, the crate and the
    /// musician's guidance laid out for the width:
    /// - 880 pt and more (iPad, Library giving the page its whole width): jacket, crate and an inspector column of
    ///   guidance side by side.
    /// - 560 pt and more: the crate under the jacket, the inspector beside them.
    /// - An open iPhone Duo: the crate under the jacket in this half; the inspector takes the other.
    /// - Narrower: the crate under the jacket and the guidance under the crate.
    private func jacketBlock(wide: Bool, room: CGFloat) -> some View {
        let open = deskOpen && !deskAsSheet
        let columns = open && hingeSplit == nil && room >= 560 && !typeSize.isAccessibilitySize
        let three = columns && room >= 880
        let arrive: AnyTransition = reduceMotion ? .opacity : .opacity.combined(with: .offset(y: 14))
        return HStack(alignment: .top, spacing: 22) {
            VStack(alignment: .leading, spacing: 14) {
                HStack(alignment: .center, spacing: 22) {
                    jacket(wide: wide)
                        .frame(width: three ? 300 : nil)
                    if three {
                        coverCrate.frame(height: crateHeight(300))
                            .transition(reduceMotion ? .opacity : .opacity.combined(with: .offset(x: 24)))
                    }
                }
                if open && !three {
                    if !columns && hingeSplit == nil, let artist = intelligence?.artist {
                        MobileCoverHeader(artist: artist, close: closeDesk).transition(arrive)
                    }
                    coverCrate.frame(height: crateHeight(columns || hingeSplit != nil ? 250 : 270)).transition(arrive)
                    if !columns && hingeSplit == nil, let artist = intelligence?.artist {
                        MobileCoverGuidance(artist: artist, selection: coverSelection, arrangement: .row, use: use)
                            .transition(arrive)
                    }
                } else if !open && run.status == .complete {
                    coverActions.transition(.opacity)
                    drawnCoverSuggestion
                }
            }
            if columns {
                coverInspector
                    .frame(width: three ? 260 : 236)
                    .transition(reduceMotion ? .opacity : .opacity.combined(with: .offset(x: 30)))
            }
        }
        .animation(reduceMotion ? nil : MobileStudioMotion.layout, value: open)
        .animation(reduceMotion ? nil : MobileStudioMotion.layout, value: three)
    }

    /// A quiet offer on a new take that got a studio print while it rendered, because Image Playground can't draw
    /// unattended here: it says so, and opens the desk with Image Playground in it.
    @ViewBuilder private var drawnCoverSuggestion: some View {
        if let intelligence, intelligence.suggestsDrawnCover(run.id) {
            VStack(alignment: .leading, spacing: 8) {
                Text("Printed while it rendered. Image Playground can draw this take a cover with you.")
                    .font(.system(.footnote, design: .serif).italic())
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 12) {
                    Button(action: openDesk) {
                        Label("Make an Apple Intelligence cover", systemImage: "apple.intelligence")
                    }
                    .buttonStyle(MobileIntelligenceChipStyle(emphasis: true))
                    .accessibilityIdentifier("cover-drawn-suggestion")
                    Button("Not now") { intelligence.dismissDrawnCoverSuggestion(run.id) }
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .frame(minHeight: 44)
                }
            }
            .transition(.opacity)
        }
    }

    private var coverActions: some View {
        MobileCoverActions(offersIntelligence: offersCover, cover: run.coverURL, title: run.libraryTitle,
                           make: openDesk, choosePhoto: { choosingPhoto = true }, chooseFile: { choosingFile = true },
                           remove: removeCover)
    }

    @ViewBuilder private var coverCrate: some View {
        if let intelligence {
            MobileCoverCrate(artist: intelligence.artist, selection: coverSelectionBinding, use: use, cancel: closeDesk)
        }
    }

    /// Image Playground stands in the crate's place: it needs more height than a fan of sleeves.
    private var drawsInPlayground: Bool { intelligence?.artist.route == .playground }

    /// The crate's height on the page, or Image Playground's where it stands in the crate's place, with room for the
    /// one-line note under the caption when there is one.
    private func crateHeight(_ sleeves: CGFloat) -> CGFloat {
        (drawsInPlayground ? max(sleeves, 460) : sleeves) + noteRoom
    }

    private var noteRoom: CGFloat {
        guard let artist = intelligence?.artist else { return 0 }
        return artist.note != nil || artist.state == .inPlayground ? 34 : 0
    }

    /// The musician's steering in an inspector-style column, headed by the desk's title and Close.
    @ViewBuilder private var coverInspector: some View {
        if let intelligence {
            MobileCoverInspector {
                VStack(alignment: .leading, spacing: 14) {
                    MobileCoverHeader(artist: intelligence.artist, close: closeDesk)
                    MobileCoverGuidance(artist: intelligence.artist, selection: coverSelection, arrangement: .column,
                                        use: use)
                }
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("cover-inspector")
        }
    }

    /// iPhone and a closed Duo: the crate on top and the guidance below, in a sheet at half height so the jacket
    /// stays in view above it; it can be pulled up for more room.
    private var deskSheet: some View {
        ScrollView {
            if let intelligence {
                VStack(alignment: .leading, spacing: 12) {
                    MobileCoverHeader(artist: intelligence.artist, close: closeDesk)
                    coverCrate.frame(height: sheetCrateHeight + noteRoom)
                    MobileCoverGuidance(artist: intelligence.artist, selection: coverSelection, arrangement: .row,
                                        use: use)
                }
                .padding(.horizontal, 20)
                .padding(.top, 14)
                .padding(.bottom, 20)
                .onGeometryChange(for: CGSize.self) { $0.size } action: {
                    deskSheetHeight = $0.height
                    deskSheetWidth = $0.width - 40
                }
            }
        }
        .scrollBounceBehavior(.basedOnSize)
        // The first detent fits the crate and its guidance, so the jacket stays in view above and Use cover is in
        // reach on a short screen such as a closed iPhone Duo's.
        .presentationDetents(typeSize.isAccessibilitySize ? [.large] : [.height(deskSheetHeight + 8), .large])
        .presentationDragIndicator(.visible)
        // The studio's panel, a step up from the page, so the sheet's edge reads against the page beneath.
        .presentationBackground(StudioPalette.panel)
        .presentationBackgroundInteraction(.enabled(upThrough: .height(deskSheetHeight + 8)))
        .presentationContentInteraction(.scrolls)
        .tint(StudioPalette.ink)
        .preferredColorScheme(.dark)
        .sensoryFeedback(.selection, trigger: coverSelection) { old, new in old != nil && new != nil }
    }

    /// Just tall enough for four sleeves fanned across the sheet's width, with room for the chosen one's lift, so the
    /// sheet's first detent stays low and the jacket stays in view.
    private var sheetCrateHeight: CGFloat {
        let side = deskSheetWidth / (1 + 0.6 * CGFloat(CoverArtist.candidateCount - 1)) * 0.94
        return min(max(side * 1.42, 150), 230)
    }

    private func openDesk() {
        guard let intelligence else { return }
        // Under Reduce Motion the page takes its new layout at once rather than travelling into it.
        withAnimation(reduceMotion ? nil : MobileStudioMotion.layout) {
            intelligence.openDesk(for: run)
        }
    }

    private func closeDesk() {
        withAnimation(reduceMotion ? nil : MobileStudioMotion.layout) {
            intelligence?.closeDesk()
        }
    }

    private func adoptPhoto(_ item: PhotosPickerItem) async {
        do {
            guard let data = try await item.loadTransferable(type: Data.self),
                  let image = await Task.detached(priority: .userInitiated, operation: { Self.image(from: data).map(ImageBox.init) }).value?.image
            else {
                coverError = "Cantis couldn’t read that photo."
                return
            }
            await treat(image)
        } catch {
            coverError = error.localizedDescription
        }
    }

    private func adoptFile(_ url: URL) {
        Task {
            // Decoded off the main thread, while the security-scoped grant lasts.
            let image = await Task.detached(priority: .userInitiated) { () -> ImageBox? in
                let scoped = url.startAccessingSecurityScopedResource()
                defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                return TakeCoverFile.load(url, maxPixelSize: TakeCoverFile.maximumSide).map(ImageBox.init)
            }.value?.image
            guard let image else {
                coverError = "Cantis couldn’t read that image."
                return
            }
            await treat(image)
        }
    }

    private struct ImageBox: @unchecked Sendable { let image: CGImage }

    /// Opens the desk with the musician's own image: the crate shows it as chosen, then pressed in a few of the
    /// studio's inks, and the plain one is chosen until they pick a treatment.
    private func treat(_ image: CGImage) async {
        guard let intelligence else { return }
        // Let Photos or Files finish sliding away before the desk arrives.
        try? await Task.sleep(for: .milliseconds(reduceMotion ? 150 : 420))
        // The image as chosen arrives with the desk, chosen before the crate is there to choose it.
        withAnimation(reduceMotion ? nil : MobileStudioMotion.layout) {
            intelligence.presentDesk(for: run, chosen: image)
        }
    }

    nonisolated private static func image(from data: Data) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: TakeCoverFile.maximumSide,
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }

    private func use(_ candidate: CoverArtist.Candidate) {
        use(candidate.image, actionName: candidate.source == .chosen ? "Choose Cover" : "Use Cover")
    }

    /// Closes the desk, and once the crate (or its sheet) has gone the jacket develops into the cover, as one change
    /// on the scene's undo history.
    private func use(_ image: CGImage, actionName: String = "Use Cover") {
        guard let intelligence else { return }
        let fromSheet = deskSheetBinding.wrappedValue
        closeDesk()
        Task {
            // The crate drops away, or the sheet slides down, before the develop plays on the jacket in full view.
            try? await Task.sleep(for: .milliseconds(reduceMotion ? (fromSheet ? 350 : 0) : (fromSheet ? 480 : 140)))
            do {
                try await intelligence.setCover(image, for: run.id, actionName: actionName, undoManager: undoManager)
                coversMade += 1
            } catch {
                coverError = error.localizedDescription
            }
        }
    }

    /// Returns the take to its print. Undo (shake, ⌘Z) brings the cover back, so it asks nothing first.
    private func removeCover() {
        do {
            try intelligence?.setCover(data: nil, for: run.id, actionName: "Remove Cover", undoManager: undoManager)
        } catch {
            coverError = error.localizedDescription
        }
    }

    #if DEBUG
    /// `--ui-auto-cover-use <n>` and `--ui-auto-cover-remove` (see `MobileIntelligence.Debug`).
    private func automateCover() async {
        typealias Debug = MobileIntelligence.Debug
        guard let intelligence, Debug.once("cover-desk") else { return }
        let artist = intelligence.artist
        func finished(_ name: String) async {
            try? await Task.sleep(for: .milliseconds(300))
            while artist.isWorking { try? await Task.sleep(for: .milliseconds(100)) }
            let spec = artist.spec.map { "\($0.motif.rawValue)/\($0.composition.rawValue)/\($0.palette.rawValue)/\($0.texture.rawValue)/\($0.mood.rawValue)" } ?? "none"
            Debug.report(name, "state=\(artist.state) candidates=\(artist.candidates.count) sources=\(artist.candidates.map { "\($0.source)" }) spec=\(spec) caption=\"\(artist.spec?.caption ?? "")\"")
        }
        await finished("cover finished")
        if let steered = Debug.autoCoverSteer(artist.steering) {
            try? await Task.sleep(for: .seconds(1.6))
            artist.steer(steered)
            await finished("cover steered")
        }
        if let words = Debug.autoCoverNudge {
            try? await Task.sleep(for: .seconds(1.6))
            var guidance = artist.steering
            guidance.nudge = words
            artist.steer(guidance)
            await finished("cover nudged")
        }
        if Debug.autoCoverRemix, let chosen = artist.candidates.first(where: { $0.id == coverSelection }) ?? artist.candidates.first {
            try? await Task.sleep(for: .seconds(1.6))
            if artist.candidates.count > 1 { coverSelection = artist.candidates[1].id }
            try? await Task.sleep(for: .seconds(1.0))
            artist.remix(candidate: artist.candidates.first { $0.id == coverSelection } ?? chosen)
            await finished("cover remixed")
        }
        guard let wanted = Debug.autoCoverUse, !artist.candidates.isEmpty else { return }
        let candidate = artist.candidates[min(max(wanted, 0), artist.candidates.count - 1)]
        try? await Task.sleep(for: .seconds(1.4))
        coverSelection = candidate.id
        try? await Task.sleep(for: .seconds(1.2))
        use(candidate)
        try? await Task.sleep(for: .seconds(0.8))
        Debug.report("cover used", studio.history.first { $0.id == run.id }?.coverFileName ?? "none")
        guard Debug.autoCoverRemove else { return }
        try? await Task.sleep(for: .seconds(4))
        removeCover()
        Debug.report("cover removed", studio.history.first { $0.id == run.id }?.coverFileName ?? "none")
        try? await Task.sleep(for: .seconds(3.2))
        undoManager?.undo()
        Debug.report("cover removal undone", studio.history.first { $0.id == run.id }?.coverFileName ?? "none")
    }
    #endif

    private func jacket(wide: Bool) -> some View {
        ListeningJacket(name: run.libraryTitle, tags: run.libraryTags, wide: wide,
                        hidden: sleeveInFlight, cover: run.coverURL, working: coverWorking, onFrame: onSleeveFrame)
    }

    private func details(jacket showsJacket: Bool, wide: Bool) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 23) {
                title(jacket: showsJacket, wide: wide)
                if hasPlayableAudio {
                    MobilePreviewControls(player: player, url: run.audio, nominalDuration: Double(run.preset.rawValue),
                                          playbackEnabled: playbackEnabled)
                }
                if run.status != .complete || !hasPlayableAudio {
                    Label(recoveryMessage, systemImage: run.status == .complete ? "exclamationmark.circle" : run.status.librarySymbol)
                        .foregroundStyle(.secondary)
                }
                actions
            }
            // Beside the jacket, across the hinge, the words start a gutter's width from the crease.
            .padding(.leading, showsJacket ? (wide ? 28 : 20) : 24)
            .padding(.trailing, wide ? 28 : 20)
            .padding(.top, wide || !showsJacket ? 28 : 10)
            .padding(.bottom, 24)
        }
    }

    private func title(jacket showsJacket: Bool, wide: Bool) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            if showsJacket && !typeSize.isAccessibilitySize {
                jacketBlock(wide: wide, room: pageFrame.width - (wide ? 56 : 40))
            } else if showsJacket && deskOpen && !deskSheetBinding.wrappedValue, let artist = intelligence?.artist {
                // At accessibility sizes the page has no jacket; the desk's crate shows the covers.
                VStack(alignment: .leading, spacing: 12) {
                    MobileCoverHeader(artist: artist, close: closeDesk)
                    coverCrate.frame(height: crateHeight(300))
                    MobileCoverGuidance(artist: artist, selection: coverSelection, arrangement: .row, use: use)
                }
            }
            HStack {
                Text(run.started, format: .dateTime.month(.wide).day().year())
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                Spacer()
                Button(isFavorite ? "Remove from favorites" : "Add to favorites",
                       systemImage: isFavorite ? "star.fill" : "star", action: saveFavorite)
                    .labelStyle(.iconOnly)
                    .foregroundStyle(isFavorite ? StudioPalette.pink : StudioPalette.ink)
                    .frame(minWidth: 44, minHeight: 44)
                    .disabled(savingFavorite)
            }
            Text(run.libraryTitle)
                .font(.system(size: run.libraryTitle.count > 52 ? longTitle : (wide ? regularTitle : compactTitle), weight: .semibold, design: .serif).italic())
                .lineLimit(typeSize.isAccessibilitySize ? nil : 4)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
                .accessibilityIdentifier("take-player-title")
                .accessibilityFocused($titleFocused)
        }
    }

    private var recoveryMessage: String {
        switch run.status {
        case .running: "Your take is being generated."
        case .complete: "The audio file is missing. You can make another take from this brief."
        case .failed: playbackEnabled ? "This take couldn’t finish. Open the brief to edit it or try again." : "This take couldn’t finish. The brief is saved."
        case .cancelled: "You cancelled this take. The brief is saved."
        case .interrupted: "Generation stopped before the take finished. The brief is saved."
        }
    }

    private var actions: some View {
        VStack(alignment: .leading, spacing: 8) {
            if playbackEnabled && run.status != .running && (!hasPlayableAudio || run.status != .complete) {
                Button("Open brief in Compose", systemImage: "pencil", action: reuse)
                    .buttonStyle(MobileStudioButtonStyle(.primary))
            }
            if playbackEnabled && hasPlayableAudio {
                Button("Add to Mix", systemImage: "slider.horizontal.3", action: addToMix)
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
            }
            VStack(spacing: 0) {
                if typeSize.isAccessibilitySize && run.status == .complete && !deskOpen {
                    // The page has no jacket at accessibility sizes, so its cover actions are rows here.
                    if offersCover {
                        MobileLibraryAction(run.coverURL == nil ? "Make cover" : "Replace cover",
                                            systemImage: "apple.intelligence", action: openDesk)
                        Divider().overlay(StudioPalette.rule)
                    }
                    MobileLibraryAction("Choose cover from Photos", systemImage: "photo.on.rectangle") { choosingPhoto = true }
                    Divider().overlay(StudioPalette.rule)
                    MobileLibraryAction("Choose cover from Files", systemImage: "folder") { choosingFile = true }
                    Divider().overlay(StudioPalette.rule)
                    if let cover = run.coverURL {
                        ShareLink(item: cover) {
                            HStack(spacing: 13) {
                                Image(systemName: "square.and.arrow.up")
                                    .font(.body.weight(.medium))
                                    .frame(width: 24)
                                    .accessibilityHidden(true)
                                Text("Share cover")
                                Spacer(minLength: 7)
                            }
                            .padding(.vertical, 11)
                            .frame(minHeight: 48)
                            .contentShape(.rect)
                        }
                        .foregroundStyle(.white)
                        Divider().overlay(StudioPalette.rule)
                    }
                    if run.coverURL != nil {
                        MobileLibraryAction("Remove cover", systemImage: "rectangle.badge.xmark", action: removeCover)
                        Divider().overlay(StudioPalette.rule)
                    }
                }
                if playbackEnabled && hasPlayableAudio && run.status == .complete {
                    MobileLibraryAction("Reuse brief", systemImage: "arrow.triangle.2.circlepath", action: reuse)
                    Divider().overlay(StudioPalette.rule)
                }
                if hasPlayableAudio {
                    MobileLibraryAction("Export audio", systemImage: "square.and.arrow.up") { showingExport = true }
                    Divider().overlay(StudioPalette.rule)
                }
                MobileLibraryAction("Take details", systemImage: "info.circle") { showingDetails = true }
            }
        }
    }

    private var detailSheet: some View {
        Form {
            Section {
                Label(run.status.libraryTitle, systemImage: run.status.librarySymbol)
                Text(run.started, format: .dateTime.year().month(.abbreviated).day().hour().minute())
                    .foregroundStyle(.secondary)
                LabeledContent("Length", value: "\(run.preset.rawValue) seconds")
                Button(isFavorite ? "Remove from favorites" : "Add to favorites",
                       systemImage: isFavorite ? "star.fill" : "star", action: saveFavorite)
                    .disabled(savingFavorite)
            }

            Section("Brief") {
                if !run.prompt.isEmpty { Text(run.prompt).textSelection(.enabled) }
                if let tags = run.composition?.tags, !tags.isEmpty {
                    LabeledContent("Style", value: tags.joined(separator: ", "))
                }
                LabeledContent("Seed", value: run.seed.formatted(.number.grouping(.never)))
            }
            if !run.lyrics.isEmpty {
                Section("Lyrics") { Text(run.lyrics).textSelection(.enabled) }
            }

        }
        .scrollContentBackground(.hidden)
        .background(StudioPalette.backdrop)
        .navigationTitle("Take details")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar {
            ToolbarItem(placement: .topBarTrailing) {
                Button("Done") { showingDetails = false }
            }
        }

    }

    private func saveFavorite() {
        let favorite = !isFavorite
        savingFavorite = true
        Task {
            defer { savingFavorite = false }
            do {
                try await store.setFavorite(run.id, isFavorite: favorite)
                if favorite { favorites.insert(run.id) } else { favorites.remove(run.id) }
                favoriteSaves += 1
            } catch {
                favoriteError = error.localizedDescription
            }
        }
    }
}

extension RenderMeasurement {
    var libraryTitle: String {
        let brief = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        if !brief.isEmpty { return brief }
        return composition?.tags.first ?? "Untitled take"
    }

    var libraryTags: [String] { composition?.tags ?? [] }
}

struct MobileLibraryAction: View {
    let title: String
    let systemImage: String
    let action: () -> Void

    @Environment(\.isEnabled) private var enabled

    init(_ title: String, systemImage: String, action: @escaping () -> Void) {
        self.title = title
        self.systemImage = systemImage
        self.action = action
    }

    var body: some View {
        Button(action: action) {
            HStack(spacing: 13) {
                Image(systemName: systemImage)
                    .font(.body.weight(.medium))
                    .frame(width: 24)
                    .accessibilityHidden(true)
                Text(title)
                Spacer(minLength: 7)
                Image(systemName: "chevron.right")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
            }
            .padding(.vertical, 11)
            .frame(minHeight: 48)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .opacity(enabled ? 1 : 0.45)
    }
}

extension RenderMeasurement.Status {
    var libraryTitle: String {
        switch self {
        case .running: "Generating"
        case .complete: "Complete"
        case .cancelled: "Cancelled"
        case .failed: "Failed"
        case .interrupted: "Interrupted"
        }
    }

    var librarySymbol: String {
        switch self {
        case .running: "hourglass"
        case .complete: "checkmark.circle"
        case .cancelled: "xmark.circle"
        case .failed: "exclamationmark.circle"
        case .interrupted: "pause.circle"
        }
    }
}


/// A take's sleeve with its record out beside it. While a sleeve flies in to take its place the jacket is empty;
/// once it lands the record slides out of it, as it slid home on the pressing.
struct ListeningJacket: View {
    let name: String
    let tags: [String]
    let wide: Bool
    var hidden = false
    /// A recording's own waveform, printed on the jacket in place of the fan print, as its row in Library shows it.
    var peaks: [Float]? = nil
    /// The take's generated cover, which the jacket shows in place of its print and develops into when it changes.
    var cover: URL? = nil
    /// Apple Intelligence is drawing the jacket's cover: a slow light crosses it.
    var working = false
    /// The sleeve's frame in global coordinates.
    var onFrame: (CGRect) -> Void = { _ in }

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var out: Bool
    @State private var sleeveFrame = CGRect.zero

    init(name: String, tags: [String], wide: Bool, hidden: Bool = false, peaks: [Float]? = nil, cover: URL? = nil,
         working: Bool = false, onFrame: @escaping (CGRect) -> Void = { _ in }) {
        self.name = name
        self.tags = tags
        self.wide = wide
        self.hidden = hidden
        self.peaks = peaks
        self.cover = cover
        self.working = working
        self.onFrame = onFrame
        _out = State(initialValue: !hidden)
    }

    var body: some View {
        GeometryReader { geometry in
            let side = min(geometry.size.width / 1.70, geometry.size.height - 12)
            let center = CGPoint(x: geometry.size.width / 2, y: geometry.size.height / 2)
            let sleeveX = center.x - side * 0.29
            ZStack(alignment: .topLeading) {
                PressedVinyl()
                    .frame(width: side * 0.96, height: side * 0.96)
                    .position(x: out ? center.x + side * 0.31 : sleeveX + side * 0.02, y: center.y)
                    .opacity(hidden ? 0 : 1)
                Group {
                    if let peaks, !peaks.isEmpty {
                        MobileSleeveWaveform(peaks: peaks, progress: nil, cornerRadius: side * 0.055)
                    } else {
                        RecordSleeve(name: name, tags: tags, cover: cover)
                    }
                }
                    .frame(width: side, height: side)
                    .overlay {
                        if working {
                            MobileJacketGlint(cornerRadius: side * 0.055).transition(.opacity)
                        }
                    }
                    .animation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.settle, value: working)
                    .shadow(color: .black.opacity(0.48), radius: 2, x: 3, y: 1)
                    .opacity(hidden ? 0 : 1)
                    .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { frame in
                        sleeveFrame = frame
                        onFrame(frame)
                    }
                    .position(x: sleeveX, y: center.y)
            }
        }
        .frame(height: wide ? 242 : 216)
        .onChange(of: hidden) { _, hidden in
            if hidden {
                out = false
                // A sleeve sent to a jacket already on screen needs to know where it is.
                if !sleeveFrame.isEmpty { onFrame(sleeveFrame) }
            } else {
                withAnimation(reduceMotion ? nil : StudioMotion.recordOut) { out = true }
            }
        }
        .accessibilityHidden(true)
    }
}
