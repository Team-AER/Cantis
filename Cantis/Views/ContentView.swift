import AppKit
import PhotosUI
import SwiftData
import SwiftUI

struct ContentView: View {
    let soundLibrary: SoundLibraryStore
    @Environment(SidebarViewModel.self) private var sidebarViewModel
    @Environment(MusicEditorViewModel.self) private var editor
    @Environment(PlayerViewModel.self) private var player
    @Environment(SettingsViewModel.self) private var settings
    @Environment(HistoryViewModel.self) private var historyViewModel
    @Environment(GenerationViewModel.self) private var generationViewModel
    @Environment(NativeInferenceEngine.self) private var engine
    @Environment(\.modelContext) private var modelContext
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.openSettings) private var openSettings
    @Environment(RecordingLibraryViewModel.self) private var recordings
    @Environment(RecordRoomViewModel.self) private var recordRoom
    @Environment(StudioIntelligence.self) private var intelligence
    @Environment(\.undoManager) private var undoManager
    /// The take an image of the musician's own is being chosen for, and the photo picked for it.
    @State private var imageTarget: GeneratedTrack?
    @State private var photo: PhotosPickerItem?
    @AppStorage("studio.pianoWelcomeSeen") private var pianoWelcomeSeen = false
    @State private var didBootstrap = false
    @State private var showLowRAMWarning = false

    @State private var windowWidth: CGFloat = 1280
    @State private var playerPanelWidth: CGFloat? = nil
    @State private var dragStartWidth: CGFloat = 0
    @State private var showModelSetup = false
    #if DEBUG
    @State private var demoModelSheet: DiTVariant?
    #endif
    private let minPanelWidth: CGFloat = 280
    private let playerDividerWidth: CGFloat = 12
    /// Below this width the player docks as a strip under the page instead of beside it.
    private let playerStripBreakpoint: CGFloat = 900
    private let playerStripHeight: CGFloat = 232

    private static let lowRAMWarningDismissedKey = "warning.lowRAMDismissed"

    @State private var mixDraft: MixGenerationDraft?
    @State private var editorImportError: String?

    var body: some View {
        @Bindable var engine = engine
        mainContent
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { windowWidth = $0 }
        .handlesExternalEvents(preferring: ["*"], allowing: ["*"])
        .onOpenURL { url in
            guard url.isFileURL else { return }
            engine.isOnboarding = false
            sidebarViewModel.selectedSection = .musicEditor
            editor.addAudio(url)
        }
        .preferredColorScheme(.dark)
        .sheet(isPresented: $engine.isOnboarding, onDismiss: {
            pianoWelcomeSeen = true
            presentLowMemoryWarningIfNeeded()
        }) {
            // Sheets don't shrink with their window, so leave a margin either side.
            SetupView(width: windowWidth - 40)
        }
        .sheet(item: $mixDraft) { request in
            MixGenerationSheet(request: request, editor: editor) { track, instrument in
                historyViewModel.refresh(context: modelContext)
                if request.isRedraw, let source = request.source,
                   let path = track.audioFilePath, let url = FileUtilities.resolveAudioPath(path) {
                    editor.addRedraw(url, sourceID: source.id, in: request.mixID, instrument: instrument)
                } else {
                    addToMix(track, at: request.source?.offset ?? 0)
                }
                mixDraft = nil
            }
        }
        .alert("Couldn’t add this track", isPresented: Binding(
            get: { editorImportError != nil },
            set: { if !$0 { editorImportError = nil } }
        )) {
            Button("OK") { editorImportError = nil }
        } message: { Text(editorImportError ?? "") }
        .sheet(isPresented: $showModelSetup) {
            ModelDownloadSheet(variant: settings.ditVariant, customModel: engine.activeCustomModel)
        }
        #if DEBUG
        .sheet(item: $demoModelSheet) { ModelDownloadSheet(variant: $0) }
        #endif
        .task(id: generationViewModel.state) {
            guard generationViewModel.state == .completed else { return }
            try? await Task.sleep(for: .seconds(3))
            if !Task.isCancelled { generationViewModel.state = .idle }
        }
        .onChange(of: settings.ditVariant) { _, _ in
            generationViewModel.applySamplingDefaults(from: settings)
            recordRoom.draft.applySamplingDefaults(from: settings)
        }
        // A cover for each new take is made alongside its render, in Compose and in Record.
        .onChange(of: generationViewModel.state) { _, _ in
            intelligence.followRender(of: generationViewModel, settings: settings, in: modelContext)
        }
        .onChange(of: recordRoom.draft.state) { _, _ in
            intelligence.followRender(of: recordRoom.draft, settings: settings, in: modelContext)
        }
        // Record plays its take on its own page; Library lists it.
        .onChange(of: recordRoom.draft.lastTrack?.id) { _, _ in historyViewModel.refresh(context: modelContext) }
        .task {
            // What Apple Intelligence can do here, checked again whenever the musician comes back to Cantis, as
            // after turning it on in System Settings.
            await intelligence.refresh()
            for await _ in NotificationCenter.default.notifications(named: NSApplication.didBecomeActiveNotification) {
                await intelligence.refresh()
            }
        }
        // While Apple Intelligence is still downloading or readying Image Playground, its status is checked again
        // now and then, so the menus and Settings catch up without the musician leaving Cantis.
        .task(id: intelligence.awaitsReadiness) { await intelligence.followReadiness() }
        // An image of the musician's own for a take's cover, from Finder or Photos.
        .onChange(of: intelligence.imageRequest?.id) { _, _ in
            if let request = intelligence.imageRequest { imageTarget = request.track }
        }
        .fileImporter(isPresented: imagePicker(.files), allowedContentTypes: [.image]) { result in
            guard case .success(let url) = result else { return }
            let scoped = url.startAccessingSecurityScopedResource()
            defer { if scoped { url.stopAccessingSecurityScopedResource() } }
            place(TakeCoverFile.load(url, maxPixelSize: 2048), on: imageTarget)
        }
        .photosPicker(isPresented: imagePicker(.photos), selection: $photo, matching: .images)
        .task(id: photo) {
            guard let photo else { return }
            // The take the photo was picked for, held through the load, which can take a while for an iCloud photo:
            // asking for another take's image meanwhile doesn't move it.
            let target = imageTarget
            let data = try? await photo.loadTransferable(type: Data.self)
            self.photo = nil
            place(data.flatMap { TakeCoverFile.image(from: $0, maxPixelSize: 2048) }, on: target)
        }
        .task(id: generationViewModel.lastTrack?.id) {
            guard let take = generationViewModel.lastTrack else { return }
            historyViewModel.refresh(context: modelContext)
            // On Compose the pressing finishes first: the record comes home and the print completes, then the take
            // opens in the player as the pressing returns to its resting size.
            if sidebarViewModel.selectedSection == .generate, !reduceMotion {
                try? await Task.sleep(for: StudioPressing.handoff)
                guard !Task.isCancelled else { return }
                // A cover made with the render finishes developing on the pressing before the take moves on.
                let developing = intelligence.developRemaining(for: take)
                if developing > .zero { try? await Task.sleep(for: developing) }
                guard !Task.isCancelled else { return }
            }
            let section = sidebarViewModel.selectedSection
            if (section == .generate || section == .audioToAudio), !take.isDeleted, take.modelContext != nil,
               !player.hasActivePlayback, !editor.hasPlaybackSession, player.exportingTrack == nil {
                historyViewModel.selectedTrack = take
            }
        }
        .onChange(of: historyViewModel.selectedTrack?.id) { _, id in
            // A cover session belongs to the take on the player's stage.
            if let session = intelligence.session, session.take != id { intelligence.cancelCover() }
            guard id != nil else {
                if let loaded = player.loadedTrack, loaded.isDeleted || loaded.modelContext == nil { player.stop() }
                return
            }
            withAnimation(reduceMotion ? nil : StudioMotion.layout) { sidebarViewModel.showPlayer = true }
        }
        #if DEBUG
        .task {
            await DemoDriver.drive(draft: generationViewModel, sidebar: sidebarViewModel, history: historyViewModel,
                                   recordings: recordings, record: recordRoom, editor: editor, settings: settings, intelligence: intelligence,
                                   context: modelContext, openSettings: openSettings)
            if DemoDriver.opensWelcome { engine.isOnboarding = true }
            if let variant = DemoDriver.modelSheet { demoModelSheet = variant }
            await DemoMouse.run(.init(sidebar: sidebarViewModel, history: historyViewModel, recordings: recordings,
                                      editor: editor, player: player, draft: generationViewModel))
        }
        #endif
        .task {
            guard !didBootstrap else { return }
            didBootstrap = true
            #if DEBUG
            // The render check only needs the engine to find its isolated model.
            if CantisApp.isRenderCheck { return await engine.checkStatus() }
            #endif
            // Debug UI inspection never downloads weights or loads the engine, and never reconciles
            // the real Generated folder against its temporary track library.
            guard !CantisApp.usesTemporaryStorage else { return }

            let presetService = PresetService(context: modelContext)
            try? presetService.retireSeededStarters()
            try? await HistoryService(context: modelContext).reconcileOrphans()
            historyViewModel.refresh(context: modelContext)

            await engine.checkStatus()
            if !pianoWelcomeSeen, sidebarViewModel.selectedSection != .musicEditor {
                engine.isOnboarding = true
            } else if !engine.isOnboarding {
                presentLowMemoryWarningIfNeeded()
            }
        }
        .alert("Low memory device", isPresented: $showLowRAMWarning) {
            Button("OK") {
                UserDefaults.standard.set(true, forKey: Self.lowRAMWarningDismissedKey)
            }
        } message: {
            Text(
                "Cantis works best on Macs with 32 GB or more RAM. On this machine generation may swap heavily or fail under load. “Use less memory” is on by default. You can change it in Settings."
            )
        }
    }

    private func imagePicker(_ source: TakeImageRequest.Source) -> Binding<Bool> {
        Binding(get: { intelligence.imageRequest?.source == source }, set: { shown in
            if !shown, intelligence.imageRequest?.source == source { intelligence.imageRequest = nil }
        })
    }

    /// Offers a chosen image for the take it was chosen for, plain and in the press's treatment.
    private func place(_ image: CGImage?, on target: GeneratedTrack?) {
        guard let image, let take = target, !take.isDeleted, take.modelContext != nil else { return }
        if imageTarget === take { imageTarget = nil }
        if historyViewModel.selectedTrack?.id != take.id { historyViewModel.selectedTrack = take }
        intelligence.present(image, on: take, in: modelContext, undoManager: undoManager)
    }

    private func presentLowMemoryWarningIfNeeded() {
        guard !CantisApp.usesTemporaryStorage, AppConstants.isUnderspecMachine,
              !UserDefaults.standard.bool(forKey: Self.lowRAMWarningDismissedKey) else { return }
        showLowRAMWarning = true
    }

    @ViewBuilder
    private func playerPanel(docked: Bool) -> some View {
        if let selectedTrack = historyViewModel.selectedTrack {
            PlayerView(track: selectedTrack, docked: docked) { addToMix($0) }
        } else {
            ArrangementStageView(docked: docked)
        }
    }

    private func addToMix(_ track: GeneratedTrack, at offset: Double = 0) {
        guard let path = track.audioFilePath, let url = FileUtilities.resolveAudioPath(path) else {
            editorImportError = "The audio file for this history item is missing."
            return
        }
        sidebarViewModel.selectedSection = .musicEditor
        editor.addAudio(url, name: track.title, offset: offset)
    }

    /// Opens Library's recordings with `id` chosen.
    private func showRecordingInLibrary(_ id: UUID) {
        historyViewModel.collection = .recordings
        recordings.selectedID = id
        sidebarViewModel.selectedSection = .history
    }

    private func resolvedPlayerWidth(totalWidth: CGFloat) -> CGFloat {
        let target = playerPanelWidth ?? (totalWidth * 0.42)
        return min(maximumPlayerWidth(totalWidth), max(minPanelWidth, target))
    }

    /// Image Playground is drawing a cover in the player's stage. Its content needs at least
    /// `ImagePlaygroundSurface.macSize`, more than the player's column has in an ordinary window, so the
    /// player opens across the workspace while it draws (the page steps aside in place, in the same window) and
    /// settles back once the cover is on.
    private var drawsInPlayground: Bool {
        intelligence.session?.phase == .choosing && intelligence.artist.route == .playground
    }

    private func maximumPlayerWidth(_ totalWidth: CGFloat) -> CGFloat {
        max(minPanelWidth, totalWidth - 420 - playerDividerWidth)
    }

    private func resizeDivider(totalWidth: CGFloat) -> some View {
        ZStack {
            Rectangle()
                .fill(Color(nsColor: .separatorColor))
                .frame(width: 1)
            Color.clear
                .frame(width: playerDividerWidth)
                .contentShape(Rectangle())
                .onHover { inside in
                    if inside { NSCursor.resizeLeftRight.push() } else { NSCursor.pop() }
                }
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .onChanged { value in
                            if playerPanelWidth == nil || value.translation.width == 0 {
                                dragStartWidth = resolvedPlayerWidth(totalWidth: totalWidth)
                            }
                            let proposed = dragStartWidth - value.translation.width
                            let maxWidth = maximumPlayerWidth(totalWidth)
                            playerPanelWidth = max(minPanelWidth, min(maxWidth, proposed))
                        }
                        .onEnded { _ in dragStartWidth = playerPanelWidth ?? 0 }
                )
        }
        .frame(width: playerDividerWidth)
        .focusable()
        .onKeyPress(.leftArrow) { resizePlayer(by: 20, totalWidth: totalWidth) }
        .onKeyPress(.rightArrow) { resizePlayer(by: -20, totalWidth: totalWidth) }
        .accessibilityRepresentation {
            Slider(value: Binding(get: { resolvedPlayerWidth(totalWidth: totalWidth) }, set: { playerPanelWidth = $0 }),
                   in: minPanelWidth...max(minPanelWidth + 1, maximumPlayerWidth(totalWidth)), step: 20)
                .accessibilityLabel("Player width")
                .accessibilityValue("\(Int(resolvedPlayerWidth(totalWidth: totalWidth))) points")
        }
        .help("Resize player · Use the left and right arrow keys")
    }

    private func resizePlayer(by amount: CGFloat, totalWidth: CGFloat) -> KeyPress.Result {
        let width = resolvedPlayerWidth(totalWidth: totalWidth) + amount
        playerPanelWidth = min(maximumPlayerWidth(totalWidth), max(minPanelWidth, width))
        return .handled
    }

    private var mainContent: some View {
        WorkspaceActivityHost(openModelSetup: { showModelSetup = true }) {
            // Below the toolbar, so the Debug mouse driver's window-activation allowance stays out of it.
            workspace.studioDemoMouseWindow()
        }
        .background(StudioPalette.backdrop)
        .toolbarBackgroundVisibility(.hidden, for: .windowToolbar)
        .overlay(alignment: .top) {
            Rectangle().fill(.ultraThinMaterial)
                .mask {
                    LinearGradient(stops: [
                        .init(color: .black.opacity(0.76), location: 0),
                        .init(color: .black.opacity(0.36), location: 0.44),
                        .init(color: .clear, location: 1)
                    ], startPoint: .top, endPoint: .bottom)
                }
                .frame(height: 72)
                .ignoresSafeArea(.container, edges: .top)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
        .safeAreaInset(edge: .bottom, spacing: 0) {
            HStack(spacing: 4) {
                Text("Flash model by").foregroundStyle(.secondary)
                Link("ACE Music", destination: FlashCheckpoint.website)
                    .foregroundStyle(.primary)
            }
            .font(.callout)
            .padding(.horizontal, 18)
            .padding(.vertical, 5)
            .frame(maxWidth: .infinity, alignment: .trailing)
            .background(StudioPalette.backdrop)
        }
        .navigationTitle(AppConstants.appName)
        .onChange(of: generationViewModel.mode, initial: true) { _, mode in
            if sidebarViewModel.selectedSection == .audioToAudio || sidebarViewModel.selectedSection == .generate {
                sidebarViewModel.selectedSection = mode.requiresSourceAudio || mode.requiresReferAudio ? .audioToAudio : .generate
            }
        }
    }

    /// The page on screen. Compose's two starting points share one page.
    private var page: SidebarSection { (sidebarViewModel.selectedSection ?? .generate).destination }

    private var workspace: some View {
        GeometryReader { proxy in
            let docked = proxy.size.width < playerStripBreakpoint
            let layout = docked ? AnyLayout(VStackLayout(spacing: 0)) : AnyLayout(HStackLayout(spacing: 0))
            layout {
                // While Image Playground draws, the page steps out of the layout altogether: framed to nothing it
                // would still be measured, and the Library masthead's width breakpoint flips back and forth.
                if !drawing {
                    // Pages cross-fade on the toolbar capsule's curve, so the page arrives with its tab. The ZStack
                    // holds both pages during the fade: an animation set on the identified view itself never runs
                    // its transition.
                    ZStack {
                        Group {
                            switch sidebarViewModel.selectedSection ?? .generate {
                            case .generate, .audioToAudio:
                                GenerationView(action: StudioAction(draft: generationViewModel, engine: engine, settings: settings)) { showModelSetup = true }
                            case .record:
                                RecordRoomView(room: recordRoom, showSetup: { showModelSetup = true },
                                               addToMix: { addToMix($0) }, showInLibrary: showRecordingInLibrary)
                            case .history:
                                HistoryBrowserView()
                            case .musicEditor:
                                MusicEditorView(model: editor) { source, redraw in
                                    mixDraft = MixGenerationDraft(mixID: editor.session.id, source: source, redraw: redraw,
                                                                  engine: engine, settings: settings)
                                }
                            case .soundLibrary:
                                SoundLibraryView(store: soundLibrary)
                            }
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .id(page)
                        .transition(.opacity)
                    }
                    .animation(reduceMotion ? nil : StudioMotion.quick, value: page)
                    .transition(.opacity)
                }

                if sidebarViewModel.showPlayer && (sidebarViewModel.selectedSection?.offersPlayer ?? true) {
                    if drawing {
                        EmptyView()
                    } else if docked {
                        Rectangle()
                            .fill(Color(nsColor: .separatorColor))
                            .frame(height: 1)
                            .accessibilityHidden(true)
                    } else {
                        resizeDivider(totalWidth: proxy.size.width)
                    }
                    // One call site keeps the player's state when the window crosses the breakpoint.
                    playerPanel(docked: docked)
                        .frame(width: docked || drawing ? nil : resolvedPlayerWidth(totalWidth: proxy.size.width),
                               height: docked && !drawing ? playerStripHeight : nil)
                        .frame(maxWidth: drawing ? .infinity : nil, maxHeight: drawing ? .infinity : nil)
                        .transition(.move(edge: docked ? .bottom : .trailing).combined(with: .opacity))
                }
            }
            .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: drawing)
        }
    }

    private var drawing: Bool {
        sidebarViewModel.showPlayer && (sidebarViewModel.selectedSection?.offersPlayer ?? true) && drawsInPlayground
    }
}
