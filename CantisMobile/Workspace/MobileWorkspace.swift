import SwiftUI

enum MobileSection: String, CaseIterable, Identifiable {
    case compose = "Compose", library = "Library", mix = "Mix", models = "Models"
    var id: Self { self }

    var symbol: String {
        switch self {
        case .compose: "music.note"
        case .library: "square.stack"
        case .mix: "slider.horizontal.3"
        case .models: "cube"
        }
    }

    /// Destinations in the tab bar. Models is reached from the Compose masthead on a phone,
    /// and from the foot of the sidebar when there is room for one.
    static func tabs(wide: Bool) -> [Self] { wide ? allCases : [.compose, .library, .mix] }
}

/// Whether the iPad sidebar shows labels or only icons. Stored, so the choice survives relaunch.
enum MobileSidebarChoice: String {
    case automatic, expanded, collapsed

    /// Below this width Mix needs the room, so the automatic sidebar folds to icons there.
    static let mixCollapseWidth: CGFloat = 1100

    /// `folded` is true while a half-open hinge creases the window. The automatic sidebar then folds to icons
    /// on every page, so each half of the screen holds one column of the page.
    func isCollapsed(in section: MobileSection, width: CGFloat, folded: Bool = false) -> Bool {
        switch self {
        case .collapsed: true
        case .expanded: false
        case .automatic: folded || (section == .mix && width < Self.mixCollapseWidth)
        }
    }

    /// The choice after the musician toggles the sidebar. A wish that matches the automatic rule returns to it,
    /// so expanding over a narrow Mix sticks while collapsing it again restores the automatic behaviour.
    func toggled(in section: MobileSection, width: CGFloat, folded: Bool = false) -> Self {
        let collapse = !isCollapsed(in: section, width: width, folded: folded)
        if collapse == Self.automatic.isCollapsed(in: section, width: width, folded: folded) { return .automatic }
        return collapse ? .collapsed : .expanded
    }
}

/// What Space plays or pauses. Something audible is paused first; otherwise Mix plays the mix and the
/// other destinations resume the loaded take.
enum MobileSpaceTarget: Equatable {
    case take, mix

    static func resolve(inMix: Bool, mixAvailable: Bool, mixPlaying: Bool, takeLoaded: Bool, takePlaying: Bool) -> Self? {
        if takePlaying { return .take }
        if mixPlaying { return .mix }
        if inMix { return mixAvailable ? .mix : nil }
        return takeLoaded ? .take : nil
    }
}

struct MobileWorkspace: View {
    let studio: MobileStudio
    let player: MobilePlayer
    let mix: MobileMixStudio
    let installer: MobilePackInstaller
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var type
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ScaledMetric(relativeTo: .body) private var navigationLabelWidth: CGFloat = 76
    @AppStorage("workspace.sidebar") private var sidebarChoice = MobileSidebarChoice.automatic
    @State private var selection: MobileSection = .compose
    @State private var requestedTake: UUID?
    @State private var sleeveSession = MobileSleeveSession()
    @State private var composeWaveforms = MobileComposeWaveforms()
    @State private var notice: String?
    @State private var isWide = false
    @State private var showingModels = false
    @State private var composePresenting = false
    @State private var mixPresenting = false
    @State private var libraryPresenting = false
    @State private var textEntry = MobileTextEntry()
    @State private var width: CGFloat = 0
    /// The whole window, safe areas included, so the hinge's crease can be placed in it.
    @State private var windowSize = CGSize.zero
    @State private var halfOpen = false
    /// Whether the sidebar is laid out. It follows `isWide` a beat behind, so the sidebar can arrive as a
    /// designed move once the window has its new size, rather than appear with the resize.
    @State private var sidebarPresented = false
    /// The edge a vertical tab bar runs down, as on iPhone Duo's outer screen.
    @State private var tabBarEdge: HorizontalEdge?
    /// The Library destination in the sidebar, in global coordinates, where a finished take's sleeve lands.
    @State private var libraryNavigationFrame = CGRect.zero
    @State private var printedResult: UUID?
    @State private var takeFlight: TakeFlight?
    @State private var hostWindow = MobileHostWindow.Reference()

    private static let collapsedRailWidth: CGFloat = 72
    /// The workspace's one spring: the sidebar arriving, leaving and folding to icons.
    private static let sidebarSpring = Animation.spring(duration: 0.35, bounce: 0.12)
    /// A pressed sleeve settling into the take-ready pill. It travels on to Library with an ease-in, so the
    /// arrival decelerates and the departure accelerates, as one object would.
    private static let handoffSpring = Animation.spring(duration: 0.55, bounce: 0.1)

    /// A finished take's sleeve on its way from the status pill to Library.
    private struct TakeFlight {
        let id: UUID
        let title: String
        let tags: [String]
        let origin: CGRect
        let destination: CGRect
        var landed = false
    }

    private var activity: MobileRenderActivity? {
        studio.active == nil ? nil : MobileRenderActivity(studio.renderProgress, cancelling: studio.cancelling)
    }

    /// Where a half-open hinge creases the window, in global coordinates. Only the sidebar layout follows it;
    /// a phone layout is already one column.
    private var foldLine: CGFloat? { isWide ? MobileFold.foldLine(halfOpen: halfOpen, windowSize: windowSize) : nil }

    private var sidebarCollapsed: Bool {
        sidebarChoice.isCollapsed(in: selection, width: width, folded: foldLine != nil)
    }

    /// The sidebar pushes in from the leading edge as the pages narrow to make room for it. Reduce Motion fades
    /// it in place instead.
    private var sidebarTransition: AnyTransition { reduceMotion ? .opacity : .move(edge: .leading) }

    var body: some View {
        GeometryReader { geometry in
            let wide = sizeClass == .regular && geometry.size.width >= (type.isAccessibilitySize ? 950 : 760)
            let showsSidebar = sidebarPresented
            HStack(spacing: 0) {
                if showsSidebar {
                    sidebar(collapsed: sidebarCollapsed)
                        .transition(sidebarTransition)
                }
                TabView(selection: $selection) {
                    ForEach(MobileSection.tabs(wide: wide)) { section in
                        Tab(section.rawValue, systemImage: section.symbol, value: section) {
                            Group {
                                if section == .library {
                                    pane(section, wide: wide, tabBarHidden: showsSidebar)
                                } else {
                                    NavigationStack { pane(section, wide: wide, tabBarHidden: showsSidebar) }
                                }
                            }
                            .environment(\.horizontalSizeClass, wide ? .regular : .compact)
                        }
                    }
                }
                .tabViewStyle(.tabBarOnly)
                // With Reduce Motion the pages take their new width at once while the sidebar fades.
                .transaction(value: showsSidebar) { if reduceMotion { $0.animation = nil } }
            }
            .environment(\.mobileFoldLine, foldLine)
            // Reduce Motion swaps the rail's width at once and only cross-fades its contents.
            .animation(reduceMotion ? nil : Self.sidebarSpring, value: sidebarCollapsed)
            .overlay(alignment: .topLeading) { flightLayer(in: geometry.frame(in: .global)) }
            .onChange(of: geometry.size.width, initial: true) { _, next in width = next }
            .onChange(of: MobileWindowSize(geometry), initial: true) { _, next in windowSize = next.size }
            .onChange(of: wide, initial: true) { was, wide in
                isWide = wide
                guard was != wide else {
                    sidebarPresented = wide
                    return
                }
                handOffModels(wide: wide)
                hostWindow.afterResize { settleSidebar() }
            }
        }
        .onHalfOpenChange(animation: reduceMotion ? nil : Self.sidebarSpring) { halfOpen = $0 }
        .background { MobileHostWindow(reference: hostWindow) }
        .focusedSceneValue(\.mobileWorkspace, keyboardActions)
        .sheet(isPresented: $showingModels) { modelsSheet }
        .task(id: sleeveSession.handoff?.id) {
            // A sleeve whose pill never laid out, as when the window changes under it, is put down where it is.
            guard let id = sleeveSession.handoff?.id else { return }
            try? await Task.sleep(for: .seconds(2))
            guard !Task.isCancelled, sleeveSession.handoff?.id == id else { return }
            printedResult = id
            sleeveSession.handoff = nil
        }
        .sensoryFeedback(.start, trigger: studio.active?.id) { _, id in id != nil }
        // A take Compose is pressing on screen lands with its own success, when its record goes home.
        .sensoryFeedback(.success, trigger: studio.latestResultID) { _, id in
            id != nil && id != sleeveSession.pressing && studio.history.first { $0.id == id }?.status == .complete
        }
        .environment(sleeveSession)
        .background(StudioPalette.backdrop.ignoresSafeArea())
        .tint(StudioPalette.ink)
        .onChange(of: MobileComposeWaveforms.requests(for: studio.draft, active: selection == .compose), initial: true) { _, requests in
            composeWaveforms.update(requests)
        }
        .onChange(of: selection) { _, _ in
            UIApplication.shared.sendAction(#selector(UIResponder.resignFirstResponder),
                                            to: nil, from: nil, for: nil)
        }
        .onChange(of: activity?.title) { _, title in
            if let title { AccessibilityNotification.Announcement(title).post() }
        }
        .onChange(of: studio.latestResultID) { _, id in
            if let id, let result = studio.history.first(where: { $0.id == id }) {
                let text = result.status == .complete ? "Take ready in Library." : "Render \(result.status.libraryTitle.lowercased())."
                AccessibilityNotification.Announcement(text).post()
            }
        }
        .onOpenURL { url in
            if url.isFileURL { openInMix(url) }
        }
        .alert("Cantis", isPresented: Binding(get: { notice != nil }, set: { if !$0 { notice = nil } })) {
            Button("OK", role: .cancel) { notice = nil }
        } message: { Text(notice ?? "") }
    }

    /// The rail folds to a 72 pt column of icons, with the wordmark reduced to its initial.
    private func sidebar(collapsed: Bool) -> some View {
        GeometryReader { bounds in
            ScrollView {
                VStack(alignment: collapsed ? .center : .leading, spacing: 4) {
                    sidebarToggle(collapsed: collapsed)
                        .padding(.leading, collapsed ? 0 : 2)
                    Group {
                        if collapsed {
                            Text("C")
                                .font(.system(.title, design: .serif, weight: .medium).italic())
                                .accessibilityLabel("Cantis")
                                .transition(.opacity)
                        } else {
                            Text("Cantis")
                                .font(.system(.largeTitle, design: .serif, weight: .medium).italic())
                                .tracking(-1.6)
                                .fixedSize()
                                .padding(.leading, 12)
                                .transition(.opacity)
                        }
                    }
                    .padding(.bottom, collapsed ? 20 : 28)
                    ForEach([MobileSection.compose, .library, .mix]) { section in
                        navigationButton(section, collapsed: collapsed)
                    }
                    Spacer(minLength: 28)
                    Divider().padding(.horizontal, collapsed ? 4 : 10).padding(.bottom, 6)
                    navigationButton(.models, collapsed: collapsed)
                }
                .padding(.horizontal, 12)
                .padding(.top, 10)
                .padding(.bottom, 22)
                .frame(minHeight: bounds.size.height, alignment: .top)
                .animation(.easeInOut(duration: 0.2), value: collapsed)
            }
        }
        .frame(width: collapsed ? Self.collapsedRailWidth
               : type.isAccessibilitySize ? max(218, navigationLabelWidth + 48) : max(168, navigationLabelWidth + 92))
        .background(StudioPalette.panel.ignoresSafeArea())
        .overlay(alignment: .trailing) { Rectangle().fill(StudioPalette.rule).frame(width: 1).ignoresSafeArea() }
    }

    private func sidebarToggle(collapsed: Bool) -> some View {
        Button(action: toggleSidebar) {
            Image(systemName: "sidebar.leading")
                .font(.body)
                .foregroundStyle(.secondary)
                .frame(width: 44, height: 44)
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .contentShape(.hoverEffect, Circle())
        .hoverEffect(.highlight)
        .help(collapsed ? "Expand sidebar (⌘\\)" : "Collapse sidebar (⌘\\)")
        .accessibilityLabel(collapsed ? "Expand sidebar" : "Collapse sidebar")
        .accessibilityIdentifier("workspace-sidebar-toggle")
    }

    private func toggleSidebar() {
        sidebarChoice = sidebarChoice.toggled(in: selection, width: width, folded: foldLine != nil)
    }

    /// Brings the sidebar in or out to match the window. Called once the system has finished resizing the
    /// window, so on iPhone Duo the move plays on the unfolded screen rather than under the system's own
    /// transition, and on iPad it follows a resize across the threshold.
    private func settleSidebar() {
        guard sidebarPresented != isWide else { return }
        withAnimation(reduceMotion ? .easeInOut(duration: 0.25) : Self.sidebarSpring) { sidebarPresented = isWide }
    }

    /// Models is a sidebar destination but a sheet on a phone. Unfolding drops the sheet without its slide, so
    /// the page underneath simply is Models; folding lifts Models into its sheet over Compose once the outer
    /// screen shows, so its slide reads as the page moving aside rather than a new screen.
    private func handOffModels(wide: Bool) {
        if wide, showingModels {
            var quiet = Transaction()
            quiet.disablesAnimations = true
            withTransaction(quiet) { showingModels = false }
            selection = .models
        } else if !wide, selection == .models {
            selection = .compose
            hostWindow.afterResize {
                if !isWide, selection == .compose { showingModels = true }
            }
        }
    }

    private func navigationButton(_ section: MobileSection, collapsed: Bool) -> some View {
        let selected = selection == section
        return Button { selection = section } label: {
            Group {
                if collapsed {
                    Image(systemName: section.symbol)
                        .font(.body.weight(selected ? .semibold : .regular))
                        .foregroundStyle(selected ? StudioPalette.ink : .secondary)
                        .frame(width: 48, height: 48)
                        .background(selected ? StudioPalette.ink.opacity(0.14) : .clear, in: Circle())
                        .help(section.rawValue)
                        .transition(.opacity)
                } else {
                    HStack(spacing: 9) {
                        if !type.isAccessibilitySize {
                            Image(systemName: section.symbol)
                                .frame(width: 22)
                                .foregroundStyle(selected ? StudioPalette.ink : .secondary)
                        }
                        Text(section.rawValue)
                            .font(.body.weight(selected ? .semibold : .regular))
                            .fixedSize(horizontal: true, vertical: true)
                            .layoutPriority(1)
                        Spacer(minLength: 0)
                    }
                    .padding(.horizontal, 12)
                    .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading)
                    .background(selected ? StudioPalette.ink.opacity(0.14) : .clear, in: Capsule())
                    .transition(.opacity)
                }
            }
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .contentShape(.hoverEffect, collapsed ? AnyShape(Circle()) : AnyShape(Capsule()))
        .hoverEffect(.highlight)
        .accessibilityLabel(section.rawValue)
        .accessibilityShowsLargeContentViewer()
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityIdentifier("workspace-nav-\(section.rawValue)")
        .onGeometryChange(for: CGRect.self, of: { $0.frame(in: .global) }) { frame in
            if section == .library { libraryNavigationFrame = frame }
        }
    }

    /// On a phone Models opens over the current page. With a sidebar it is a destination of its own.
    private func openModels() {
        if isWide { selection = .models } else { showingModels = true }
    }

    private var modelsSheet: some View {
        MobileModelsView(studio: studio, installer: installer)
            // A bar, not an inset: once the page scrolls under it, Done must still receive the tap.
            .safeAreaBar(edge: .top, spacing: 0) {
                HStack {
                    Spacer()
                    Button("Done") { showingModels = false }
                        .buttonStyle(MobileStudioButtonStyle(.secondary))
                        .keyboardShortcut(.cancelAction)
                        .accessibilityIdentifier("models-done")
                }
                .padding(.horizontal, 20)
                .padding(.top, 12)
            }
            .environment(\.horizontalSizeClass, .compact)
            .environment(sleeveSession)
            .presentationDragIndicator(.visible)
            .presentationBackground(StudioPalette.backdrop)
            .tint(StudioPalette.ink)
            .preferredColorScheme(.dark)
    }

    /// Hardware keyboard and menu bar actions; `MobileWorkspaceCommands` turns them into shortcuts. Destinations
    /// stand aside while any page or the workspace is presenting, so a sheet cannot be stranded; the Models sheet
    /// alone closes when another destination is chosen. Space and Mix's commands also wait for text entry.
    private var keyboardActions: MobileWorkspaceActions {
        let pagePresenting = composePresenting || mixPresenting || libraryPresenting
        let covered = pagePresenting || notice != nil || showingModels
        let show: @MainActor (MobileSection) -> Void = { section in
            if section == .models {
                openModels()
            } else {
                showingModels = false
                selection = section
            }
        }
        let toggle: @MainActor () -> Void = { toggleSidebar() }
        let playPause: @MainActor () -> Void = { togglePlayback() }
        return MobileWorkspaceActions(section: selection,
                                      show: pagePresenting || notice != nil ? nil : show,
                                      toggleSidebar: isWide ? toggle : nil,
                                      sidebarCollapsed: sidebarCollapsed,
                                      playPause: covered || textEntry.isEditing || spaceTarget == nil ? nil : playPause,
                                      mixCommandsApply: selection == .mix && !covered && !textEntry.isEditing
                                          && studio.active == nil)
    }

    private var spaceTarget: MobileSpaceTarget? {
        MobileSpaceTarget.resolve(inMix: selection == .mix,
                                  mixAvailable: !mix.session.tracks.isEmpty && !mix.busy && studio.active == nil,
                                  mixPlaying: mix.isPlaying, takeLoaded: player.url != nil, takePlaying: player.isPlaying)
    }

    private func togglePlayback() {
        // Sheets opened deeper in a page, such as take details, are not tracked here, but this scene's window knows.
        guard hostWindow.window?.rootViewController?.presentedViewController == nil, let target = spaceTarget else { return }
        switch target {
        case .mix:
            mix.togglePlayback()
        case .take:
            guard let url = player.url else { return }
            do { try player.toggle(url) } catch { notice = error.localizedDescription }
        }
    }

    private func openInMix(_ url: URL) {
        guard studio.active == nil else {
            notice = "Finish or cancel the render before adding audio to a mix."
            return
        }
        player.stop()
        selection = .mix
        mix.add(url)
    }

    /// `tabBarHidden` follows the sidebar rather than the width, so the tab bar and the sidebar trade places
    /// in one move: one fades as the other slides in.
    private func pane(_ section: MobileSection, wide: Bool, tabBarHidden: Bool) -> some View {
        workspace(section)
            .background(StudioPalette.backdrop.ignoresSafeArea())
            .modifier(MobileStatusPlacement(barred: section == .compose) { status(for: section) })
            // Apply this inside the destination so a dismissed keyboard cannot shorten the iPad editor after rotation.
            .ignoresSafeArea(.keyboard, edges: section == .mix || section == .models ? .bottom : [])
            .toolbarVisibility(tabBarHidden ? .hidden : .visible, for: .tabBar)
            .onVerticalTabBarEdgeChange { edge in
                if !wide { tabBarEdge = edge }
            }
    }

    @ViewBuilder private func workspace(_ section: MobileSection) -> some View {
        switch section {
        case .compose:
            MobileComposeView(studio: studio, waveforms: composeWaveforms, presenting: $composePresenting,
                              openModels: openModels)
                .disabled(mix.busy || installer.isInstalling)
                .environment(player)
        case .library:
            MobileLibraryView(studio: studio, player: player, requestedTake: $requestedTake,
                              presenting: $libraryPresenting, compose: { selection = .compose }, reuse: { run in
                studio.reuse(run)
                selection = .compose
            }, useReference: { recording in
                do {
                    try studio.useReference(recording)
                    selection = .compose
                } catch { notice = error.localizedDescription }
            }, addToMix: openInMix)
        case .mix:
            MobileMixView(mix: mix, presenting: $mixPresenting) { url in
                try await studio.useSource(url)
                selection = .compose
            }
            .disabled(studio.active != nil)
        case .models:
            MobileModelsView(studio: studio, installer: installer)
        }
    }

    @ViewBuilder private func status(for section: MobileSection) -> some View {
        if section != .compose, let activity {
            MobileRenderStrip(activity: activity) { selection = .compose }
        } else if section == .compose && (mix.busy || installer.isInstalling) {
            // Compose is disabled while either runs, so this is its only way back to the work in progress.
            Button(mix.busy ? "View mix operation" : "View model installation") {
                if mix.busy { selection = .mix } else { openModels() }
            }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .padding(.vertical, 4)
        } else if let id = studio.latestResultID, !(section == .compose && sleeveSession.pressing == id),
                  let result = studio.history.first(where: { $0.id == id }) {
            // A sleeve handed over from Compose's pressing was printed there, and is drawn in flight until it lands.
            let arriving = sleeveSession.handoff?.id == id
            MobileTakeReadyPill(result: result, printed: printedResult == id || arriving,
                                sleeveHidden: takeFlight?.id == id || arriving,
                                didPrint: { printedResult = id },
                                located: { if arriving { land(id, at: $0) } },
                                open: { openResult(result, sleeve: $0) },
                                dismiss: { studio.acknowledgeResult(id) })
            .transition(.opacity)
        } else if section != .mix && mix.isPlaying {
            MobileStatusPill {
                HStack {
                    Button("Pause mix", systemImage: "pause.fill") { mix.stop() }
                        .labelStyle(.iconOnly).frame(minWidth: 44, minHeight: 44)
                    Button(mix.session.title) { selection = .mix }.lineLimit(1)
                    Spacer(minLength: 0)
                }
            }
        } else if section != .library, let url = player.url, section != .mix || player.isPlaying {
            let title = studio.history.first { $0.audio == url }?.libraryTitle ?? url.deletingPathExtension().lastPathComponent
            MobilePlaybackStrip(title: title, elapsed: player.currentTime, playing: player.isPlaying) {
                do { try player.toggle(url) } catch { notice = error.localizedDescription }
            }
        }
    }

    // MARK: Finished take

    /// Flies the sleeve Compose handed over into the pill's thumbnail, now that the pill has been laid out.
    private func land(_ id: UUID, at frame: CGRect) {
        guard sleeveSession.handoff?.id == id, sleeveSession.handoff?.destination == nil,
              !frame.isEmpty, !frame.isInfinite, !frame.isNull else { return }
        sleeveSession.handoff?.destination = frame
        Task { @MainActor in
            // Let the sleeve show at its origin for a frame before it moves.
            await Task.yield()
            guard sleeveSession.handoff?.id == id else { return }
            withAnimation(Self.handoffSpring, completionCriteria: .logicallyComplete) {
                sleeveSession.handoff?.landed = true
            } completion: {
                guard sleeveSession.handoff?.id == id else { return }
                printedResult = id
                sleeveSession.handoff = nil
            }
        }
    }

    /// A finished take's sleeve flies from the pill to Library before Library opens. Reduce Motion, other
    /// results and an unknown sleeve frame open Library at once.
    private func openResult(_ result: RenderMeasurement, sleeve: CGRect) {
        guard takeFlight == nil, sleeveSession.handoff == nil else { return }
        guard result.status == .complete, !reduceMotion, !sleeve.isEmpty, !sleeve.isInfinite,
              let destination = libraryDestination else {
            openTake(result.id)
            return
        }
        let flight = TakeFlight(id: result.id, title: result.libraryTitle, tags: result.libraryTags,
                                origin: sleeve, destination: destination)
        let departure = selection
        takeFlight = flight
        Task { @MainActor in
            // Let the sleeve appear at the pill before it moves.
            await Task.yield()
            guard takeFlight?.id == flight.id else { return }
            withAnimation(.easeIn(duration: 0.4), completionCriteria: .logicallyComplete) {
                takeFlight?.landed = true
            } completion: {
                takeFlight = nil
                // A destination chosen during the flight, such as with ⌘1, wins over opening the take.
                if selection == departure { openTake(flight.id) }
            }
        }
    }

    private func openTake(_ id: UUID) {
        requestedTake = id
        selection = .library
    }

    /// Where the sleeve lands, in global coordinates: the Library icon in the sidebar, or the Library tab
    /// measured in this scene's tab bar.
    private var libraryDestination: CGRect? {
        let side: CGFloat = 26
        let center: CGPoint
        if isWide {
            let item = libraryNavigationFrame
            guard !item.isEmpty else { return nil }
            center = sidebarCollapsed || type.isAccessibilitySize ? CGPoint(x: item.midX, y: item.midY)
                : CGPoint(x: item.minX + 12 + 11, y: item.midY)
        } else {
            let tabs = MobileSection.tabs(wide: false)
            guard let index = tabs.firstIndex(of: .library),
                  let point = hostWindow.tabCenter(named: MobileSection.library.rawValue, index: index, count: tabs.count,
                                                   verticalEdge: tabBarEdge, topBar: sizeClass == .regular) else { return nil }
            center = point
        }
        return CGRect(x: center.x - side / 2, y: center.y - side / 2, width: side, height: side)
    }

    @ViewBuilder private func flightLayer(in frame: CGRect) -> some View {
        if let handoff = sleeveSession.handoff {
            let rect = handoff.landed ? handoff.destination ?? handoff.origin : handoff.origin
            RecordSleeve(name: handoff.title, tags: handoff.tags)
                .frame(width: rect.width, height: rect.height)
                // The pressing's shadow settles as the sleeve reaches the pill.
                .shadow(color: .black.opacity(handoff.landed ? 0 : 0.48), radius: 2, x: 3, y: 1)
                .position(x: rect.midX - frame.minX, y: rect.midY - frame.minY)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
        if let flight = takeFlight {
            let rect = flight.landed ? flight.destination : flight.origin
            RecordSleeve(name: flight.title, tags: flight.tags)
                .frame(width: rect.width, height: rect.height)
                .opacity(flight.landed ? 0.5 : 1)
                .position(x: rect.midX - frame.minX, y: rect.midY - frame.minY)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
    }
}

/// Holds a page's status pill above the tab bar. On Compose the pill is a bar: the page's scroll edge effect
/// reaches up behind it, so writing that scrolls under the pill softens away instead of being cut by its edge, and
/// the page can scroll its last line clear of it.
private struct MobileStatusPlacement<Status: View>: ViewModifier {
    let barred: Bool
    @ViewBuilder let status: Status

    func body(content: Content) -> some View {
        if barred {
            content
                .scrollEdgeEffectStyle(.soft, for: .bottom)
                .safeAreaBar(edge: .bottom, spacing: 0) { status }
        } else {
            content.safeAreaInset(edge: .bottom, spacing: 0) { status }
        }
    }
}

/// Whether a text field or text view is being edited anywhere in the app, so bare-key shortcuts such as
/// Space stand aside. SwiftUI text fields are backed by UIKit, which announces editing for both kinds. Each
/// editor is tracked on its own, so one field starting before another finishes cannot clear the state.
@MainActor @Observable
final class MobileTextEntry {
    private var editors: Set<ObjectIdentifier> = []
    @ObservationIgnored private var observers: [NSObjectProtocol] = []

    var isEditing: Bool { !editors.isEmpty }

    init() {
        let changes: [(Notification.Name, Bool)] = [
            (UITextField.textDidBeginEditingNotification, true), (UITextField.textDidEndEditingNotification, false),
            (UITextView.textDidBeginEditingNotification, true), (UITextView.textDidEndEditingNotification, false)
        ]
        for (name, editing) in changes {
            observers.append(NotificationCenter.default.addObserver(forName: name, object: nil, queue: .main) { [weak self] note in
                guard let editor = note.object.map({ ObjectIdentifier($0 as AnyObject) }) else { return }
                MainActor.assumeIsolated {
                    if editing { self?.editors.insert(editor) } else { self?.editors.remove(editor) }
                }
            })
        }
    }

    isolated deinit {
        for observer in observers { NotificationCenter.default.removeObserver(observer) }
    }
}

/// A tab button's frame, hashable so a button drawn in two layers is counted once.
private struct MobileTabButtonFrame: Hashable {
    let rect: CGRect

    func hash(into hasher: inout Hasher) {
        hasher.combine(rect.minX)
        hasher.combine(rect.minY)
        hasher.combine(rect.width)
        hasher.combine(rect.height)
    }
}

/// The workspace's whole window, safe areas included, measured from its root geometry.
private struct MobileWindowSize: Equatable {
    let size: CGSize

    init(_ geometry: GeometryProxy) {
        let insets = geometry.safeAreaInsets
        size = CGSize(width: geometry.size.width + insets.leading + insets.trailing,
                      height: geometry.size.height + insets.top + insets.bottom)
    }
}

/// Finds the window that hosts the workspace, so presentation checks and tab measurements use this scene
/// rather than whichever window happens to be key. It also follows UIKit's size transitions, such as folding or
/// unfolding iPhone Duo or resizing an iPad window, so work can wait until the window has its new size on screen.
private struct MobileHostWindow: UIViewControllerRepresentable {
    @MainActor final class Reference {
        weak var window: UIWindow?
        private var transitions = 0
        private var afterTransition: [@MainActor () -> Void] = []

        /// Runs `work` once any size transition in flight has finished, or at once when none is.
        func afterResize(_ work: @escaping @MainActor () -> Void) {
            if transitions > 0 { afterTransition.append(work) } else { work() }
        }

        fileprivate func transitionBegan() { transitions += 1 }

        fileprivate func transitionEnded() {
            transitions = max(0, transitions - 1)
            guard transitions == 0 else { return }
            let work = afterTransition
            afterTransition = []
            work.forEach { $0() }
        }

        /// The centre of the tab at `index` of `count`, in window coordinates. A visible tab bar is measured,
        /// using an item labelled `title` when UIKit happens to expose one, then the bar's buttons, and the item's
        /// share of the bar's long axis when neither is found, since the bar can run down the side of the window
        /// as on iPhone Duo's outer screen. Without a visible bar, as with iPad's floating tab bar, the spot is
        /// estimated from the window: down the `verticalEdge` side when the system reports a vertical bar,
        /// otherwise across the top for `topBar` or the bottom.
        func tabCenter(named title: String, index: Int, count: Int, verticalEdge: HorizontalEdge?,
                       topBar: Bool) -> CGPoint? {
            guard let window else { return nil }
            let share = (CGFloat(index) + 0.5) / CGFloat(max(count, 1))
            if let bar = Self.first(UITabBar.self, in: window), !bar.isHidden, bar.window != nil, !bar.bounds.isEmpty {
                if let item = Self.views(in: bar).first(where: { $0.accessibilityLabel == title && !$0.bounds.isEmpty }) {
                    let frame = item.convert(item.bounds, to: window)
                    return CGPoint(x: frame.midX, y: frame.midY)
                }
                let frame = bar.convert(bar.bounds, to: window)
                let vertical = frame.height > frame.width
                // The bar reserves its whole edge, but its buttons float in a smaller platter over it, anchored
                // to one end. Read them where they sit, in order along the bar.
                let buttons = Self.buttons(in: window, within: frame)
                    .sorted { vertical ? $0.midY < $1.midY : $0.midX < $1.midX }
                if buttons.count == count, buttons.indices.contains(index) {
                    return CGPoint(x: buttons[index].midX, y: buttons[index].midY)
                }
                return vertical
                    ? CGPoint(x: frame.midX, y: frame.minY + frame.height * share)
                    : CGPoint(x: frame.minX + frame.width * share, y: frame.midY)
            }
            let bounds = window.bounds
            let insets = window.safeAreaInsets
            if let verticalEdge {
                // A vertical bar sits in the side inset, its items stacked about 50 pt apart above the bottom edge.
                let side = verticalEdge == .leading ? insets.left : insets.right
                let x = verticalEdge == .leading ? bounds.minX + side / 2 : bounds.maxX - side / 2
                let last = bounds.maxY - max(insets.bottom, 20) - 26
                return CGPoint(x: x, y: last - CGFloat(count - 1 - index) * 50)
            }
            // Tab items are roughly 90 pt wide and centred as a group.
            let x = bounds.midX + (share - 0.5) * min(bounds.width, CGFloat(count) * 90)
            return CGPoint(x: x, y: topBar ? insets.top + 28 : bounds.maxY - max(insets.bottom, 20) - 22)
        }

        /// The distinct frames of small controls centred inside `area`, in window coordinates.
        private static func buttons(in window: UIWindow, within area: CGRect) -> [CGRect] {
            var frames = Set<MobileTabButtonFrame>()
            for view in views(in: window) where view is UIControl && !view.isHidden && view.alpha > 0.01 {
                let rect = view.convert(view.bounds, to: window).integral
                guard rect.width <= 120, rect.height <= 120, area.contains(CGPoint(x: rect.midX, y: rect.midY)) else { continue }
                frames.insert(MobileTabButtonFrame(rect: rect))
            }
            return frames.map(\.rect)
        }

        private static func first<View: UIView>(_ type: View.Type, in root: UIView) -> View? {
            views(in: root).lazy.compactMap { $0 as? View }.first
        }

        private static func views(in root: UIView) -> [UIView] {
            root.subviews.flatMap { [$0] + views(in: $0) }
        }
    }

    let reference: Reference

    func makeUIViewController(context: Context) -> Observer {
        Observer(reference: reference)
    }

    func updateUIViewController(_ controller: Observer, context: Context) {}

    final class Observer: UIViewController {
        private let reference: Reference

        init(reference: Reference) {
            self.reference = reference
            super.init(nibName: nil, bundle: nil)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }

        override func loadView() {
            view = HostView(reference: reference)
        }

        override func viewWillTransition(to size: CGSize, with coordinator: any UIViewControllerTransitionCoordinator) {
            super.viewWillTransition(to: size, with: coordinator)
            reference.transitionBegan()
            coordinator.animate(alongsideTransition: nil) { [reference] _ in reference.transitionEnded() }
        }
    }

    final class HostView: UIView {
        private let reference: Reference

        init(reference: Reference) {
            self.reference = reference
            super.init(frame: .zero)
            isUserInteractionEnabled = false
            isAccessibilityElement = false
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { fatalError("init(coder:) is not supported") }

        override func didMoveToWindow() {
            super.didMoveToWindow()
            reference.window = window
        }
    }
}
