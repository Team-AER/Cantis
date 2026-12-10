import SwiftUI
import UniformTypeIdentifiers

/// What a page can do with a sound: render with it in Compose or in Record, or take one of its recordings into
/// Compose as a reference or into Mix as a lane.
struct MobileSoundActions {
    let useInCompose: (SoundProject) -> Void
    let useInRecord: (SoundProject) -> Void
    let useAsReference: (URL) -> Void
    let addToMix: (URL) -> Void
}

/// Sounds: the musician's personal sounds, tuned on a Mac and synced through their own iCloud.
///
/// A phone shows the shelf and pushes a sound's page. A wide iPad window lays the shelf out as a row of sleeves with
/// the chosen sound's page beneath it, its versions beside its hero, with the gutter on a half-open hinge.
/// With iCloud off, the page opens on what turning it on does.
struct MobileSoundsView: View {
    let shelf: MobileSoundShelf
    let player: MobilePlayer
    let actions: MobileSoundActions
    /// True while the page shows a sheet, dialog or file picker, so workspace shortcuts stand aside.
    @Binding var presenting: Bool
    /// A sound another page asked to open, such as the arrival's.
    @Binding var requested: UUID?

    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var opened: UUID?
    @State private var selected: UUID?
    @State private var importing = false
    @State private var detailPresenting = false
    @State private var arrival: MobileSoundArrival?
    @State private var mastheadHeight: CGFloat = 100
    @State private var visible = false
    /// What went wrong with something asked of this page, shown here.
    @State private var failure: String?

    private var sync: SoundSync { shelf.sync }
    private var compact: Bool { sizeClass != .regular }

    private func usesShelfRow(_ size: CGSize) -> Bool {
        // An iPad in portrait beside the sidebar has about 670 points: room for the row of sleeves and a page below it.
        !compact && size.width >= 600 && !typeSize.isAccessibilitySize
    }

    var body: some View {
        GeometryReader { geometry in
            let wide = usesShelfRow(geometry.size)
            ScrollView {
                VStack(alignment: .leading, spacing: compact ? 18 : 24) {
                    masthead
                    rule
                    content(wide: wide, in: geometry)
                }
                .padding(.top, compact ? 6 : 10)
                .padding(.bottom, 32)
                .padding(.horizontal, compact ? 20 : 28)
                .frame(maxWidth: 1080)
                .frame(maxWidth: .infinity, alignment: .top)
                .animation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout, value: sync.isEnabled)
                .animation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout, value: shelf.sounds.map(\.id))
            }
            .studioScrollEdge("Sounds", revealAfter: mastheadHeight * 0.8)
        }
        .background(StudioPalette.backdrop)
        .navigationTitle("Sounds")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar(.hidden, for: .navigationBar)
        .navigationDestination(item: $opened) { id in
            MobileSoundDetail(shelf: shelf, soundID: id, player: player, actions: actions, columns: false,
                              presenting: $detailPresenting)
        }
        .fileImporter(isPresented: $importing, allowedContentTypes: [MobileSoundsView.versionType]) { result in
            guard case .success(let url) = result else { return }
            Task {
                switch await shelf.importVersion(from: url, into: nil) {
                case .success(let id): if let id { show(id) }
                case .failure(let problem): failure = problem.message
                }
            }
        }
        .soundFailureAlert($failure)
        .onChange(of: importing || detailPresenting || failure != nil, initial: true) { _, value in presenting = value }
        .onAppear { visible = true }
        .onDisappear {
            visible = false
            arrival = nil
        }
        // A version from another device is shown once, as it arrives or when the page next opens.
        .task(id: ArrivalKey(visible: visible, arrivals: sync.arrivals.map(\.id))) { presentArrival() }
        .onChange(of: requested, initial: true) { _, id in
            guard let id else { return }
            requested = nil
            show(id)
        }
        .onChange(of: shelf.sounds.map(\.id)) { _, ids in
            if let opened, !ids.contains(opened) { self.opened = nil }
            if let selected, !ids.contains(selected) { self.selected = nil }
        }
        .sensoryFeedback(.success, trigger: arrival?.id) { _, id in id != nil }
    }

    static let versionType = UTType(filenameExtension: SoundVersionArchive.fileExtension, conformingTo: .data) ?? .data

    private func show(_ id: UUID) {
        if compact { opened = id } else { selected = id }
    }

    // MARK: Masthead

    /// With iCloud off the page is the first visit, whose own picture and buttons stand in for the masthead's.
    private var introducing: Bool { !sync.isEnabled && shelf.sounds.isEmpty }

    private var masthead: some View {
        MobileStudioHeader(lead: "Your", accent: "sounds.") {
            HStack(spacing: 12) {
                if !introducing { MobileSoundCloudMenu(shelf: shelf, importFile: { importing = true }) }
                if !compact && !introducing {
                    Button("Import a sound file…", systemImage: "square.and.arrow.down") { importing = true }
                        .buttonStyle(MobileStudioButtonStyle(.secondary))
                        .labelStyle(.titleOnly)
                        .accessibilityIdentifier("sounds-import")
                }
            }
        } artwork: {
            if !introducing {
                MobileSoundSleeve(name: shelf.sounds.first?.name ?? "Your sounds", out: 0.42, turning: false)
                    .padding(.vertical, 6)
                    .transition(.opacity)
            }
        }
        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { mastheadHeight = $0 }
    }

    private var rule: some View {
        Rectangle().fill(StudioPalette.rule).frame(height: 1 / 2).accessibilityHidden(true)
    }

    // MARK: Content

    @ViewBuilder private func content(wide: Bool, in geometry: GeometryProxy) -> some View {
        if !sync.isEnabled {
            MobileSoundsIntro(shelf: shelf, wide: wide, importFile: { importing = true })
                .transition(.opacity)
            if !shelf.sounds.isEmpty {
                shelfSection(wide: wide, in: geometry)
            }
        } else {
            MobileSoundsStatus(shelf: shelf, importFile: { importing = true })
            if let arrival, shelf.sound(arrival.sound) != nil {
                MobileSoundArrivalCard(arrival: arrival, shelf: shelf, open: { show(arrival.sound) }, compose: {
                    if let project = shelf.sound(arrival.sound) { actions.useInCompose(project) }
                })
                .transition(reduceMotion ? .opacity : .opacity.combined(with: .offset(y: -10)))
            }
            if shelf.sounds.isEmpty {
                if shelf.loaded { empty }
            } else {
                shelfSection(wide: wide, in: geometry)
            }
        }
    }

    @ViewBuilder private func shelfSection(wide: Bool, in geometry: GeometryProxy) -> some View {
        if wide {
            let current = shelf.sound(selected) ?? shelf.sounds.first
            MobileSoundGrid(shelf: shelf, selected: current?.id) { selected = $0 }
            footer
            if let current {
                rule
                MobileSoundDetail(shelf: shelf, soundID: current.id, player: player, actions: actions, columns: true,
                                  presenting: $detailPresenting)
                    .id(current.id)
                    .transition(.opacity)
            }
        } else {
            VStack(spacing: 0) {
                ForEach(shelf.sounds) { sound in
                    MobileSoundRow(shelf: shelf, sound: sound) { opened = sound.id }
                }
            }
            footer
        }
    }

    private var footer: some View {
        let here = shelf.onDevice
        let device = MobileSoundShelf.deviceName
        let stored = here.sounds == 0
            ? "Nothing is on this \(device) yet."
            : "\(here.sounds == 1 ? "1 sound is" : "\(here.sounds) sounds are") on this \(device), using \(StorageMeter.format(here.bytes))."
        return Text("\(stored) Tuning happens in Cantis on a Mac.")
            .font(.footnote)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .contentTransition(.numericText())
    }

    private var empty: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("No sounds yet")
                .font(.system(.title2, design: .serif).italic())
            Text("Tune a sound from your recordings in Cantis on a Mac with iCloud on, and it arrives here. You can also import a version file someone exported for you.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button("Import a sound file…") { importing = true }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .padding(.top, 4)
        }
        .padding(.vertical, 12)
    }

    // MARK: Arrival

    private func presentArrival() {
        guard visible, arrival == nil, let newest = sync.arrivals.last else { return }
        let project = shelf.sound(newest.sound)
        let version = project?.version(newest.id)
        withAnimation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout) {
            arrival = MobileSoundArrival(id: newest.id, sound: newest.sound, soundName: project?.name ?? "",
                                         versionName: version?.name ?? newest.name, number: version?.number ?? 0,
                                         fromMac: version?.origin != .imported, usable: version?.isForUnknownModel != true)
        }
        // Shown once: every arrival waiting now is accounted for by this card and the shelf below it.
        for waiting in sync.arrivals { sync.consumeArrival(waiting.id) }
    }

    private struct ArrivalKey: Equatable {
        let visible: Bool
        let arrivals: [UUID]
    }
}

/// A version from another device, as the shelf announces it.
struct MobileSoundArrival: Equatable, Identifiable {
    let id: UUID
    let sound: UUID
    let soundName: String
    let versionName: String
    let number: Int
    /// Made on a Mac, rather than imported on another iPhone or iPad.
    let fromMac: Bool
    /// Made for a model this build knows, so Compose can render with it.
    var usable = true
}

/// The arrival: the version's record slides out of its jacket as the card appears, once.
struct MobileSoundArrivalCard: View {
    let arrival: MobileSoundArrival
    let shelf: MobileSoundShelf
    let open: () -> Void
    let compose: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var out: CGFloat = 0

    var body: some View {
        let sound = shelf.sound(arrival.sound)
        let name = sound?.name ?? arrival.soundName
        let number = sound?.version(arrival.id)?.number ?? arrival.number
        HStack(spacing: 14) {
            Button(action: open) {
                MobileSoundSleeve(name: name, out: out, turning: out > 0.3, number: number > 0 ? number : nil)
                    .frame(height: 72)
            }
            .buttonStyle(MobileJacketButtonStyle())
            .accessibilityLabel("Open \(name)")
            VStack(alignment: .leading, spacing: 4) {
                Text(arrival.fromMac ? "Arrived from your Mac just now" : "Arrived from iCloud just now")
                    .font(.footnote)
                    .foregroundStyle(StudioPalette.ink)
                Text("\(name), \(arrival.versionName)")
                    .font(.system(.title3, design: .serif).italic())
                    .fixedSize(horizontal: false, vertical: true)
                if arrival.usable {
                    Button("Use it in Compose", action: compose)
                        .font(.subheadline.weight(.semibold))
                        .foregroundStyle(StudioPalette.ink)
                        .buttonStyle(.plain)
                        .frame(minHeight: 44, alignment: .leading)
                        .contentShape(Rectangle())
                        .accessibilityIdentifier("sounds-arrival-compose")
                } else {
                    Text(MobileSoundShelf.unknownModelSentence)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            Spacer(minLength: 0)
        }
        .padding(14)
        .background(Color(red: 16 / 255, green: 22 / 255, blue: 43 / 255), in: .rect(cornerRadius: 16))
        .overlay {
            RoundedRectangle(cornerRadius: 16).strokeBorder(StudioPalette.ink.opacity(0.45)).allowsHitTesting(false)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("sounds-arrival")
        .onAppear {
            if reduceMotion {
                out = 0.5
            } else {
                withAnimation(StudioMotion.recordOut.delay(0.25)) { out = 0.5 }
            }
        }
    }
}
