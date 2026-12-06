import SwiftUI

/// A take page's cover desk, made of pieces each form factor places for itself:
///
/// - `MobileCoverCrate`: the candidates rising out of a crate and developing onto their sleeves as Cantis's press
///   prints them, with Apple Intelligence's caption for the sleeve beneath (`CoverCandidatePicker`).
/// - `MobileCoverGuidance`: the musician's steering (mood, the studio's inks, motif, finish and "More like…"), then
///   Try again, Remix and Use cover. As a `.column` it is an inspector beside the crate (iPad, an open iPhone Duo's
///   second half); as a `.row` it sits under the crate on the take page (iPhone, a closed Duo).
///
/// The desk is never a sheet or a pop-up: it opens on the take page, in the same window, on every form factor.
///
/// Where Image Playground draws by hand, it stands inline in the crate's place (`ImagePlaygroundSurface` inside
/// `CoverCandidatePicker`), seeded from the take; its Done develops the drawing onto the jacket. An image the musician chooses from Photos or Files comes to the same desk, plain and pressed
/// in a few inks.
enum MobileCoverDesk {}

/// The crate and its caption.
struct MobileCoverCrate: View {
    let artist: CoverArtist
    @Binding var selection: CoverArtist.Candidate.ID?
    let use: (CoverArtist.Candidate) -> Void
    /// Image Playground's Cancel closes the desk.
    var cancel: () -> Void = {}
    /// A problem to tell the musician about, such as Image Playground's drawing that couldn't be read.
    var problem: (String) -> Void = { _ in }

    var body: some View {
        CoverCandidatePicker(artist: artist, selection: $selection, showsControls: false, onUse: use, onCancel: cancel,
                             onProblem: problem)
            .accessibilityIdentifier("cover-crate")
    }
}

/// The cover desk's header: its serif title, Stop while Apple Intelligence works, and Close.
struct MobileCoverHeader: View {
    let artist: CoverArtist
    let close: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        HStack(alignment: .firstTextBaseline) {
            Text("Cover")
                .font(.system(.title3, design: .serif).italic())
                .accessibilityAddTraits(.isHeader)
            Spacer(minLength: 8)
            if artist.isWorking {
                Button("Stop", systemImage: "stop.fill") { artist.cancel() }
                    .buttonStyle(MobileIntelligenceChipStyle(emphasis: false))
                    .accessibilityIdentifier("cover-stop")
                    .transition(.opacity)
            }
            Button("Close cover", systemImage: "xmark", action: close)
                .labelStyle(.iconOnly)
                .font(.footnote.weight(.semibold))
                .foregroundStyle(.secondary)
                .frame(width: 44, height: 44)
                .contentShape(Circle())
                .accessibilityIdentifier("cover-close")
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: artist.isWorking)
    }
}

/// How the musician steers the covers, and the way out with one.
///
/// Apple Intelligence's art direction prefills the chips: mood, the studio's inks, motif and finish. A chip the
/// musician sets wins over it and presses the set again at once; "More like…" asks Apple Intelligence to direct again.
/// One facet shows at a time under a facet bar whose cobalt rule slides to it, and a dot marks the facets the musician
/// has set. As a `.column` (an inspector) the chips wrap to its width and the actions sit at its foot; as a `.row` (under
/// the crate on a phone) the chips scroll sideways so the desk stays short enough to keep the jacket in view. With an image of the
/// musician's own in the crate there's nothing to steer: a line says what the treatments are.
struct MobileCoverGuidance: View {
    enum Arrangement { case column, row }

    enum Facet: String, CaseIterable, Identifiable {
        case mood, inks, motif, finish
        var id: String { rawValue }

        /// Mood; in Debug builds `--ui-cover-facet <mood|inks|motif|finish>` opens another, for captures.
        static var first: Facet {
            #if DEBUG
            if let name = MobileIntelligence.Debug.option("--ui-cover-facet"), let facet = Facet(rawValue: name) { return facet }
            #endif
            return .mood
        }

        var title: String {
            switch self {
            case .mood: "Mood"
            case .inks: "Inks"
            case .motif: "Motif"
            case .finish: "Finish"
            }
        }
    }

    let artist: CoverArtist
    let selection: CoverArtist.Candidate.ID?
    let arrangement: Arrangement
    let use: (CoverArtist.Candidate) -> Void

    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var facet = Facet.first
    @State private var nudge = ""
    @State private var steers = 0
    @FocusState private var nudging: Bool
    @Namespace private var rule

    private var selected: CoverArtist.Candidate? { artist.candidates.first { $0.id == selection } }
    /// The crate holds an image of the musician's own, plain and treated.
    private var treating: Bool { artist.route == .treating }
    /// What the chips show as chosen: the musician's own choice, or else Apple Intelligence's.
    private var shown: CoverSteering { artist.spec?.steering ?? artist.steering }
    private var canSteer: Bool { artist.brief != nil && artist.state != .directing }

    var body: some View {
        Group {
            switch arrangement {
            case .column:
                VStack(alignment: .leading, spacing: 16) {
                    if treating { treatmentNote } else { steering }
                    Spacer(minLength: 0)
                    VStack(spacing: 10) { actions(fill: true, compact: false) }
                }
                .frame(maxHeight: .infinity, alignment: .top)
            case .row:
                VStack(alignment: .leading, spacing: 14) {
                    if treating { treatmentNote } else { steering }
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 10) { actions(fill: false, compact: false) }
                        HStack(spacing: 10) { actions(fill: false, compact: true) }
                        VStack(spacing: 10) { actions(fill: true, compact: false) }
                    }
                    .frame(maxWidth: .infinity)
                }
            }
        }
        .onAppear { nudge = artist.steering.nudge }
        .onChange(of: artist.steering.nudge) { _, value in if !nudging { nudge = value } }
        .sensoryFeedback(.selection, trigger: steers)
        .sensoryFeedback(.selection, trigger: facet)
    }

    // MARK: Steering

    private var steering: some View {
        VStack(alignment: .leading, spacing: 12) {
            facetBar
            Group {
                if arrangement == .column || typeSize.isAccessibilitySize {
                    MobileFlowLayout(spacing: 8) { chips(for: facet) }
                } else {
                    // The chosen chip is scrolled into view, so a choice made off the edge (or by Apple Intelligence)
                    // is never hidden.
                    ScrollViewReader { reader in
                        ScrollView(.horizontal) {
                            HStack(spacing: 8) { chips(for: facet) }.padding(.vertical, 2)
                        }
                        .scrollIndicators(.hidden)
                        .scrollClipDisabled()
                        .onAppear { reader.scrollTo(chosenChip(in: facet), anchor: .center) }
                        .onChange(of: chosenChip(in: facet)) { _, chip in
                            withAnimation(reduceMotion ? nil : MobileStudioMotion.select) { reader.scrollTo(chip, anchor: .center) }
                        }
                    }
                }
            }
            .id(facet)
            .transition(.opacity)
            .disabled(!canSteer)
            nudgeField
                .disabled(artist.brief == nil || artist.state == .directing)
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: facet)
    }

    /// The facets side by side, closing up in a narrow inspector and scrolling only when even that won't fit (the
    /// largest text sizes).
    private var facetBar: some View {
        ViewThatFits(in: .horizontal) {
            facetTabs(spacing: 18)
            facetTabs(spacing: 12)
            ScrollView(.horizontal) { facetTabs(spacing: 16) }
                .scrollIndicators(.hidden)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .overlay(alignment: .bottom) { Rectangle().fill(StudioPalette.rule).frame(height: 0.5).allowsHitTesting(false) }
    }

    private func facetTabs(spacing: CGFloat) -> some View {
        HStack(spacing: spacing) {
            ForEach(Facet.allCases) { item in
                let current = item == facet
                Button {
                    withAnimation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.select) { facet = item }
                } label: {
                    HStack(spacing: 4) {
                        Text(item.title)
                        if steered(item) {
                            Circle().fill(StudioPalette.ink).frame(width: 4, height: 4)
                                .accessibilityHidden(true)
                        }
                    }
                    .font(.caption.weight(.semibold))
                    .textCase(.uppercase)
                    .tracking(0.8)
                    .lineLimit(1)
                    .fixedSize()
                    .foregroundStyle(current ? AnyShapeStyle(.white) : AnyShapeStyle(.secondary))
                    .padding(.vertical, 8)
                    .overlay(alignment: .bottom) {
                        if current {
                            Capsule().fill(StudioPalette.cobalt).frame(height: 2)
                                .matchedGeometryEffect(id: "rule", in: rule)
                        }
                    }
                    .frame(minHeight: 36)
                    .contentShape(.rect)
                }
                .buttonStyle(.plain)
                .accessibilityAddTraits(current ? [.isHeader, .isSelected] : [])
                .accessibilityValue(steered(item) ? "Set by you" : "")
                .accessibilityIdentifier("cover-facet-\(item.id)")
            }
        }
    }

    @ViewBuilder private func chips(for facet: Facet) -> some View {
        switch facet {
        case .mood:
            ForEach(CoverSpec.Mood.allCases) { mood in
                chip(mood.title, selected: shown.mood == mood, id: "mood-\(mood.id)") { $0.mood = mood }
            }
        case .inks:
            ForEach(CoverPalette.allCases) { palette in
                chip(palette.title, selected: shown.palette == palette, id: "inks-\(palette.id)", palette: palette) {
                    $0.palette = palette
                }
            }
        case .motif:
            ForEach(CoverSpec.Motif.allCases) { motif in
                chip(motif.title, selected: shown.motif == motif, id: "motif-\(motif.id)") { $0.motif = motif }
            }
        case .finish:
            ForEach(CoverSpec.Texture.allCases) { texture in
                chip(texture.title, selected: shown.texture == texture, id: "finish-\(texture.id)") { $0.texture = texture }
            }
            if artist.controls.contains(.studioPrint) {
                // The press's ink treatment over Apple Intelligence's drawing. Off by default.
                Button {
                    steer { $0.studioPrint.toggle() }
                } label: {
                    Label("Studio print", systemImage: "circle.hexagongrid")
                }
                .buttonStyle(MobileCoverChipStyle(selected: artist.steering.studioPrint))
                .accessibilityHint("Prints Apple Intelligence’s cover in these inks and this finish.")
                .accessibilityAddTraits(artist.steering.studioPrint ? .isSelected : [])
                .accessibilityIdentifier("cover-finish-studio-print")
            }
        }
    }

    private func chip(_ title: String, selected: Bool, id: String, palette: CoverPalette? = nil,
                      change: @escaping (inout CoverSteering) -> Void) -> some View {
        Button {
            guard !selected else { return }
            steer(change)
        } label: {
            HStack(spacing: 7) {
                if let palette { MobileInkSwatch(palette: palette) }
                Text(title)
            }
        }
        .buttonStyle(MobileCoverChipStyle(selected: selected))
        .accessibilityAddTraits(selected ? .isSelected : [])
        .accessibilityIdentifier("cover-\(id)")
        .id(id)
    }

    /// The scroll identity of the chip chosen in `facet`.
    private func chosenChip(in facet: Facet) -> String? {
        switch facet {
        case .mood: shown.mood.map { "mood-\($0.id)" }
        case .inks: shown.palette.map { "inks-\($0.id)" }
        case .motif: shown.motif.map { "motif-\($0.id)" }
        case .finish: shown.texture.map { "finish-\($0.id)" }
        }
    }

    private var nudgeField: some View {
        HStack(spacing: 8) {
            Text("More like")
                .font(.system(.subheadline, design: .serif, weight: .semibold).italic())
                .foregroundStyle(.primary)
                .fixedSize()
            TextField("a postcard from the seaside…", text: $nudge)
                .font(.subheadline)
                .submitLabel(.go)
                .focused($nudging)
                .onSubmit(sendNudge)
                .accessibilityLabel("More like")
                .accessibilityHint("Describe how the cover should change.")
                .accessibilityIdentifier("cover-nudge")
            if nudge.trimmingCharacters(in: .whitespacesAndNewlines) != artist.steering.trimmedNudge {
                Button("Ask Apple Intelligence", systemImage: "arrow.up.circle.fill", action: sendNudge)
                    .labelStyle(.iconOnly)
                    .font(.title3)
                    .foregroundStyle(StudioPalette.ink)
                    .frame(width: 36, height: 36)
                    .contentShape(Circle())
                    .transition(.scale(scale: 0.6).combined(with: .opacity))
                    .accessibilityIdentifier("cover-nudge-send")
            }
        }
        .padding(.leading, 14)
        .padding(.trailing, 4)
        .frame(minHeight: 44)
        .background(.white.opacity(0.05), in: Capsule())
        .overlay { Capsule().strokeBorder(nudging ? StudioPalette.ink.opacity(0.7) : StudioPalette.rule).allowsHitTesting(false) }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: nudge.isEmpty)
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: nudging)
    }

    private var treatmentNote: some View {
        Label {
            Text("Your image as you chose it, then pressed in the studio’s inks.")
                .fixedSize(horizontal: false, vertical: true)
        } icon: {
            Image(systemName: "photo.on.rectangle")
        }
        .labelStyle(MobileIntelligenceLabelStyle())
        .font(.subheadline)
        .foregroundStyle(.secondary)
    }

    private func steered(_ facet: Facet) -> Bool {
        switch facet {
        case .mood: artist.steering.mood != nil
        case .inks: artist.steering.palette != nil
        case .motif: artist.steering.motif != nil
        case .finish: artist.steering.texture != nil || artist.steering.studioPrint
        }
    }

    private func steer(_ change: (inout CoverSteering) -> Void) {
        var guidance = artist.steering
        change(&guidance)
        guidance.nudge = artist.steering.nudge
        artist.steer(guidance)
        steers += 1
    }

    private func sendNudge() {
        nudging = false
        let words = nudge.trimmingCharacters(in: .whitespacesAndNewlines)
        guard words != artist.steering.trimmedNudge else { return }
        var guidance = artist.steering
        guidance.nudge = words
        artist.steer(guidance)
        steers += 1
    }

    // MARK: Actions

    @ViewBuilder private func actions(fill: Bool, compact: Bool) -> some View {
        if artist.controls.contains(.tryAgain) {
            Button {
                artist.tryAgain()
            } label: {
                Label("Try again", systemImage: "arrow.clockwise")
                    .labelStyle(CompactLabelStyle(compact: compact))
                    .frame(maxWidth: fill ? .infinity : nil)
            }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .disabled(artist.isWorking || artist.spec == nil)
            // Compact shows only the glyph, so the name is given outright.
            .accessibilityLabel("Try again")
            .accessibilityHint("Makes a fresh set in the same direction.")
            .accessibilityIdentifier("cover-try-again")
        }
        if artist.controls.contains(.remix) {
            Button {
                if let selected { artist.remix(candidate: selected) }
            } label: {
                Label("Remix", systemImage: "circle.hexagongrid")
                    .labelStyle(CompactLabelStyle(compact: compact))
                    .frame(maxWidth: fill ? .infinity : nil)
            }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .disabled(artist.isWorking || selected?.source != .pressed)
            .accessibilityLabel("Remix")
            .accessibilityHint("Keeps this cover’s composition and varies its details.")
            .accessibilityIdentifier("cover-remix")
        }
        if artist.controls.contains(.useCover) {
            Button {
                if let selected { use(selected) }
            } label: {
                Label("Use cover", systemImage: "checkmark")
                    .frame(maxWidth: fill || treating ? .infinity : nil)
            }
            .buttonStyle(MobileStudioButtonStyle(.primary))
            .disabled(selected == nil)
            .accessibilityIdentifier("cover-use")
        }
    }
}

/// Icon only when room is short, keeping the title for accessibility.
private struct CompactLabelStyle: LabelStyle {
    let compact: Bool

    func makeBody(configuration: Configuration) -> some View {
        if compact {
            configuration.icon
        } else {
            Label(configuration)
        }
    }
}

/// A palette's spot inks in a disc.
private struct MobileInkSwatch: View {
    let palette: CoverPalette
    @ScaledMetric(relativeTo: .footnote) private var side = 16.0

    var body: some View {
        Canvas { context, size in
            let center = CGPoint(x: size.width / 2, y: size.height / 2)
            let inks = palette.swatch
            let step = 360 / Double(max(inks.count, 1))
            for (index, ink) in inks.enumerated() {
                var wedge = Path()
                wedge.move(to: center)
                wedge.addArc(center: center, radius: size.width / 2, startAngle: .degrees(-90 + Double(index) * step),
                             endAngle: .degrees(-90 + Double(index + 1) * step), clockwise: false)
                wedge.closeSubpath()
                context.fill(wedge, with: .color(Color(cgColor: ink.cgColor)))
            }
        }
        .frame(width: side, height: side)
        .clipShape(Circle())
        .overlay { Circle().strokeBorder(.white.opacity(0.25), lineWidth: 0.5) }
        .accessibilityHidden(true)
    }
}

/// An inspector-style column beside the crate: the studio's panel with a hairline edge.
struct MobileCoverInspector<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        content
            .padding(18)
            .frame(maxHeight: .infinity, alignment: .top)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
            .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
    }
}

/// A guidance chip: cobalt when chosen, otherwise the studio's quiet capsule.
struct MobileCoverChipStyle: ButtonStyle {
    let selected: Bool
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .labelStyle(MobileIntelligenceLabelStyle(tinted: !selected))
            .font(.footnote.weight(.semibold))
            .foregroundStyle(selected ? .white : .white.opacity(0.86))
            .padding(.horizontal, 13)
            .padding(.vertical, 8)
            .frame(minHeight: 40)
            .background(selected ? StudioPalette.cobalt : .white.opacity(0.07), in: Capsule())
            .overlay { if !selected { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) } }
            .contentShape(Capsule())
            .contentShape(.hoverEffect, Capsule())
            .hoverEffect(.highlight, isEnabled: isEnabled)
            .opacity(isEnabled ? (configuration.isPressed ? 0.72 : 1) : 0.45)
            .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.select, value: selected)
    }
}

/// The cover actions under a take's jacket: Make cover (or Replace) with Apple Intelligence where it can, and a
/// menu to choose an image of the musician's own from Photos or Files, share the cover, or remove it. Removing is
/// undoable, so it asks nothing first. Without Apple Intelligence the menu stands alone as Choose cover.
struct MobileCoverActions: View {
    let offersIntelligence: Bool
    let cover: URL?
    let title: String
    let make: () -> Void
    let choosePhoto: () -> Void
    let chooseFile: () -> Void
    let remove: () -> Void
    /// The cover's thumbnail for the share sheet, decoded off the main thread rather than in `body`.
    @State private var preview: Image?

    var body: some View {
        HStack(spacing: 8) {
            if offersIntelligence {
                Button(action: make) {
                    Label(cover == nil ? "Make cover" : "Replace cover", systemImage: "apple.intelligence")
                }
                .buttonStyle(MobileIntelligenceButtonStyle())
                .accessibilityHint(cover == nil ? "Draws covers for this take with Apple Intelligence." : "Draws new covers to choose from.")
                .accessibilityIdentifier("cover-make")
            }
            Menu {
                Button("Choose from Photos", systemImage: "photo.on.rectangle", action: choosePhoto)
                Button("Choose from Files", systemImage: "folder", action: chooseFile)
                if let cover {
                    ShareLink(item: cover, preview: SharePreview(title, image: preview ?? Image(systemName: "photo"))) {
                        Label("Share Cover", systemImage: "square.and.arrow.up")
                    }
                    Divider()
                    Button("Remove Cover", systemImage: "rectangle.badge.xmark", role: .destructive, action: remove)
                        .accessibilityIdentifier("cover-remove")
                }
            } label: {
                Group {
                    if offersIntelligence {
                        Image(systemName: "ellipsis")
                            .frame(width: 44, height: 44)
                            .background(.white.opacity(0.10), in: Circle())
                            .overlay { Circle().strokeBorder(StudioPalette.rule) }
                    } else {
                        Label(cover == nil ? "Choose cover" : "Cover", systemImage: "photo.on.rectangle")
                            .labelStyle(MobileIntelligenceLabelStyle())
                            .padding(.horizontal, 14)
                            .frame(minHeight: 44)
                            .background(.white.opacity(0.10), in: Capsule())
                            .overlay { Capsule().strokeBorder(StudioPalette.rule) }
                    }
                }
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(.white)
                .contentShape(.rect)
            }
            .accessibilityLabel(offersIntelligence ? "More cover options" : (cover == nil ? "Choose cover" : "Cover"))
            .accessibilityIdentifier("cover-options")
        }
        .task(id: cover) {
            preview = nil
            guard let cover else { return }
            let thumbnail = await TakeCoverImages.shared.image(cover, side: 256)
            preview = thumbnail.map { Image(decorative: $0, scale: 1) }
        }
    }
}

/// A slow light crossing a jacket while Apple Intelligence works on its cover. Reduce Motion rims the jacket in ink
/// instead.
struct MobileJacketGlint: View {
    let cornerRadius: CGFloat
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var across = false

    var body: some View {
        GeometryReader { proxy in
            let side = max(proxy.size.width, proxy.size.height)
            if reduceMotion {
                RoundedRectangle(cornerRadius: cornerRadius)
                    .strokeBorder(StudioPalette.ink.opacity(0.7), lineWidth: 1.5)
            } else {
                ZStack {
                    LinearGradient(stops: [.init(color: .white.opacity(0), location: 0.36),
                                           .init(color: StudioPalette.ink.opacity(0.16), location: 0.47),
                                           .init(color: .white.opacity(0.2), location: 0.5),
                                           .init(color: StudioPalette.ink.opacity(0.16), location: 0.53),
                                           .init(color: .white.opacity(0), location: 0.64)],
                                   startPoint: .topLeading, endPoint: .bottomTrailing)
                        .frame(width: side * 2.4, height: side * 2.4)
                        .offset(x: across ? side * 1.2 : -side * 1.2, y: across ? side * 1.2 : -side * 1.2)
                        .blendMode(.plusLighter)
                    RoundedRectangle(cornerRadius: cornerRadius)
                        .strokeBorder(StudioPalette.ink.opacity(0.4), lineWidth: 1)
                }
                .frame(width: proxy.size.width, height: proxy.size.height)
                .clipShape(.rect(cornerRadius: cornerRadius))
                .onAppear {
                    withAnimation(.easeInOut(duration: 2.4).repeatForever(autoreverses: false)) { across = true }
                }
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}
