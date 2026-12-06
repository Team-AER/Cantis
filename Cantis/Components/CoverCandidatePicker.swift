import SwiftUI

/// A `CoverArtist`'s candidates fanned out like sleeves pulled from a record crate, with the controls that steer them,
/// for the Mac and iPhone and iPad.
///
/// On the Image Playground route the crate's place is taken by Image Playground itself (`ImagePlaygroundSurface`),
/// embedded inline in the same frame and seeded from the take: blank stock glints while the sleeve is directed, then
/// Image Playground draws in place. Its Done hands the image back, and it develops onto the jacket like a chosen
/// sleeve.
///
/// While Apple Intelligence art-directs and draws, blank sleeves stand in the crate behind its front edge. Each
/// candidate pulls its sleeve up into the fan and develops onto it (`DevelopingCover`). The chosen sleeve lifts
/// forward and its neighbours lean aside. Steering or trying again drops the sleeves back into the crate and pulls a
/// fresh set. Pointer hover lifts a sleeve slightly; arrow keys move the choice and Return uses it. Reduce
/// Motion keeps the sleeves in place: candidates fade in, and the choice is marked with a cobalt rule instead of a lift.
///
/// `showsControls` adds the steering (mood, a palette of studio inks, motif and finish chips prefilled from the art
/// direction, the Studio print finish for generated covers, and a "more like…" nudge), then Try again and Use cover,
/// each only where the session's route can use it (`CoverControl`). Integrators that place their own controls
/// can hide them and call the artist.
struct CoverCandidatePicker: View {
    let artist: CoverArtist
    @Binding var selection: CoverArtist.Candidate.ID?
    var showsControls = true
    /// The crate (or Image Playground in its place) and the caption, for integrators that set them apart from the
    /// controls, as the Mac's stage does beside Image Playground.
    var showsCrate = true
    var showsCaption = true
    /// Lays the steering chips out in wrapping rows rather than rows that scroll sideways, for a narrow column.
    var wrapsSteering = false
    var onUse: (CoverArtist.Candidate) -> Void
    /// Image Playground's Cancel: leaves the take as it was.
    var onCancel: () -> Void = {}
    /// Something the musician should hear about that the artist doesn't report: Image Playground's drawing couldn't
    /// be read. The integrator shows it where its cover problems go.
    var onProblem: (String) -> Void = { _ in }

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovered: Int?
    @State private var nudge = ""
    @FocusState private var focused: Bool

    private var slotCount: Int {
        switch artist.state {
        case .directing, .pressing, .generating: max(CoverArtist.candidateCount, artist.candidates.count)
        // With nothing drawn the crate still holds a few blank sleeves, so it never reads as a hole in the page.
        default: artist.candidates.isEmpty ? 3 : artist.candidates.count
        }
    }

    private var selectedIndex: Int? {
        artist.candidates.firstIndex { $0.id == selection }
    }

    private var selected: CoverArtist.Candidate? {
        selectedIndex.map { artist.candidates[$0] }
    }

    var body: some View {
        VStack(spacing: 16) {
            if showsCrate {
                if artist.route == .playground {
                    playground
                } else {
                    keyboardCrate
                }
            }
            if showsCaption { CoverCaption(artist: artist) }
            if showsControls { controls }
        }
        .onAppear { nudge = artist.steering.nudge }
        .onChange(of: artist.candidates.first?.id) { _, first in
            // The first candidate to arrive is chosen until the musician picks another.
            if selection == nil || !artist.candidates.contains(where: { $0.id == selection }) { selection = first }
        }
    }

    // MARK: Image Playground

    /// Image Playground in the crate's frame: blank stock while the sleeve is directed and its source pressed, then
    /// Image Playground itself.
    @ViewBuilder private var playground: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 14).fill(StudioPalette.backdrop)
            if artist.state == .inPlayground || (artist.state == .finished && artist.plan != nil), let plan = artist.plan {
                #if os(macOS)
                // Image Playground's content has one size on the Mac. Where the stage is narrower (the smallest
                // windows), it scrolls sideways within the stage rather than being cut off, starting from its trailing
                // edge so its Done and the drawing in its centre are in view.
                ScrollView(.horizontal) {
                    ImagePlaygroundSurface(plan: plan, source: artist.source, revision: artist.revision, onImage: adopt,
                                           onCancel: onCancel, onUnreadable: unreadable)
                        .frame(width: ImagePlaygroundSurface.macSize.width, height: ImagePlaygroundSurface.macSize.height)
                }
                .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
                .scrollIndicators(.automatic)
                .defaultScrollAnchor(.trailing)
                .transition(.opacity)
                #else
                ImagePlaygroundSurface(plan: plan, source: artist.source, revision: artist.revision, onImage: adopt,
                                       onCancel: onCancel, onUnreadable: unreadable)
                    .transition(.opacity)
                #endif
            } else {
                CandidateSleeve(image: nil, id: nil, chosen: false, index: 0, waiting: artist.isWorking)
                    .aspectRatio(1, contentMode: .fit)
                    .padding(28)
                    .transition(.opacity)
            }
        }
        .clipShape(.rect(cornerRadius: 14))
        .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
        #if os(macOS)
        // Image Playground's content has one size on the Mac; the frame is exactly that.
        .frame(maxWidth: ImagePlaygroundSurface.macSize.width)
        .frame(height: ImagePlaygroundSurface.macSize.height)
        .frame(maxWidth: .infinity)
        #else
        .frame(maxHeight: .infinity)
        #endif
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: artist.state == .inPlayground)
        .accessibilityIdentifier("cover-playground")
    }

    private func adopt(_ image: CGImage) {
        Task {
            // Nil only when the session moved on (steering, Close) while the drawing was finished: nothing to use.
            guard let candidate = await artist.adopt(playgroundImage: image) else { return }
            selection = candidate.id
            onUse(candidate)
        }
    }

    private func unreadable() {
        onProblem(Self.unreadableDrawing)
    }

    static let unreadableDrawing = "Cantis couldn’t open Image Playground’s drawing. Choose Done again, or steer for a fresh one."

    // MARK: Crate

    private var keyboardCrate: some View {
            crate
                .focusable()
                .focused($focused)
                .focusEffectDisabled()
                .onKeyPress(.leftArrow) { move(-1) }
                .onKeyPress(.rightArrow) { move(1) }
                .onKeyPress(.return) {
                    guard let selected else { return .ignored }
                    onUse(selected)
                    return .handled
                }
    }

    private var crate: some View {
        GeometryReader { proxy in
            let count = max(slotCount, 1)
            let width = proxy.size.width, height = proxy.size.height
            // Room for the chosen sleeve's lift above and the crate's front below.
            let side = max(40, min(height / 1.36, width / (1 + 0.6 * CGFloat(count - 1)) * 0.94))
            let lip = height - side * 0.1
            ZStack(alignment: .topLeading) {
                ZStack(alignment: .topLeading) {
                    ForEach(0..<slotCount, id: \.self) { index in
                        sleeve(index: index, count: count, side: side, width: width, lip: lip)
                    }
                }
                // Sleeves rise from behind the crate's front edge.
                .mask(alignment: .top) { Rectangle().frame(height: lip + 1) }
                crateFront(width: width, lip: lip, side: side)
            }
        }
        .frame(minHeight: 150)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Cover candidates")
    }

    private func sleeve(index: Int, count: Int, side: CGFloat, width: CGFloat, lip: CGFloat) -> some View {
        let candidate = artist.candidates.indices.contains(index) ? artist.candidates[index] : nil
        let arrived = candidate != nil
        let chosen = candidate != nil && candidate?.id == selection
        let offset = CGFloat(index) - CGFloat(count - 1) / 2
        let step = side * 0.6
        // Neighbours lean away from the chosen sleeve to give it room.
        let lean: CGFloat = {
            guard let selectedIndex, !chosen, !reduceMotion else { return 0 }
            return (index < selectedIndex ? -1 : 1) * side * 0.07
        }()
        let x = width / 2 + offset * step + lean
        // Standing clear of the crate's edge, outer sleeves a little lower along the fan's arc.
        let restingY = lip - side * 0.5 - side * 0.13 + offset * offset * side * 0.022
        let sunk = side * 0.55
        let lift: CGFloat = reduceMotion ? 0 : (chosen ? side * 0.08 : (hovered == index && arrived ? side * 0.025 : 0))
        let y = restingY + (arrived || reduceMotion ? 0 : sunk) - lift
        let angle = reduceMotion ? 0 : (chosen ? offset * 1.2 : offset * 4.8)
        return CandidateSleeve(image: candidate?.image, id: candidate?.id, chosen: chosen && reduceMotion, index: index,
                               waiting: artist.isWorking)
            .frame(width: side, height: side)
            .scaleEffect(chosen && !reduceMotion ? 1.045 : 1)
            .rotation3DEffect(.degrees(arrived || reduceMotion ? 0 : 16), axis: (x: 1, y: 0, z: 0), anchor: .bottom, perspective: 0.5)
            .rotationEffect(.degrees(angle), anchor: .bottom)
            .shadow(color: .black.opacity(chosen ? 0.55 : 0.4), radius: chosen ? 10 : 4, y: chosen ? 8 : 3)
            .position(x: x, y: y)
            .zIndex(chosen ? 10 : Double(index))
            .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.crateLift.delay(arrived ? 0 : Double(index) * 0.04), value: arrived)
            .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.select, value: selection)
            .animation(reduceMotion ? nil : StudioMotion.hover, value: hovered)
            .animation(reduceMotion ? nil : StudioMotion.layout, value: count)
            .contentShape(.rect)
            .onTapGesture(count: 2) { if let candidate { onUse(candidate) } }
            .onTapGesture {
                guard let candidate else { return }
                focused = true
                selection = candidate.id
            }
            #if os(macOS)
            .onHover { inside in
                if inside { hovered = index } else if hovered == index { hovered = nil }
            }
            #endif
            .accessibilityElement()
            .accessibilityLabel(arrived ? "Cover \(index + 1) of \(artist.candidates.count)" : "Cover \(index + 1), drawing")
            .accessibilityValue(candidate.map { [$0.source == .generated ? "Drawn by Apple Intelligence" : "Your image",
                                                 $0.spec.palette.title, $0.spec.texture.title].joined(separator: ", ") } ?? "")
            .accessibilityAddTraits(chosen ? [.isButton, .isSelected] : arrived ? .isButton : [])
            .accessibilityAction { if let candidate { selection = candidate.id } }
    }

    private func crateFront(width: CGFloat, lip: CGFloat, side: CGFloat) -> some View {
        let depth = side * 0.16
        return ZStack(alignment: .top) {
            LinearGradient(colors: [Color(white: 0.105), StudioPalette.backdrop.opacity(0)], startPoint: .top, endPoint: .bottom)
                .frame(height: depth)
            Rectangle().fill(.white.opacity(0.16)).frame(height: 0.75)
            if let selectedIndex {
                // The chosen sleeve's mark on the crate's edge.
                let count = max(slotCount, 1)
                let offset = CGFloat(selectedIndex) - CGFloat(count - 1) / 2
                Capsule()
                    .fill(StudioPalette.cobalt)
                    .frame(width: side * 0.32, height: 2)
                    .shadow(color: StudioPalette.cobalt.opacity(0.8), radius: 4)
                    .offset(x: offset * side * 0.6, y: -1)
                    .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.select, value: selectedIndex)
            }
        }
        .frame(width: width, height: depth, alignment: .top)
        .position(x: width / 2, y: lip + depth / 2)
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    // MARK: Caption and controls

    private func offers(_ control: CoverControl) -> Bool { artist.controls.contains(control) }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 10) {
            if offers(.mood), artist.spec != nil || artist.steering != .none {
                guidance
                    .disabled(artist.state == .directing)
                    .transition(.opacity)
            }
            // A failure's Try again stands under the caption, and there is nothing to use.
            if offers(.tryAgain) || offers(.useCover), artist.issue == nil { actions }
        }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: artist.spec == nil)
    }

    // MARK: Guidance

    /// What the chips show as chosen: the musician's own choice, or Apple Intelligence's.
    private var shown: CoverSteering { artist.spec?.steering ?? artist.steering }

    private func steer(_ change: (inout CoverSteering) -> Void) {
        var guidance = artist.steering
        change(&guidance)
        artist.steer(guidance)
    }

    private var guidance: some View {
        VStack(alignment: .leading, spacing: 8) {
            GuidanceRow(title: "Mood", selection: shown.mood, wraps: wrapsSteering) {
                ForEach(CoverSpec.Mood.allCases) { mood in
                    chip(mood.title, selected: shown.mood == mood) { steer { $0.mood = mood } }
                        .id(mood)
                }
            }
            GuidanceRow(title: "Inks", selection: shown.palette, wraps: wrapsSteering) {
                ForEach(CoverPalette.allCases) { palette in
                    Button { steer { $0.palette = palette } } label: { PaletteSwatch(palette: palette) }
                        .buttonStyle(SwatchStyle(selected: shown.palette == palette))
                        .help(palette.title)
                        .accessibilityLabel(palette.title)
                        .accessibilityAddTraits(shown.palette == palette ? .isSelected : [])
                        .id(palette)
                }
            }
            GuidanceRow(title: "Motif", selection: shown.motif, wraps: wrapsSteering) {
                ForEach(CoverSpec.Motif.allCases) { motif in
                    chip(motif.title, selected: shown.motif == motif) { steer { $0.motif = motif } }
                        .id(motif)
                }
            }
            GuidanceRow(title: "Finish", selection: shown.texture, wraps: wrapsSteering) {
                ForEach(CoverSpec.Texture.allCases) { texture in
                    chip(texture.title, selected: shown.texture == texture) { steer { $0.texture = texture } }
                        .id(texture)
                }
                if offers(.studioPrint) {
                    chip("Studio print", selected: artist.steering.studioPrint) { steer { $0.studioPrint.toggle() } }
                        .help("Print Apple Intelligence’s cover in these inks and this finish")
                }
            }
            HStack(spacing: 8) {
                Text("More like")
                    .font(.system(size: 13, weight: .semibold, design: .serif).italic())
                    .foregroundStyle(.primary)
                TextField("a postcard from the seaside…", text: $nudge)
                    .textFieldStyle(.plain)
                    .font(.system(size: 13))
                    .onSubmit { steer { $0.nudge = nudge } }
                    .accessibilityLabel("More like")
                    .accessibilityHint("Describe how the cover should change, then press Return")
                if nudge.trimmingCharacters(in: .whitespaces) != artist.steering.trimmedNudge {
                    Button("Press", systemImage: "return") { steer { $0.nudge = nudge } }
                        .labelStyle(.iconOnly)
                        .buttonStyle(.plain)
                        .foregroundStyle(StudioPalette.ink)
                        .help("Ask for a new direction")
                }
            }
            .padding(.horizontal, 11)
            #if os(macOS)
            .frame(minHeight: 28)
            #else
            .frame(minHeight: 40)
            #endif
            .background(Capsule().fill(.white.opacity(0.05)))
            .overlay { Capsule().strokeBorder(StudioPalette.rule, lineWidth: 0.7) }
        }
    }

    private func chip(_ title: String, selected: Bool, action: @escaping () -> Void) -> some View {
        Button(title, action: action)
            .buttonStyle(CoverChipStyle(selected: selected))
            .accessibilityAddTraits(selected ? .isSelected : [])
    }

    private var actions: some View {
        HStack(spacing: 8) {
            Spacer(minLength: 0)
            if offers(.tryAgain) {
                Button("Try again", systemImage: "arrow.clockwise") { artist.tryAgain() }
                    .buttonStyle(CoverActionStyle(primary: false))
                    .disabled(artist.isWorking || artist.spec == nil)
                    .help("Make a fresh set in the same direction")
            }
            if offers(.useCover) {
                Button("Use cover", systemImage: "checkmark") { if let selected { onUse(selected) } }
                    .buttonStyle(CoverActionStyle(primary: true))
                    .disabled(selected == nil)
            }
        }
    }

    private func move(_ step: Int) -> KeyPress.Result {
        guard !artist.candidates.isEmpty else { return .ignored }
        let current = selectedIndex ?? (step > 0 ? -1 : artist.candidates.count)
        let next = min(max(current + step, 0), artist.candidates.count - 1)
        selection = artist.candidates[next].id
        return .handled
    }
}

/// A labelled row of chips that scrolls sideways when it runs out of room, keeping its chosen chip in view; or, in a
/// narrow column (`wraps`), the label over chips that wrap onto as many lines as they need, so none is ever cut.
private struct GuidanceRow<Selection: Hashable, Content: View>: View {
    let title: String
    /// The chosen chip's id; the row glides to it when Apple Intelligence or the musician picks another.
    let selection: Selection?
    var wraps = false
    @ViewBuilder let content: Content

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        if wraps {
            VStack(alignment: .leading, spacing: 5) {
                label
                ChipFlowLayout(spacing: 6) { content }
            }
            .accessibilityElement(children: .contain)
            .accessibilityLabel(title)
        } else {
            scrolling
        }
    }

    private var label: some View {
        Text(title)
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(.secondary)
            .textCase(.uppercase)
            .tracking(0.6)
            .accessibilityAddTraits(.isHeader)
    }

    private var scrolling: some View {
        HStack(spacing: 10) {
            label.frame(width: 52, alignment: .leading)
            ScrollViewReader { reader in
                ScrollView(.horizontal) {
                    HStack(spacing: 6) { content }.padding(.vertical, 2)
                }
                .scrollIndicators(.never)
                .scrollClipDisabled(false)
                .onAppear { reveal(selection, with: reader, animated: false) }
                .onChange(of: selection) { _, chosen in reveal(chosen, with: reader, animated: true) }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(title)
    }

    /// Brings the chosen chip into view, moving the row only as far as it needs to (not at all if it already shows).
    private func reveal(_ chosen: Selection?, with reader: ScrollViewProxy, animated: Bool) {
        guard let chosen else { return }
        withAnimation(animated ? (reduceMotion ? StudioMotion.reduced : StudioMotion.layout) : nil) {
            reader.scrollTo(chosen)
        }
    }
}

/// Chips in reading order, wrapping onto new lines when the column runs out of width.
private struct ChipFlowLayout: Layout {
    let spacing: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrange(width: proposal.width ?? .infinity, subviews: subviews).size
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let layout = arrange(width: bounds.width, subviews: subviews)
        for (subview, frame) in zip(subviews, layout.frames) {
            subview.place(at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY), proposal: ProposedViewSize(frame.size))
        }
    }

    private func arrange(width: CGFloat, subviews: Subviews) -> (frames: [CGRect], size: CGSize) {
        var frames: [CGRect] = []
        var x: CGFloat = 0, y: CGFloat = 0, rowHeight: CGFloat = 0, widest: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > 0 && x + size.width > width {
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            frames.append(CGRect(origin: CGPoint(x: x, y: y), size: size))
            x += size.width
            widest = max(widest, x)
            x += spacing
            rowHeight = max(rowHeight, size.height)
        }
        return (frames, CGSize(width: width.isFinite ? width : widest, height: y + rowHeight))
    }
}

/// The cover's caption in the studio's serif italic, with one quiet line under it on how Image Playground's Done
/// finishes. When Apple Intelligence couldn't direct or draw, the caption says why, with Try again (and, on the Mac, a
/// way to System Settings where that is where it's fixed). Centred under the crate, or leading beside a thumbnail of
/// the jacket.
struct CoverCaption: View {
    /// The studio's serif italic, in the primary colour so it reads a step above the note beneath it.
    static var captionFont: Font { .system(size: 15, design: .serif).italic() }

    let artist: CoverArtist
    var alignment: HorizontalAlignment = .center

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.openURL) private var openURL

    private var textAlignment: TextAlignment { alignment == .leading ? .leading : .center }

    var body: some View {
        VStack(alignment: alignment, spacing: alignment == .leading ? 3 : 6) {
            caption
            note
            recovery
        }
        .frame(maxWidth: .infinity, alignment: alignment == .leading ? .leading : .center)
    }

    /// Try again after a failure, and System Settings where Apple Intelligence is fixed there.
    @ViewBuilder private var recovery: some View {
        if let issue = artist.issue, artist.canTryAgain || issue.settingsURL != nil {
            HStack(spacing: 8) {
                if artist.canTryAgain {
                    Button("Try again", systemImage: "arrow.clockwise") { artist.tryAgain() }
                        .buttonStyle(CoverChipStyle(selected: false))
                        .accessibilityIdentifier("cover-retry")
                }
                if let url = issue.settingsURL {
                    Button("Open System Settings…") { openURL.intelligenceSettings(url) }
                        .buttonStyle(CoverChipStyle(selected: false))
                }
            }
            .padding(.top, 4)
            .transition(.opacity)
        }
    }

    @ViewBuilder private var caption: some View {
        Group {
            switch artist.state {
            case .directing:
                Text("Imagining the sleeve…")
            case .failed(let issue):
                Text("\(Text(issue.title).foregroundStyle(issue.isRefusal ? Color.primary : StudioPalette.pink)). \(issue.recovery ?? issue.message)")
            default:
                if let caption = artist.plan?.caption ?? artist.spec?.caption, !caption.isEmpty { Text(caption) }
            }
        }
        .font(Self.captionFont)
        .foregroundStyle(.primary)
        .multilineTextAlignment(textAlignment)
        .lineLimit(2)
        .contentTransition(.opacity)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: artist.state)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: artist.spec?.caption)
    }

    @ViewBuilder private var note: some View {
        Group {
            if artist.route == .playground && artist.state == .inPlayground {
                Text("Choose Done to put it on the jacket.")
            }
        }
        .font(.caption)
        .foregroundStyle(.tertiary)
        .multilineTextAlignment(textAlignment)
        .lineLimit(3)
        .fixedSize(horizontal: false, vertical: true)
        .transition(.opacity)
    }
}

/// A palette as three inks in a disc.
private struct PaletteSwatch: View {
    let palette: CoverPalette

    var body: some View {
        Canvas { context, size in
            let rect = CGRect(origin: .zero, size: size)
            let inks = palette.swatch
            for (index, ink) in inks.enumerated() {
                var wedge = Path()
                let center = CGPoint(x: rect.midX, y: rect.midY)
                wedge.move(to: center)
                wedge.addArc(center: center, radius: rect.width / 2, startAngle: .degrees(-90 + Double(index) * 120),
                             endAngle: .degrees(30 + Double(index) * 120), clockwise: false)
                wedge.closeSubpath()
                context.fill(wedge, with: .color(Color(cgColor: ink.cgColor)))
            }
        }
        #if os(macOS)
        .frame(width: 20, height: 20)
        #else
        .frame(width: 28, height: 28)
        #endif
        .clipShape(Circle())
    }
}

private struct SwatchStyle: ButtonStyle {
    let selected: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .padding(3)
            .overlay { Circle().strokeBorder(selected ? StudioPalette.cobalt : StudioPalette.rule, lineWidth: selected ? 2 : 0.7) }
            .scaleEffect(configuration.isPressed && !reduceMotion ? 0.92 : 1)
            .contentShape(Circle())
            #if os(iOS)
            .frame(minWidth: 44, minHeight: 44)
            #endif
            .animation(reduceMotion ? nil : StudioMotion.select, value: selected)
    }
}

/// One sleeve in the crate: blank stock until its cover arrives and develops.
private struct CandidateSleeve: View {
    let image: CGImage?
    let id: UUID?
    /// Reduce Motion marks the choice with a cobalt rule instead of a lift.
    let chosen: Bool
    let index: Int
    /// Image Playground is drawing, so blank sleeves glint.
    let waiting: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var glint = false

    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.width, proxy.size.height)
            let corner = side * 0.035
            DevelopingCover(cover: image, coverID: id, initialArrival: .develop, arrival: .develop) {
                CoverStock()
                    .overlay {
                        // A slow glint crosses each waiting sleeve, staggered along the crate, so the drawing reads
                        // as under way without any number to show.
                        if image == nil && waiting && !reduceMotion {
                            LinearGradient(stops: [.init(color: .white.opacity(0), location: 0.35),
                                                   .init(color: .white.opacity(0.07), location: 0.5),
                                                   .init(color: .white.opacity(0), location: 0.65)],
                                           startPoint: .topLeading, endPoint: .bottomTrailing)
                                .frame(width: side * 2, height: side * 2)
                                .offset(x: glint ? side * 1.2 : -side * 1.2, y: glint ? side * 0.6 : -side * 0.6)
                                .onAppear {
                                    glint = false
                                    withAnimation(.easeInOut(duration: 2.6).delay(Double(index) * 0.35).repeatForever(autoreverses: false)) {
                                        glint = true
                                    }
                                }
                                .transition(.opacity)
                        }
                    }
                    .clipped()
            }
            .clipShape(.rect(cornerRadius: corner))
            .overlay {
                RoundedRectangle(cornerRadius: corner)
                    .strokeBorder(chosen ? StudioPalette.cobalt : .white.opacity(0.18), lineWidth: chosen ? 2 : 0.6)
            }
        }
    }
}

/// Unprinted sleeve stock with the record's ring pressed faintly through it, as the pressing shows before it prints.
struct CoverStock: View {
    var body: some View {
        GeometryReader { proxy in
            let side = min(proxy.size.width, proxy.size.height)
            Rectangle()
                .fill(LinearGradient(colors: [Color(white: 0.085), StudioPalette.panel], startPoint: .topLeading, endPoint: .bottomTrailing))
                .overlay { Circle().strokeBorder(StudioPalette.rule, lineWidth: 0.75).padding(side * 0.06) }
                .overlay { Circle().strokeBorder(StudioPalette.rule.opacity(0.6), lineWidth: 0.6).padding(side * 0.36) }
        }
    }
}

struct CoverChipStyle: ButtonStyle {
    let selected: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .labelStyle(.titleAndIcon)
            .font(.system(size: 12, weight: .semibold))
            .foregroundStyle(selected ? .white : .secondary)
            .padding(.horizontal, 11)
            #if os(macOS)
            .frame(minHeight: 26)
            #else
            .frame(minHeight: 36)
            #endif
            .background(Capsule().fill(selected ? StudioPalette.cobalt : .white.opacity(0.07)))
            .overlay { Capsule().strokeBorder(selected ? .clear : StudioPalette.rule, lineWidth: 0.7) }
            .contentShape(Capsule())
            .opacity(configuration.isPressed ? 0.72 : 1)
            .animation(reduceMotion ? nil : StudioMotion.select, value: selected)
    }
}

private struct CoverActionStyle: ButtonStyle {
    let primary: Bool
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .labelStyle(.titleAndIcon)
            #if os(macOS)
            .font(.system(size: 13, weight: .semibold))
            .frame(minHeight: 28)
            #else
            .font(.subheadline.weight(.semibold))
            .frame(minHeight: 44)
            #endif
            .foregroundStyle(.white)
            .lineLimit(1)
            .padding(.horizontal, 14)
            .background(Capsule().fill(primary ? StudioPalette.cobalt : Color(white: 0.155)))
            .overlay { if !primary { Capsule().strokeBorder(StudioPalette.rule, lineWidth: 0.7) } }
            .contentShape(Capsule())
            .opacity(isEnabled ? (configuration.isPressed ? 0.72 : 1) : 0.45)
    }
}
