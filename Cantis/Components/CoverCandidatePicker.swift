import SwiftUI

/// A `CoverArtist`'s candidates fanned out like sleeves pulled from a record crate, for the Mac and iPhone and iPad.
///
/// While Image Playground draws, blank sleeves stand in the crate behind its front edge. Each candidate pulls its
/// sleeve up into the fan and develops onto it (`DevelopingCover`). The chosen sleeve lifts forward and its
/// neighbours lean aside. Trying again or changing the style drops the sleeves back into the crate and pulls a fresh
/// set. Pointer hover lifts a sleeve slightly; arrow keys move the choice and Return uses it. Reduce Motion keeps the
/// sleeves in place: candidates fade in, and the choice is marked with a cobalt rule instead of a lift.
///
/// `showsControls` adds the style chips, Try Again, Use Cover and, where Apple's sheet is available and `onRefine` is
/// given, Refine in Image Playground. Integrators that place their own controls can hide them and call the artist.
struct CoverCandidatePicker: View {
    let artist: CoverArtist
    @Binding var selection: CoverArtist.Candidate.ID?
    var showsControls = true
    var onUse: (CoverArtist.Candidate) -> Void
    /// Opens Image Playground with the candidate as its starting image. Shown only where the sheet is available.
    var onRefine: ((CoverArtist.Candidate) -> Void)?
    /// Opens Image Playground from the concept alone. Offered as the forward action where covers can't be made
    /// automatically (`CoverArtist.Capability.playgroundOnly`) and the sheet is available.
    var onOpenPlayground: (() -> Void)?

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovered: Int?
    @FocusState private var focused: Bool

    private var slotCount: Int {
        switch artist.state {
        case .imagining, .drawing: max(CoverArtist.candidateLimit, artist.candidates.count)
        // With nothing drawn the crate still holds a few blank sleeves, so it never reads as a hole in the page.
        default: artist.candidates.isEmpty ? 3 : artist.candidates.count
        }
    }

    private var offersPlayground: Bool {
        guard onOpenPlayground != nil, CoverArtist.supportsPlaygroundSheet else { return false }
        if case .playgroundOnly = artist.capability { return true }
        return false
    }

    private var selectedIndex: Int? {
        artist.candidates.firstIndex { $0.id == selection }
    }

    private var selected: CoverArtist.Candidate? {
        selectedIndex.map { artist.candidates[$0] }
    }

    var body: some View {
        VStack(spacing: 16) {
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
            caption
            if showsControls { controls }
        }
        .onChange(of: artist.candidates.first?.id) { _, first in
            // The first candidate to arrive is chosen until the musician picks another.
            if selection == nil || !artist.candidates.contains(where: { $0.id == selection }) { selection = first }
        }
    }

    // MARK: Crate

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

    @ViewBuilder private var caption: some View {
        Group {
            switch artist.state {
            case .imagining:
                Text("Imagining a cover for the song…")
            case .drawing:
                Text(artist.concept?.summary ?? "Drawing covers…")
            case .failed(let issue):
                Text("\(Text(issue.title).foregroundStyle(issue.isRefusal ? Color.primary : StudioPalette.pink)). \(issue.recovery ?? issue.message)")
            case .finished, .cancelled, .idle:
                if let summary = artist.concept?.summary { Text(summary) }
            }
        }
        .font(.system(size: 14, design: .serif).italic())
        .foregroundStyle(.secondary)
        .multilineTextAlignment(.center)
        .lineLimit(2)
        .contentTransition(.opacity)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: artist.state)
        .frame(maxWidth: .infinity)
    }

    private var controls: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                styleChips
                Spacer(minLength: 12)
                actions
            }
            VStack(spacing: 12) {
                styleChips
                actions
            }
        }
    }

    @ViewBuilder private var styleChips: some View {
        if artist.styles.count > 1 {
            HStack(spacing: 6) {
                ForEach(artist.styles) { style in
                    Button {
                        artist.change(style: style)
                    } label: {
                        Label(style.title, systemImage: style.systemImage)
                    }
                    .buttonStyle(CoverChipStyle(selected: style == artist.style))
                    .accessibilityAddTraits(style == artist.style ? .isSelected : [])
                }
            }
        }
    }

    private var actions: some View {
        HStack(spacing: 8) {
            if let onRefine, CoverArtist.supportsPlaygroundSheet, !artist.candidates.isEmpty {
                Button("Refine", systemImage: "wand.and.sparkles") { if let selected { onRefine(selected) } }
                    .buttonStyle(CoverActionStyle(primary: false))
                    .disabled(selected == nil)
                    .help("Open Image Playground with this cover")
            }
            if offersPlayground && artist.candidates.isEmpty, let onOpenPlayground {
                Button("Open Image Playground", systemImage: "wand.and.sparkles", action: onOpenPlayground)
                    .buttonStyle(CoverActionStyle(primary: true))
                    .disabled(artist.isWorking)
            } else {
                Button("Try again", systemImage: "arrow.clockwise") { artist.tryAgain() }
                    .buttonStyle(CoverActionStyle(primary: false))
                    .disabled(artist.isWorking || artist.brief == nil)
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

private struct CoverChipStyle: ButtonStyle {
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
