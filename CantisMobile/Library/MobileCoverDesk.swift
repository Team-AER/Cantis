import SwiftUI

/// A take page's cover desk, made of pieces each form factor places for itself:
///
/// - `MobileCoverCrate`: Apple Intelligence's candidates rising out of a crate and developing onto their sleeves as
///   they are drawn, with the idea they came from captioned beneath (`CoverCandidatePicker`).
/// - `MobileCoverGuidance`: the musician's steering, the style chips today, with room for the mood, palette, motif
///   and texture chips the guided cover engine brings, then Try again and Use cover. As a `.column` it is an
///   inspector beside the crate (iPad, an open iPhone Duo's second half); as a `.row` it sits under the crate in a
///   sheet (iPhone, a closed Duo).
///
/// Covers are made inside Cantis, in its own visual language; Apple's Image Playground sheet is never shown.
enum MobileCoverDesk {}

/// The crate and its caption.
struct MobileCoverCrate: View {
    let artist: CoverArtist
    @Binding var selection: CoverArtist.Candidate.ID?
    let use: (CoverArtist.Candidate) -> Void

    var body: some View {
        CoverCandidatePicker(artist: artist, selection: $selection, showsControls: false, onUse: use)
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
struct MobileCoverGuidance: View {
    enum Arrangement { case column, row }

    let artist: CoverArtist
    let selection: CoverArtist.Candidate.ID?
    let arrangement: Arrangement
    let use: (CoverArtist.Candidate) -> Void

    @Environment(\.dynamicTypeSize) private var typeSize

    private var selected: CoverArtist.Candidate? { artist.candidates.first { $0.id == selection } }

    var body: some View {
        switch arrangement {
        case .column:
            VStack(alignment: .leading, spacing: 22) {
                section("Style") { styleChips(vertical: true) }
                Spacer(minLength: 0)
                VStack(spacing: 10) { actions(fill: true) }
            }
            .frame(maxHeight: .infinity, alignment: .top)
        case .row:
            VStack(alignment: .leading, spacing: 16) {
                section("Style") { styleChips(vertical: typeSize.isAccessibilitySize) }
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 10) { actions(fill: false) }
                    VStack(spacing: 10) { actions(fill: true) }
                }
                .frame(maxWidth: .infinity)
            }
        }
    }

    private func section<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            Text(title)
                .font(.caption.weight(.semibold))
                .textCase(.uppercase)
                .tracking(0.8)
                .foregroundStyle(.secondary)
                .accessibilityAddTraits(.isHeader)
            content()
        }
    }

    @ViewBuilder private func styleChips(vertical: Bool) -> some View {
        if vertical {
            VStack(alignment: .leading, spacing: 8) { styleButtons(fill: true) }
        } else {
            ScrollView(.horizontal) {
                HStack(spacing: 8) { styleButtons(fill: false) }.padding(.vertical, 2)
            }
            .scrollIndicators(.hidden)
            .scrollClipDisabled()
        }
    }

    private func styleButtons(fill: Bool) -> some View {
        ForEach(artist.styles) { style in
            let chosen = style == artist.style
            Button {
                artist.change(style: style)
            } label: {
                Label(style.title, systemImage: style.systemImage)
                    .frame(maxWidth: fill ? .infinity : nil, alignment: .leading)
            }
            .buttonStyle(MobileCoverChipStyle(selected: chosen))
            .disabled(artist.brief == nil)
            .accessibilityAddTraits(chosen ? .isSelected : [])
            .accessibilityIdentifier("cover-style-\(style.id)")
        }
    }

    @ViewBuilder private func actions(fill: Bool) -> some View {
        Button {
            artist.tryAgain()
        } label: {
            Label("Try again", systemImage: "arrow.clockwise")
                .frame(maxWidth: fill ? .infinity : nil)
        }
        .buttonStyle(MobileStudioButtonStyle(.secondary))
        .disabled(artist.isWorking || artist.brief == nil)
        .accessibilityIdentifier("cover-try-again")
        Button {
            if let selected { use(selected) }
        } label: {
            Label("Use cover", systemImage: "checkmark")
                .frame(maxWidth: fill ? .infinity : nil)
        }
        .buttonStyle(MobileStudioButtonStyle(.primary))
        .disabled(selected == nil)
        .accessibilityIdentifier("cover-use")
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
                    ShareLink(item: cover, preview: SharePreview(title, image: Image(uiImage: UIImage(contentsOfFile: cover.path) ?? UIImage()))) {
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
