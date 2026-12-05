import SwiftUI

/// A take's cover being made, on its jacket in the player.
///
/// The jacket lifts out of the player's header and grows onto the stage with its record standing out. Apple
/// Intelligence art-directs the sleeve and Cantis's press fills the crate below; the caption sits between them in the
/// studio's serif italic, and the guidance chips steer the next pressing. Whichever candidate is chosen develops onto
/// the big jacket over the take's print, so the musician sees the sleeve as it will be. Use cover drops the crate
/// away, every other jacket for the take develops the cover, and the jacket settles back into the header wearing it.
/// Escape or the close button leaves the take as it was.
///
/// Where Image Playground draws the cover by hand (`CoverArtist.Route.playground`) it stands inline where the crate
/// would, in the same stage, under the same caption and steering; its Done develops the drawing onto the jacket.
///
/// Reduce Motion keeps the jacket in place: the stage cross-fades in and out and covers fade rather than develop.
struct TakeCoverStage: View {
    let track: GeneratedTrack
    let session: TakeCoverSession
    /// Shared with the player header's jacket, so the jacket travels between them.
    let jacket: Namespace.ID

    @Environment(StudioIntelligence.self) private var intelligence
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var width: CGFloat = 320

    private var artist: CoverArtist { intelligence.artist }
    private var choosing: Bool { session.phase == .choosing }

    private var chosen: CoverArtist.Candidate? {
        artist.candidates.first { $0.id == session.selection }
    }

    /// The jacket's side, leaving room on the right for the record standing out of it. Smaller while Image
    /// Playground needs the stage's height.
    private var side: CGFloat {
        if sideBySide { return min(196, (sideColumn - 24) / 1.32) }
        let largest: CGFloat = artist.route == .playground && choosing ? 132 : 196
        return max(110, min(largest, (width - 32) / 1.32))
    }

    /// Image Playground with the jacket, caption and steering in a column beside it, where the stage is wide enough
    /// (the player opens across the workspace while Image Playground draws); stacked under the jacket otherwise.
    private var sideBySide: Bool {
        choosing && artist.route == .playground && sideColumn >= 200
    }

    /// What's left beside Image Playground for the jacket, caption and steering.
    private var sideColumn: CGFloat {
        min(320, width - 2 * 10 - 16 - ImagePlaygroundSurface.macSize.width)
    }

    var body: some View {
        VStack(spacing: 14) {
            heading
            if sideBySide {
                HStack(alignment: .top, spacing: 16) {
                    VStack(spacing: 14) {
                        hero
                        CoverCandidatePicker(artist: artist, selection: Bindable(session).selection, showsCrate: false,
                                             onUse: intelligence.use, onCancel: intelligence.cancelCover)
                    }
                    .frame(width: sideColumn)
                    CoverCandidatePicker(artist: artist, selection: Bindable(session).selection, showsControls: false,
                                         showsCaption: false, onUse: intelligence.use, onCancel: intelligence.cancelCover)
                }
                .transition(.opacity)
            } else {
                hero
            }
            if sideBySide {
                EmptyView()
            } else if choosing {
                CoverCandidatePicker(artist: artist, selection: Bindable(session).selection, onUse: intelligence.use,
                                     onCancel: intelligence.cancelCover)
                    // The sleeves drop back into the crate as the chosen cover goes onto the take.
                    .transition(reduceMotion ? .opacity : .asymmetric(insertion: .opacity.combined(with: .offset(y: 18)),
                                                                      removal: .opacity.combined(with: .offset(y: 30))))
            } else if let caption = chosen?.spec.caption ?? artist.spec?.caption, !caption.isEmpty {
                Text(caption)
                    .font(.system(size: 15, design: .serif).italic())
                    .foregroundStyle(.secondary)
                    .multilineTextAlignment(.center)
                    .transition(.opacity)
            }
            if let problem = session.problem {
                Text(problem)
                    .font(.callout)
                    .foregroundStyle(StudioPalette.pink)
                    .fixedSize(horizontal: false, vertical: true)
                    .transition(.opacity)
            }
        }
        // Image Playground needs every point of the player's width it can get.
        .padding(artist.route == .playground && choosing ? 10 : 16)
        .frame(maxWidth: .infinity)
        .background(StudioPalette.backdrop, in: RoundedRectangle(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(StudioPalette.rule) }
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: session.phase)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: session.problem)
        .onChange(of: artist.candidates.first?.id) { _, first in
            // The first candidate is chosen until the musician picks another.
            if session.selection == nil || !artist.candidates.contains(where: { $0.id == session.selection }) {
                session.selection = first
            }
        }
        .onChange(of: artist.state) { _, state in
            // VoiceOver hears when the crate fills or the artist can't.
            guard choosing else { return }
            switch state {
            case .finished:
                let count = artist.candidates.count
                let caption = artist.spec?.caption ?? ""
                AccessibilityNotification.Announcement("\(count) \(count == 1 ? "cover" : "covers") ready. \(caption)").post()
            case .failed(let issue):
                AccessibilityNotification.Announcement("\(issue.title). \(issue.recovery ?? issue.message)").post()
            default:
                break
            }
        }
        .onExitCommand { if choosing { intelligence.cancelCover() } }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(session.replacing ? "New cover" : "Make cover")
    }

    private var heading: some View {
        HStack(alignment: .firstTextBaseline) {
            Text(choosing ? (session.replacing ? "A new cover" : "A cover for this take") : "Printing the cover")
                .font(.system(size: 17, weight: .medium, design: .serif).italic())
                .contentTransition(.opacity)
                .accessibilityAddTraits(.isHeader)
            Spacer(minLength: 8)
            if choosing {
                Button("Close", systemImage: "xmark") { intelligence.cancelCover() }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.plain)
                    .font(.system(size: 11, weight: .bold))
                    .foregroundStyle(.secondary)
                    .frame(width: 22, height: 22)
                    .background(Circle().fill(.white.opacity(0.07)))
                    .contentShape(Circle())
                    .help("Leave the cover as it was (Esc)")
                    .transition(.opacity)
            }
        }
    }

    /// The take's jacket, with the chosen candidate developing over its print or current cover.
    private var hero: some View {
        RecordSleeve(name: track.title, tags: track.tags, lifted: true, cover: track.coverURL)
            .overlay {
                // The preview sits exactly on the jacket's art, under its rim.
                // It stays as the cover goes onto the take, so the jacket never flickers back to the print.
                DevelopingCover(cover: chosen?.image, coverID: chosen?.id,
                                initialArrival: .develop, arrival: .develop) { Color.clear }
                    .clipShape(.rect(cornerRadius: side * 0.055))
                    .allowsHitTesting(false)
            }
            .frame(width: side, height: side)
            .sleeveShadow()
            .modifier(SharedJacket(namespace: jacket, enabled: !reduceMotion))
            // The record stands out to the right, so the pair is centred rather than the jacket.
            .offset(x: -side * 0.115)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 4)
            .accessibilityElement()
            .accessibilityLabel("Jacket")
            .accessibilityValue(chosen.map { "Showing \($0.spec.caption)" } ?? "Printed sleeve")
    }
}

/// The jacket's shared identity between the player header and the cover stage.
struct SharedJacket: ViewModifier {
    let namespace: Namespace.ID
    let enabled: Bool

    func body(content: Content) -> some View {
        if enabled {
            content.matchedGeometryEffect(id: "take-jacket", in: namespace)
        } else {
            content
        }
    }
}
