import SwiftUI

/// Mobile pages use the same title and instrument plates as the Mac studio.
struct MobileStudioHeader<Details: View, Artwork: View>: View {
    let lead: String
    let accent: String
    @ViewBuilder let details: Details
    @ViewBuilder let artwork: Artwork
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var type
    @ScaledMetric(relativeTo: .largeTitle) private var compactTitle: CGFloat = 40
    @ScaledMetric(relativeTo: .largeTitle) private var regularTitle: CGFloat = 54

    private var wide: Bool { sizeClass == .regular }

    var body: some View {
        Group {
            if type.isAccessibilitySize {
                heading()
            } else {
                ViewThatFits(in: .horizontal) {
                    masthead(artWidth: wide ? 206 : 126, artHeight: wide ? 116 : 88)
                    masthead(artWidth: wide ? 122 : 104, artHeight: wide ? 85 : 78)
                    // The sleeve is the studio's signature: a long title gives up a few points first.
                    masthead(artWidth: wide ? 122 : 96, artHeight: wide ? 85 : 72, titleScale: 0.88)
                    masthead(artWidth: wide ? 122 : 88, artHeight: wide ? 85 : 66, titleScale: 0.8)
                    heading()
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func heading(titleScale: CGFloat = 1) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            StudioTitle(lead: lead, accent: accent, size: (wide ? regularTitle : compactTitle) * titleScale)
                .accessibilityLabel("\(lead) \(accent)")
                .accessibilityIdentifier("\(lead)-\(accent)heading")
            details
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    private func masthead(artWidth: CGFloat, artHeight: CGFloat, titleScale: CGFloat = 1) -> some View {
        HStack(spacing: 8) {
            heading(titleScale: titleScale).fixedSize(horizontal: true, vertical: false)
            Spacer(minLength: 0)
            artwork.frame(width: artWidth, height: artHeight).accessibilityHidden(true)
        }
    }
}

/// Lives for this window's lifetime, including tab switches and size changes.
@MainActor @Observable
final class MobileSleeveSession {
    var hasPresented = false
    /// The take Compose is pressing on screen. Until Compose hands its sleeve over, Compose's take-ready pill waits.
    var pressing: UUID?
    /// A pressed take's sleeve on its way from Compose's pressing into the take-ready pill.
    var handoff: MobileSleeveHandoff?
}

/// A finished take's sleeve leaving Compose's pressing for the take-ready pill, in global coordinates. The
/// destination is known once the pill has been laid out.
struct MobileSleeveHandoff: Equatable {
    let id: UUID
    let title: String
    let tags: [String]
    let origin: CGRect
    var destination: CGRect?
    var landed = false
}
