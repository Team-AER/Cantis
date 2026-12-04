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
                heading
            } else {
                ViewThatFits(in: .horizontal) {
                    masthead(artWidth: wide ? 206 : 126, artHeight: wide ? 116 : 88)
                    masthead(artWidth: wide ? 122 : 104, artHeight: wide ? 85 : 78)
                    heading
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var heading: some View {
        VStack(alignment: .leading, spacing: 10) {
            StudioTitle(lead: lead, accent: accent, size: wide ? regularTitle : compactTitle)
                .accessibilityLabel("\(lead) \(accent)")
                .accessibilityIdentifier("\(lead)-\(accent)heading")
            details
        }
        .fixedSize(horizontal: false, vertical: true)
    }

    private func masthead(artWidth: CGFloat, artHeight: CGFloat) -> some View {
        HStack(spacing: 8) {
            heading.fixedSize(horizontal: true, vertical: false)
            Spacer(minLength: 0)
            artwork.frame(width: artWidth, height: artHeight).accessibilityHidden(true)
        }
    }
}

/// Lives for this window's lifetime, including tab switches and size changes.
@MainActor @Observable
final class MobileSleeveSession {
    var hasPresented = false
}
