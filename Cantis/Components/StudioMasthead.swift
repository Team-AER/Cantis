import SwiftUI

/// The page heading every Mac destination shares. The title sits at the top of
/// a fixed-height band on one line, so its baseline does not move between pages
/// however many detail rows a page adds beneath it.
struct StudioMasthead<Details: View, Artwork: View>: View {
    static var height: CGFloat { 150 }
    /// Below this width the artwork gives its room to the title.
    private static var artworkMinimumWidth: CGFloat { 560 }

    let lead: String
    let accent: String
    @ViewBuilder let details: Details
    @ViewBuilder let artwork: Artwork

    @State private var showsArtwork = true

    var body: some View {
        HStack(alignment: .top, spacing: 18) {
            VStack(alignment: .leading, spacing: 12) {
                StudioTitle(lead: lead, accent: accent, size: 46)
                    .lineLimit(1)
                    .minimumScaleFactor(0.6)
                details
            }
            .padding(.top, 8)
            .layoutPriority(1)
            Spacer(minLength: 0)
            if showsArtwork {
                artwork
                    .frame(minWidth: 84, maxWidth: 300)
                    .frame(height: Self.height)
                    .accessibilityHidden(true)
            }
        }
        // The band never shrinks, so the content below starts at the same place
        // on every page. It only grows if a page's details wrap in a narrow window.
        .frame(maxWidth: .infinity, minHeight: Self.height, alignment: .topLeading)
        .onGeometryChange(for: Bool.self) { $0.size.width >= Self.artworkMinimumWidth } action: { showsArtwork = $0 }
    }
}
