import SwiftUI

/// The page heading every Mac destination shares. The title sits at the top of
/// a fixed-height band, so its baseline does not move between pages however
/// many detail rows a page adds beneath it.
struct StudioMasthead<Details: View, Artwork: View>: View {
    static var height: CGFloat { 150 }

    let lead: String
    let accent: String
    @ViewBuilder let details: Details
    @ViewBuilder let artwork: Artwork

    var body: some View {
        HStack(alignment: .top, spacing: 18) {
            VStack(alignment: .leading, spacing: 12) {
                StudioTitle(lead: lead, accent: accent, size: 46)
                details
            }
            .padding(.top, 8)
            .layoutPriority(1)
            Spacer(minLength: 0)
            artwork
                .frame(minWidth: 84, maxWidth: 300)
                .frame(height: Self.height)
                .accessibilityHidden(true)
        }
        // A band that only grows when the details wrap at narrow widths.
        .frame(minHeight: Self.height, alignment: .top)
    }
}
