import SwiftUI

/// The page heading every Mac destination shares. The title sits at the top of
/// a fixed-height band on one line, so its baseline does not move between pages
/// however many detail rows a page adds beneath it.
struct StudioMasthead<Details: View, Artwork: View>: View {
    static var height: CGFloat { 150 }
    /// The artwork takes about a third of the band, between a legible minimum and its full width.
    private static var artworkShare: CGFloat { 0.32 }
    private static var artworkMinimum: CGFloat { 120 }
    private static var artworkMaximum: CGFloat { 300 }
    private static var spacing: CGFloat { 18 }
    /// The room the title and its controls keep beside the artwork. They wrap beneath the title to fit it.
    private static var detailsMinimum: CGFloat { 340 }
    /// Below this width the artwork fades out and gives its room to the title, rather than shrinking to a remnant.
    private static var artworkMinimumWidth: CGFloat { detailsMinimum + spacing + artworkMinimum }

    let lead: String
    let accent: String
    @ViewBuilder let details: Details
    @ViewBuilder let artwork: Artwork

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    /// The band's width, or nil before it is first measured.
    @State private var width: CGFloat?

    private var showsArtwork: Bool { (width ?? .infinity) >= Self.artworkMinimumWidth }

    private var artworkWidth: CGFloat {
        let share = ((width ?? 0) - Self.spacing) * Self.artworkShare
        return min(Self.artworkMaximum, max(Self.artworkMinimum, share))
    }

    var body: some View {
        HStack(alignment: .top, spacing: Self.spacing) {
            VStack(alignment: .leading, spacing: 12) {
                StudioTitle(lead: lead, accent: accent, size: 46)
                    .lineLimit(1)
                    .minimumScaleFactor(0.6)
                details
            }
            .padding(.top, 8)
            .frame(maxWidth: .infinity, alignment: .leading)
            if showsArtwork {
                artwork
                    .frame(width: artworkWidth, height: Self.height)
                    .accessibilityHidden(true)
                    .transition(.opacity)
            }
        }
        // The band never shrinks, so the content below starts at the same place
        // on every page. It only grows if a page's details wrap in a narrow window.
        .frame(maxWidth: .infinity, minHeight: Self.height, alignment: .topLeading)
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { measured in
            // The first measurement settles the layout without a fade.
            var transaction = Transaction()
            transaction.disablesAnimations = width == nil
            withTransaction(transaction) { width = measured }
        }
        .animation(reduceMotion ? nil : StudioMotion.layout, value: showsArtwork)
    }
}
