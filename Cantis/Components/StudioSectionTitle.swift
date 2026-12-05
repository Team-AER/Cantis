import SwiftUI

/// The title of a shelf or section, set in the serif italic the iPhone and iPad use for the same strings, so shelves
/// read as the studio's own voice. Form labels such as "Describe your music" stay in the sans.
struct StudioSectionTitle: View {
    let title: String

    init(_ title: String) {
        self.title = title
    }

    var body: some View {
        Text(title)
            .font(.system(.title2, design: .serif, weight: .medium).italic())
            .accessibilityAddTraits(.isHeader)
    }
}
