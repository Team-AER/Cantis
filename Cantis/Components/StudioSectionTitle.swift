import SwiftUI

/// The title of a shelf or section, set like the page's other section headings ("Describe your music",
/// "Style & instruments").
struct StudioSectionTitle: View {
    let title: String

    init(_ title: String) {
        self.title = title
    }

    var body: some View {
        Text(title)
            .font(.title3.weight(.semibold))
            .accessibilityAddTraits(.isHeader)
    }
}
