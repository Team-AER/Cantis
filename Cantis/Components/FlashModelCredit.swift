import SwiftUI

/// Informational caption for the Flash model card on Mac, iPhone and iPad.
struct FlashModelCredit: View {
    var body: some View {
        Link(destination: FlashCheckpoint.website) {
            Text("Model by \(Text("ACE Music").underline())")
                .font(.caption)
                .foregroundStyle(Color.secondary)
        }
        .accessibilityIdentifier("models-flash-credit")
    }
}
