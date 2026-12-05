import SwiftUI

/// A small inked mark beside a name, such as the version Sounds uses or the model Settings has selected: an icon
/// and a word in the tint on a faint capsule of the same ink.
struct StudioMark: View {
    let title: String
    let systemImage: String
    var tint: Color = StudioPalette.ink

    var body: some View {
        Label(title, systemImage: systemImage)
            .labelStyle(.titleAndIcon)
            .font(.caption.weight(.semibold))
            .foregroundStyle(tint)
            .padding(.horizontal, 7).padding(.vertical, 2)
            .background(Capsule().fill(tint.opacity(0.14)))
            .overlay { Capsule().strokeBorder(tint.opacity(0.45), lineWidth: 0.75) }
            .fixedSize()
    }
}
