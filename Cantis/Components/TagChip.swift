import SwiftUI

struct TagChip: View {
    let tag: String
    let selected: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 5) {
                Image(systemName: selected ? "checkmark" : "plus")
                    .contentTransition(.opacity)
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(selected ? StudioPalette.ink : .secondary)
                    .frame(width: 10)
                Text(tag).lineLimit(1)
            }
            .font(.callout.weight(.medium))
            .padding(.horizontal, 10).frame(height: 27)
            .background(Capsule().fill(selected ? StudioPalette.cobalt.opacity(0.2) : Color.white.opacity(0.045)))
            .overlay { Capsule().strokeBorder(selected ? StudioPalette.ink.opacity(0.72) : StudioPalette.rule, lineWidth: 0.75) }
            // The chip is drawn 27 pt tall but takes clicks across 28.
            .padding(.vertical, 0.5)
            .contentShape(.capsule)
        }
        .buttonStyle(Style())
        .accessibilityLabel(tag)
        .accessibilityAddTraits(selected ? .isSelected : [])
        .help(selected ? "Remove \(tag)" : "Add \(tag)")
    }

    private struct Style: ButtonStyle {
        @Environment(\.accessibilityReduceMotion) private var reduceMotion

        func makeBody(configuration: Configuration) -> some View {
            configuration.label
                .opacity(configuration.isPressed ? 0.74 : 1)
                .scaleEffect(configuration.isPressed && !reduceMotion ? 0.96 : 1)
                .animation(reduceMotion ? nil : StudioMotion.hover, value: configuration.isPressed)
        }
    }
}
