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
            .contentShape(.capsule)
        }
        .buttonStyle(Style(selected: selected))
        .accessibilityLabel(tag)
        .accessibilityAddTraits(selected ? .isSelected : [])
        .help(selected ? "Remove \(tag)" : "Add \(tag)")
    }

    private struct Style: ButtonStyle {
        @Environment(\.accessibilityReduceMotion) private var reduceMotion
        var selected: Bool

        func makeBody(configuration: Configuration) -> some View {
            configuration.label
                .background(Capsule().fill(selected ? StudioPalette.cobalt.opacity(0.2) : Color.white.opacity(0.045)))
                .overlay { Capsule().strokeBorder(selected ? StudioPalette.ink.opacity(0.72) : StudioPalette.rule) }
                .opacity(configuration.isPressed ? 0.74 : 1)
                .scaleEffect(configuration.isPressed && !reduceMotion ? 0.96 : 1)
                .animation(reduceMotion ? nil : .easeOut(duration: 0.12), value: configuration.isPressed)
        }
    }
}
