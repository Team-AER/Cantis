import SwiftUI

/// Shown above the tab bar while the inline length and action row is scrolled out of view,
/// so the next step stays reachable with Style & lyrics or Advanced open.
struct MobileComposeDock: View {
    let action: MobileComposeAction
    let duration: MobilePreset
    let takesShortcut: Bool
    let run: () -> Void
    @Environment(\.dynamicTypeSize) private var typeSize

    private var summary: some View {
        HStack(spacing: 6) {
            Text("\(duration.rawValue)s").monospacedDigit()
            Text("·").foregroundStyle(.secondary).accessibilityHidden(true)
            Text(action.modelName).foregroundStyle(.secondary)
        }
        .font(.subheadline.weight(.semibold))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(duration.rawValue) seconds, \(action.modelName) model")
    }

    var body: some View {
        Group {
            if typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 10) {
                    summary
                    MobileComposeActionButton(action: action, fullWidth: true, takesShortcut: takesShortcut, run: run)
                }
                .padding(12)
                .frame(maxWidth: 520)
                .background(.regularMaterial, in: .rect(cornerRadius: 22))
                .overlay { RoundedRectangle(cornerRadius: 22).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
                .padding(.horizontal, 12)
                .padding(.vertical, 4)
                .frame(maxWidth: .infinity)
            } else {
                MobileStatusPill {
                    HStack(spacing: 12) {
                        summary.padding(.leading, 8)
                        Spacer(minLength: 8)
                        MobileComposeActionButton(action: action, takesShortcut: takesShortcut, run: run)
                    }
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compose-dock")
    }
}
