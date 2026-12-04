import SwiftUI

/// Mute and Solo are states, not actions, so they never borrow the cobalt primary fill.
/// An active Mute reads as a pink outline and Solo as an ink outline, each over a faint tint of its colour.
struct MobileMixFlagStyle: ButtonStyle {
    enum Kind {
        case mute, solo

        var tint: Color { self == .mute ? StudioPalette.pink : StudioPalette.ink }

        func symbol(active: Bool) -> String {
            switch self {
            case .mute: active ? "speaker.slash.fill" : "speaker.slash"
            case .solo: "headphones"
            }
        }
    }

    let kind: Kind
    let active: Bool
    var circular = false
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .contentTransition(reduceMotion ? .opacity : .symbolEffect(.replace))
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(active ? kind.tint : .white)
            .multilineTextAlignment(.center)
            .padding(.horizontal, circular ? 0 : 16)
            .padding(.vertical, circular ? 0 : 8)
            .frame(minWidth: 44, minHeight: 44)
            .background(active ? kind.tint.opacity(0.16) : .white.opacity(0.10), in: Capsule())
            .overlay {
                Capsule()
                    .strokeBorder(active ? kind.tint : StudioPalette.rule, lineWidth: active ? 1.5 : 1)
                    .allowsHitTesting(false)
            }
            .contentShape(Capsule())
            .contentShape(.hoverEffect, Capsule())
            .hoverEffect(.highlight)
            .opacity(isEnabled ? (configuration.isPressed ? 0.72 : 1) : 0.45)
            // The state flips in place: tint, outline and symbol cross over together; the press answers at once.
            .animation(MobileStudioMotion.quick, value: active)
            .animation(MobileStudioMotion.press, value: configuration.isPressed)
    }
}
