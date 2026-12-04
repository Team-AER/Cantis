import SwiftUI

/// Studio actions share a silhouette with the Mac transport. Artwork and track lanes keep their own geometry.
struct MobileStudioButtonStyle: ButtonStyle {
    enum Emphasis { case primary, secondary }

    private let emphasis: Emphasis
    @Environment(\.isEnabled) private var isEnabled

    init(_ emphasis: Emphasis) { self.emphasis = emphasis }

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(.white)
            .multilineTextAlignment(.center)
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
            .frame(minWidth: 44, minHeight: 44)
            .background(emphasis == .primary ? StudioPalette.cobalt : .white.opacity(0.10), in: Capsule())
            .overlay {
                if emphasis == .secondary {
                    Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false)
                }
            }
            .contentShape(Capsule())
            .contentShape(.hoverEffect, Capsule())
            // Pointer highlight on iPad; touch input is unaffected.
            .hoverEffect(.highlight, isEnabled: isEnabled)
            .opacity(isEnabled ? (configuration.isPressed ? 0.72 : 1) : 0.45)
    }
}

struct MobileStudioSegments<Options: View>: View {
    @ViewBuilder let options: Options

    var body: some View {
        HStack(spacing: 1) { options }
            .padding(3)
            .background(Color(white: 0.10), in: Capsule())
            .overlay { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
            .accessibilityElement(children: .contain)
    }
}

struct MobileStudioSegmentStyle: ButtonStyle {
    let selected: Bool
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.subheadline.weight(selected ? .semibold : .medium))
            .foregroundStyle(selected ? .white : .white.opacity(0.76))
            .frame(minWidth: 44, minHeight: 44)
            .background(selected ? StudioPalette.cobalt : .clear, in: Capsule())
            .contentShape(Capsule())
            .contentShape(.hoverEffect, Capsule())
            .hoverEffect(.highlight)
            .opacity(configuration.isPressed ? 0.75 : 1)
            .animation(reduceMotion ? nil : .easeOut(duration: 0.16), value: selected)
    }
}
