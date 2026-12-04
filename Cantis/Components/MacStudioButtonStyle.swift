import SwiftUI

/// Pointer-sized capsules for the Mac studio. Each page has one cobalt primary
/// action, the control that moves the musician forward. Secondary actions sit
/// beside it in charcoal.
struct MacStudioButtonStyle: ButtonStyle {
    enum Emphasis { case primary, secondary }

    static let height: CGFloat = 28

    private let emphasis: Emphasis

    init(_ emphasis: Emphasis) { self.emphasis = emphasis }

    func makeBody(configuration: Configuration) -> some View {
        MacStudioButton(configuration: configuration, emphasis: emphasis)
    }
}

private struct MacStudioButton: View {
    let configuration: ButtonStyleConfiguration
    let emphasis: MacStudioButtonStyle.Emphasis
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var hovered = false

    private var fill: Color {
        switch emphasis {
        case .primary: StudioPalette.cobalt
        case .secondary: Color(white: hovered && isEnabled ? 0.2 : 0.155)
        }
    }

    var body: some View {
        configuration.label
            .labelStyle(.titleAndIcon)
            .font(.system(size: 13, weight: .semibold))
            .foregroundStyle(.white)
            .lineLimit(1)
            .padding(.horizontal, 14)
            .frame(minWidth: 44, minHeight: MacStudioButtonStyle.height)
            .background {
                Capsule().fill(fill)
                if emphasis == .primary && hovered && isEnabled {
                    Capsule().fill(.white.opacity(0.1))
                }
            }
            .overlay {
                if emphasis == .secondary {
                    Capsule().strokeBorder(StudioPalette.rule, lineWidth: 0.7).allowsHitTesting(false)
                }
            }
            .contentShape(Capsule())
            .opacity(isEnabled ? (configuration.isPressed ? 0.72 : 1) : 0.45)
            .onHover { hovered = $0 }
            .animation(reduceMotion ? nil : .easeOut(duration: 0.12), value: hovered)
    }
}

extension ButtonStyle where Self == MacStudioButtonStyle {
    /// The single forward action on a page.
    static var studioPrimary: MacStudioButtonStyle { MacStudioButtonStyle(.primary) }
    /// A supporting action beside the primary one.
    static var studioSecondary: MacStudioButtonStyle { MacStudioButtonStyle(.secondary) }
}
