import SwiftUI

/// One expert control on the studio panel: a name, a one-line helper and the control.
/// Menus and fields sit beside the text; sliders and steppers run full width below it.
struct MobileAdvancedRow<Control: View>: View {
    enum Placement { case trailing, below }

    let title: String
    let helper: String
    var value: String?
    var placement: Placement = .trailing
    @ViewBuilder let control: Control
    @Environment(\.dynamicTypeSize) private var typeSize

    private var text: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .firstTextBaseline) {
                Text(title).font(.subheadline.weight(.semibold))
                if let value {
                    Spacer(minLength: 8)
                    Text(value)
                        .font(.subheadline.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            Text(helper)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
    }

    var body: some View {
        Group {
            if placement == .below || typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 6) {
                    text
                    control.frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
                }
            } else {
                HStack(spacing: 12) {
                    text.frame(maxWidth: .infinity, alignment: .leading)
                    control.frame(minHeight: 44)
                }
            }
        }
        .padding(.vertical, 10)
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// The panel the Advanced rows sit on, matching the audio source card.
struct MobileAdvancedPanel<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Group(subviews: content) { rows in
                ForEach(Array(rows.enumerated()), id: \.offset) { index, row in
                    if index > 0 {
                        Rectangle().fill(StudioPalette.rule).frame(height: 1 / 2).accessibilityHidden(true)
                    }
                    row
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 4)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
        .overlay {
            RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule).allowsHitTesting(false)
        }
    }
}
