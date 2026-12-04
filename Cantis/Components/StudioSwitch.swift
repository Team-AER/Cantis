import SwiftUI

// The studio's two segmented controls follow one rule. Switching what a view shows is a `StudioSwitch`: a paper
// thumb sliding in a charcoal capsule, as Easy | Advanced, Takes | Recordings and Waveform | Spectrum. Picking a
// value is `StudioChips`: cobalt chips in a quiet tray, as Length and Schedule shift.
//
// Both draw their segments 23 and 25 pt tall but take clicks across a 28 pt band.

/// Switches what a view shows: a paper thumb that slides between segments in a charcoal capsule.
struct StudioSwitch<Value: Hashable>: View {
    struct Option {
        let value: Value
        let title: String
        var icon: String? = nil
    }

    let label: String
    let options: [Option]
    @Binding var selection: Value
    var fontSize: CGFloat = 12

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var thumb

    /// The drawn height of a segment and its thumb.
    private static var segmentHeight: CGFloat { 23 }

    var body: some View {
        HStack(spacing: 1) {
            ForEach(options, id: \.value) { option in
                segment(option)
            }
        }
        // 0.5 + 28 + 0.5 keeps the capsule at the 29 pt it was drawn with a 3 pt inset round a 23 pt segment.
        .padding(.horizontal, 3)
        .padding(.vertical, 0.5)
        .background(Color(white: 0.1), in: Capsule())
        .overlay { Capsule().strokeBorder(StudioPalette.rule, lineWidth: 0.75) }
        .fixedSize()
        .animation(reduceMotion ? nil : StudioMotion.select, value: selection)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(label)
    }

    private func segment(_ option: Option) -> some View {
        let selected = option.value == selection
        return Button {
            selection = option.value
        } label: {
            Group {
                if let icon = option.icon {
                    Label(option.title, systemImage: icon)
                } else {
                    Text(option.title)
                }
            }
            .font(.system(size: fontSize, weight: .semibold))
            .foregroundStyle(selected ? Color.black : Color(white: 0.77))
            .padding(.horizontal, option.icon == nil ? 12 : 10)
            .frame(height: MacStudioButtonStyle.height)
            .background {
                if selected {
                    Capsule()
                        .fill(Color(white: 0.93))
                        .frame(height: Self.segmentHeight)
                        .matchedGeometryEffect(id: "thumb", in: thumb)
                }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

/// The quiet tray that holds a row of value chips.
struct StudioChipTray<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        HStack(spacing: 1) { content }
            .font(.caption.weight(.medium).monospacedDigit())
            .buttonStyle(.plain)
            // 0.5 + 28 + 0.5 keeps the tray at the 29 pt it was drawn with a 2 pt inset round a 25 pt chip.
            .padding(.horizontal, 2)
            .padding(.vertical, 0.5)
            .background(RoundedRectangle(cornerRadius: 6).fill(.white.opacity(0.06)))
            .fixedSize()
    }
}

/// One value in a chip tray. The chosen chip's cobalt highlight slides between chips.
struct StudioChip<Label: View>: View {
    let selected: Bool
    let highlight: Namespace.ID
    let action: () -> Void
    @ViewBuilder let label: Label

    /// The drawn height of a chip's highlight.
    private static var chipHeight: CGFloat { 25 }

    var body: some View {
        Button(action: action) {
            label
                .frame(height: MacStudioButtonStyle.height)
                .background {
                    if selected {
                        RoundedRectangle(cornerRadius: 4)
                            .fill(StudioPalette.cobalt.opacity(0.52))
                            .frame(height: Self.chipHeight)
                            .matchedGeometryEffect(id: "chip", in: highlight)
                    }
                }
                .contentShape(.rect)
        }
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

/// Picks one value from a short list of cobalt chips.
struct StudioChips<Value: Hashable>: View {
    let label: String
    let options: [Value]
    @Binding var selection: Value
    let title: (Value) -> String

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var highlight

    var body: some View {
        StudioChipTray {
            ForEach(options, id: \.self) { value in
                StudioChip(selected: value == selection, highlight: highlight) {
                    selection = value
                } label: {
                    Text(title(value)).frame(minWidth: 28).padding(.horizontal, 5)
                }
            }
        }
        .animation(reduceMotion ? nil : StudioMotion.select, value: selection)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(label)
    }
}
