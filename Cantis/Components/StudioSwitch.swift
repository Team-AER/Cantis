import SwiftUI

// The studio's segmented controls share one look: a cobalt thumb sliding in a charcoal capsule. Switching what a
// view shows is a `StudioSwitch`, as Easy | Advanced, Takes | Recordings and Waveform | Spectrum. Picking a value is
// `StudioChips` (or `StudioChipTray` with `StudioChip`), as Length, Model and Schedule shift.
//
// Both draw their segments 23 pt tall but take clicks across a 28 pt band.

/// The capsule and thumb every segmented control draws.
enum StudioSegment {
    static let thumbHeight: CGFloat = 23
    static let thumb = StudioPalette.cobalt
    static let selectedText = Color.white
    static let text = Color(white: 0.77)
    static let font = Font.system(size: 12, weight: .semibold)
}

private struct StudioSegmentCapsule: ViewModifier {
    func body(content: Content) -> some View {
        content
            // 0.5 + 28 + 0.5 keeps the capsule at 29 pt with a 3 pt inset round a 23 pt thumb.
            .padding(.horizontal, 3)
            .padding(.vertical, 0.5)
            .background(Color(white: 0.1), in: Capsule())
            .overlay { Capsule().strokeBorder(StudioPalette.rule, lineWidth: 0.75) }
            .fixedSize()
    }
}

/// Switches what a view shows: a cobalt thumb that slides between segments in a charcoal capsule.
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

    var body: some View {
        HStack(spacing: 1) {
            ForEach(options, id: \.value) { option in
                segment(option)
            }
        }
        .modifier(StudioSegmentCapsule())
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
            .foregroundStyle(selected ? StudioSegment.selectedText : StudioSegment.text)
            .padding(.horizontal, option.icon == nil ? 12 : 10)
            .frame(height: MacStudioButtonStyle.height)
            .background {
                if selected {
                    Capsule()
                        .fill(StudioSegment.thumb)
                        .frame(height: StudioSegment.thumbHeight)
                        .matchedGeometryEffect(id: "thumb", in: thumb)
                }
            }
            .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(selected ? .isSelected : [])
    }
}

/// The charcoal capsule that holds a row of value chips.
struct StudioChipTray<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        HStack(spacing: 1) { content }
            .font(StudioSegment.font.monospacedDigit())
            .buttonStyle(.plain)
            .modifier(StudioSegmentCapsule())
    }
}

/// One value in a chip tray. The chosen chip's cobalt thumb slides between chips.
struct StudioChip<Label: View>: View {
    let selected: Bool
    let highlight: Namespace.ID
    let action: () -> Void
    @ViewBuilder let label: Label

    var body: some View {
        Button(action: action) {
            label
                .padding(.horizontal, 6)
                .foregroundStyle(selected ? StudioSegment.selectedText : StudioSegment.text)
                .frame(height: MacStudioButtonStyle.height)
                .background {
                    if selected {
                        Capsule()
                            .fill(StudioSegment.thumb)
                            .frame(height: StudioSegment.thumbHeight)
                            .matchedGeometryEffect(id: "chip", in: highlight)
                    }
                }
                .contentShape(Capsule())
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
