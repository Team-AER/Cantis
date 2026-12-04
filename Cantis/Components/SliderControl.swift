import SwiftUI

struct SliderControl: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let label: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    let unit: String
    var step: Double? = nil
    var warningThreshold: Double? = nil
    var warningMessage: String? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(label).font(.callout)
                Spacer()
                Text(verbatim: valueLabel)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(valueLabelStyle)
            }
            Group {
                if let step {
                    Slider(value: $value, in: range, step: step)
                } else {
                    Slider(value: $value, in: range)
                }
            }
            .tint(trackColor)
            .accessibilityLabel(label)
            .accessibilityValue(valueLabel)
            if isWarning, let warningMessage {
                Text(warningMessage)
                    .font(.caption2)
                    .foregroundStyle(.red)
                    .transition(.opacity)
            }
        }
        .animation(reduceMotion ? nil : .easeInOut(duration: 0.15), value: isWarning)
    }

    /// True only when this slider is wired to a memory-impacting threshold and
    /// the user has crossed it. Sliders without a `warningThreshold` never warn.
    private var isWarning: Bool {
        guard let warningThreshold else { return false }
        return value > warningThreshold
    }

    /// Interpolates from blue toward red **only for sliders that affect memory**
    /// (i.e. those given a `warningThreshold`). All other sliders inherit the
    /// system accent so they don't visually imply danger.
    private var trackColor: Color? {
        guard let warningThreshold else { return nil }
        let span = max(range.upperBound - warningThreshold, 0.0001)
        let t = min(max((value - warningThreshold) / span, 0), 1)
        // Blue (0.0, 0.48, 1.0) → Red (1.0, 0.23, 0.19) via a perceptual lerp.
        let r = 0.0 + (1.0 - 0.0) * t
        let g = 0.48 + (0.23 - 0.48) * t
        let b = 1.0 + (0.19 - 1.0) * t
        return Color(red: r, green: g, blue: b)
    }

    private var valueLabelStyle: AnyShapeStyle {
        if isWarning, let trackColor {
            return AnyShapeStyle(trackColor)
        }
        return AnyShapeStyle(.secondary)
    }

    private var valueLabel: String {
        if step == 1 && unit.isEmpty { return String(Int(value)) }
        if unit.isEmpty {
            return String(format: "%.2f", value)
        }
        return "\(Int(value)) \(unit)"
    }
}
