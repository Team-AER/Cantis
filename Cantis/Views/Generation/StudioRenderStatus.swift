import SwiftUI

/// A render's phase, percentage and bar, which caption the pressing in the masthead. The row keeps its height
/// whether or not anything renders, so starting or ending a render never moves the page below it.
///
/// Same anatomy as the iPhone and iPad render page: the phase on the left, the percentage on the right, and a
/// 3 pt cobalt bar on a rule track beneath them.
struct StudioRenderStatus: View {
    /// The phase, such as "Composing", or nil when nothing renders.
    let phase: String?
    /// Progress through the whole render, from 0 to 1.
    let fraction: Double
    /// A render that stopped short keeps its words but greys its bar.
    var stopped = false
    /// Set inline on a control row: smaller words, tighter to the bar, so it sits within the row's height.
    var inline = false

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    static let barHeight: CGFloat = 3

    private var clamped: Double { min(max(fraction, 0), 1) }

    var body: some View {
        VStack(alignment: .leading, spacing: inline ? 5 : 8) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text(phase ?? " ")
                    .font(inline ? .caption.weight(.semibold) : .callout.weight(.semibold))
                    .contentTransition(.opacity)
                    .lineLimit(1)
                Spacer(minLength: 0)
                Text(clamped, format: .percent.precision(.fractionLength(0)))
                    .font((inline ? Font.caption : .callout).weight(.medium).monospacedDigit())
                    .foregroundStyle(.secondary)
                    .contentTransition(reduceMotion ? .opacity : .numericText(value: clamped))
                    .opacity(stopped ? 0 : 1)
            }
            GeometryReader { proxy in
                ZStack(alignment: .leading) {
                    Capsule().fill(StudioPalette.rule)
                    Capsule()
                        .fill(stopped ? Color.secondary : StudioPalette.cobalt)
                        .frame(width: proxy.size.width * clamped)
                }
            }
            .frame(height: Self.barHeight)
        }
        .opacity(phase == nil ? 0 : 1)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.progress, value: clamped)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: phase)
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.quick, value: stopped)
        .accessibilityElement(children: .ignore)
        .accessibilityHidden(phase == nil)
        .accessibilityLabel("Render progress")
        .accessibilityValue(phase.map { stopped ? $0 : "\($0), \(clamped.formatted(.percent.precision(.fractionLength(0))))" } ?? "")
    }
}
