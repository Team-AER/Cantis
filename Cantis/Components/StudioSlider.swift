import SwiftUI

/// Value mapping for `StudioSlider`. Kept free of views so stepping, detent snapping and fill can be tested.
struct StudioSliderScale: Equatable, Sendable {
    enum Fill: Equatable, Sendable {
        /// Grow from the lower bound, for unipolar values and time.
        case fromMinimum
        /// Grow away from the detent, so a centred pan or 0 dB gain shows no fill.
        case fromDetent
        case none
    }

    /// A drag that lands within this share of the range settles on the detent.
    static let defaultSnapTolerance = 0.02

    let range: ClosedRange<Double>
    let step: Double?
    let detent: Double?
    let snapTolerance: Double

    init(range: ClosedRange<Double>, step: Double? = nil, detent: Double? = nil,
         snapTolerance: Double = StudioSliderScale.defaultSnapTolerance) {
        self.range = range
        self.step = step.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
        self.detent = detent.flatMap { range.contains($0) ? $0 : nil }
        self.snapTolerance = snapTolerance.isFinite ? max(0, snapTolerance) : 0
    }

    var span: Double { range.upperBound - range.lowerBound }

    func clamped(_ value: Double) -> Double {
        guard value.isFinite else { return range.lowerBound }
        return min(range.upperBound, max(range.lowerBound, value))
    }

    func fraction(of value: Double) -> Double {
        guard span > 0 else { return 0 }
        return (clamped(value) - range.lowerBound) / span
    }

    func value(atFraction fraction: Double) -> Double {
        let position = fraction.isFinite ? min(1, max(0, fraction)) : 0
        return clamped(range.lowerBound + position * span)
    }

    /// Rounds to the nearest step counted from the lower bound.
    func stepped(_ value: Double) -> Double {
        let value = clamped(value)
        guard let step else { return value }
        let count = ((value - range.lowerBound) / step).rounded()
        let result = clamped(range.lowerBound + count * step)
        // Remove float drift so a step that lands on the detent reads as the detent.
        if let detent, abs(result - detent) < step * 1e-6 { return detent }
        return result
    }

    func snapped(_ value: Double) -> Double {
        guard let detent, span > 0, abs(value - detent) <= snapTolerance * span else { return value }
        return detent
    }

    /// The value for a pointer at `fraction` of the track: stepped, then pulled onto a nearby detent.
    func dragValue(atFraction fraction: Double) -> Double {
        snapped(stepped(value(atFraction: fraction)))
    }

    /// Keyboard and accessibility adjustment. Moves by whole steps (or 1% of the range) without snapping,
    /// so small offsets around the detent stay reachable.
    func nudged(_ value: Double, by count: Int) -> Double {
        let increment = step ?? span / 100
        guard increment > 0 else { return clamped(value) }
        return stepped(clamped(value) + Double(count) * increment)
    }

    /// The filled part of the track as fractions, or nil when nothing should be drawn.
    func fill(for value: Double, from origin: Fill) -> ClosedRange<Double>? {
        let position = fraction(of: value)
        switch origin {
        case .none:
            return nil
        case .fromMinimum:
            return position > 0 ? 0...position : nil
        case .fromDetent:
            guard let detent else { return position > 0 ? 0...position : nil }
            let anchor = fraction(of: detent)
            guard abs(position - anchor) > 1e-9 else { return nil }
            return min(position, anchor)...max(position, anchor)
        }
    }

    func isAtDetent(_ value: Double) -> Bool {
        guard let detent else { return false }
        return abs(value - detent) < 1e-9
    }

    /// True when a change lands on the detent or passes over it. Leaving the detent is silent.
    func reachesDetent(from old: Double, to new: Double) -> Bool {
        guard let detent, old != new, !isAtDetent(old) else { return false }
        if isAtDetent(new) { return true }
        return (old < detent) != (new < detent)
    }
}

/// The studio's printed slider: a hairline track, an optional single detent tick and a thin thumb.
/// `.time` draws the pink playback cursor used wherever the value is a position in audio.
struct StudioSlider: View {
    enum Style { case level, time }

    private let label: String
    @Binding private var value: Double
    private let scale: StudioSliderScale
    private let fillOrigin: StudioSliderScale.Fill
    private let style: Style
    private let resetValue: Double?
    private let valueText: String
    private let tint: Color?
    private let identifier: String?
    private let height: CGFloat?
    private let trackInset: CGFloat?
    private let onEditingChanged: (Bool) -> Void

    @Environment(\.isEnabled) private var isEnabled
    @ScaledMetric(relativeTo: .body) private var thumbHeight: CGFloat = StudioSlider.baseThumbHeight
    @State private var drag: DragState?
    @State private var detentHits = 0

    private struct DragState {
        var offset: CGFloat = 0
        var adjusting = false
        var ignored = false
    }

    #if os(iOS)
    private static let minimumHeight: CGFloat = 44
    private static let baseThumbHeight: CGFloat = 22
    private static let detentHeight: CGFloat = 12
    #else
    private static let minimumHeight: CGFloat = 22
    private static let baseThumbHeight: CGFloat = 16
    private static let detentHeight: CGFloat = 10
    #endif
    private static let grabRadius: CGFloat = 22

    /// - Parameters:
    ///   - detent: A single rest value drawn as a tick. Drags snap to it and touch devices tap lightly on reaching it.
    ///   - resetValue: Double-tap or double-click target. Defaults to the detent.
    ///   - valueText: Spoken value, including its unit.
    ///   - height: Overrides the control's height, for hosts such as a timeline ruler.
    ///   - trackInset: Draws the track this far above the bottom edge instead of centred.
    init(_ label: String, value: Binding<Double>, in range: ClosedRange<Double>, step: Double? = nil,
         detent: Double? = nil, fill: StudioSliderScale.Fill = .fromMinimum, style: Style = .level,
         resetValue: Double? = nil, valueText: String, tint: Color? = nil, identifier: String? = nil,
         height: CGFloat? = nil, trackInset: CGFloat? = nil,
         onEditingChanged: @escaping (Bool) -> Void = { _ in }) {
        self.label = label
        _value = value
        scale = StudioSliderScale(range: range, step: step, detent: detent)
        fillOrigin = fill
        self.style = style
        self.resetValue = resetValue ?? scale.detent
        self.valueText = valueText
        self.tint = tint
        self.identifier = identifier
        self.height = height
        self.trackInset = trackInset
        self.onEditingChanged = onEditingChanged
    }

    var body: some View {
        GeometryReader { bounds in
            track(in: bounds.size)
                .contentShape(Rectangle())
                .simultaneousGesture(dragGesture(width: bounds.size.width))
        }
        .frame(height: height ?? max(Self.minimumHeight, thumbHeight + 8))
        .frame(minWidth: 44)
        .opacity(isEnabled ? 1 : 0.45)
        .modifier(ResetOnDoubleTap(enabled: resetValue != nil && style == .level, action: reset))
        .focusable(isEnabled)
        .onKeyPress(keys: [.leftArrow, .rightArrow, .upArrow, .downArrow]) { press in
            guard isEnabled else { return .ignored }
            let direction = press.key == .leftArrow || press.key == .downArrow ? -1 : 1
            let count = press.modifiers.contains(.option) || press.modifiers.contains(.shift) ? 10 : 1
            commit(scale.nudged(value, by: direction * count))
            return .handled
        }
        #if os(iOS)
        .sensoryFeedback(.impact(weight: .light), trigger: detentHits)
        #endif
        .environment(\.layoutDirection, .leftToRight)
        .accessibilityRepresentation { representation }
    }

    @ViewBuilder private var representation: some View {
        let binding = Binding(get: { scale.clamped(value) }, set: { value = scale.stepped($0) })
        Group {
            if let step = scale.step {
                Slider(value: binding, in: scale.range, step: step, onEditingChanged: onEditingChanged) { Text(label) }
            } else {
                Slider(value: binding, in: scale.range, onEditingChanged: onEditingChanged) { Text(label) }
            }
        }
        .accessibilityLabel(label)
        .accessibilityValue(valueText)
        .modifier(OptionalIdentifier(identifier: identifier))
    }

    private func track(in size: CGSize) -> some View {
        let y = trackInset.map { size.height - $0 } ?? size.height / 2
        let width = size.width
        let x = thumbX(scale.fraction(of: value), width: width)
        let accent = tint ?? (style == .time ? StudioPalette.pink : StudioPalette.cobalt)
        return ZStack(alignment: .topLeading) {
            Capsule()
                .fill(StudioPalette.rule)
                .frame(width: width, height: 2)
                .position(x: width / 2, y: y)
            if let filled = scale.fill(for: value, from: fillOrigin) {
                let start = filled.lowerBound * width
                let length = max(2, (filled.upperBound - filled.lowerBound) * width)
                Capsule()
                    .fill(style == .time ? accent.opacity(0.45) : accent)
                    .frame(width: length, height: 2)
                    .position(x: start + length / 2, y: y)
            }
            if let detent = scale.detent {
                Rectangle()
                    .fill(.white.opacity(0.5))
                    .frame(width: 1, height: Self.detentHeight)
                    .position(x: thumbX(scale.fraction(of: detent), width: width), y: y)
            }
            RoundedRectangle(cornerRadius: 1.5)
                .fill(style == .time ? accent : .white)
                .frame(width: style == .time ? 2 : 3, height: thumbHeight)
                .shadow(color: .black.opacity(0.55), radius: 1.5)
                .position(x: x, y: y)
        }
        .frame(width: width, height: size.height)
    }

    private func thumbX(_ fraction: Double, width: CGFloat) -> CGFloat {
        let inset: CGFloat = style == .time ? 1 : 1.5
        guard width > 2 * inset else { return width / 2 }
        return min(width - inset, max(inset, fraction * width))
    }

    private func dragGesture(width: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: style == .time ? 0 : 2)
            .onChanged { gesture in
                guard isEnabled, width > 0 else { return }
                var state = drag ?? DragState()
                let dx = abs(gesture.translation.width)
                let dy = abs(gesture.translation.height)
                if !state.adjusting && !state.ignored {
                    // A vertical swipe belongs to the surrounding scroll view.
                    if style == .level, dy > dx { state.ignored = true }
                    else {
                        let thumb = thumbX(scale.fraction(of: value), width: width)
                        if style == .level, abs(gesture.startLocation.x - thumb) <= Self.grabRadius {
                            state.offset = thumb - gesture.startLocation.x
                        }
                        state.adjusting = true
                        onEditingChanged(true)
                    }
                }
                drag = state
                guard state.adjusting, style == .level || dx >= dy else { return }
                let fraction = Double((gesture.location.x + state.offset) / width)
                let next = style == .time ? scale.stepped(scale.value(atFraction: fraction)) : scale.dragValue(atFraction: fraction)
                set(next)
            }
            .onEnded { _ in
                let adjusting = drag?.adjusting == true
                drag = nil
                if adjusting { onEditingChanged(false) }
            }
    }

    private func set(_ next: Double) {
        guard next != value else { return }
        if scale.reachesDetent(from: value, to: next) { detentHits &+= 1 }
        value = next
    }

    private func commit(_ next: Double) {
        guard next != value else { return }
        onEditingChanged(true)
        set(next)
        onEditingChanged(false)
    }

    private func reset() {
        guard isEnabled, let resetValue else { return }
        commit(scale.clamped(resetValue))
    }
}

private struct ResetOnDoubleTap: ViewModifier {
    let enabled: Bool
    let action: () -> Void

    func body(content: Content) -> some View {
        if enabled {
            content.onTapGesture(count: 2, perform: action)
        } else {
            content
        }
    }
}

private struct OptionalIdentifier: ViewModifier {
    let identifier: String?

    func body(content: Content) -> some View {
        if let identifier {
            content.accessibilityIdentifier(identifier)
        } else {
            content
        }
    }
}
