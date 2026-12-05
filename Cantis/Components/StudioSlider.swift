import SwiftUI
#if os(macOS)
import AppKit
#endif

/// Value mapping for `StudioSlider`. Kept free of views so stepping, detent snapping and fill can be tested.
struct StudioSliderScale: Equatable, Sendable {
    enum Fill: Equatable, Sendable {
        /// Grow from the lower bound, for unipolar values and time.
        case fromMinimum
        /// Grow away from the detent, so a centred pan or 0 dB gain shows no fill.
        case fromDetent
        case none
    }

    /// A drag within this many points of the detent settles on it.
    static let capturePoints = 3.0
    /// Once settled, the pointer must move this far before the value leaves the detent,
    /// so the detent cannot chatter (and repeat its haptic) at the boundary.
    static let releasePoints = 6.0

    let range: ClosedRange<Double>
    let step: Double?
    let detent: Double?

    init(range: ClosedRange<Double>, step: Double? = nil, detent: Double? = nil) {
        self.range = range
        self.step = step.flatMap { $0.isFinite && $0 > 0 ? $0 : nil }
        self.detent = detent.flatMap { range.contains($0) ? $0 : nil }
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

    /// How far from the detent, in value units, a drag is held on it. The window is a few points of
    /// track, never wider than a step, so the values one step either side of the detent stay reachable.
    func snapWindow(trackLength: Double, holding: Bool) -> Double {
        guard detent != nil, trackLength.isFinite, trackLength > 0, span > 0 else { return 0 }
        var window = (holding ? Self.releasePoints : Self.capturePoints) / trackLength * span
        if let step { window = min(window, step * (holding ? 0.75 : 0.5)) }
        return window
    }

    /// The value for a pointer at `fraction` of a track `trackLength` points long. A pointer close to the
    /// detent settles on it; one already settled there stays until it moves past the wider release window.
    func dragValue(atFraction fraction: Double, trackLength: Double, from current: Double) -> Double {
        let raw = value(atFraction: fraction)
        if let detent, abs(raw - detent) <= snapWindow(trackLength: trackLength, holding: isAtDetent(current)) {
            return detent
        }
        return stepped(raw)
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

#if os(macOS)
/// Resolves clicks on a Mac level slider that resets on double-click. A click that does not move waits out the
/// double-click interval before it sets the value, so a double-click is one edit from the value before it to the
/// reset value and the level never jumps to where the first click landed.
struct StudioSliderClicks: Equatable, Sendable {
    enum Step: Equatable, Sendable {
        case none
        /// The pointer moved far enough to drag: the value follows it from here.
        case follow
        /// The second press of a double-click.
        case reset
    }

    /// Movement, in points, that turns a press into a drag.
    static let slop = 2.0

    private enum Phase: Equatable, Sendable {
        case idle
        case pressed
        case following
        /// The second press of a double-click, which ignores the rest of its movement.
        case resetting
        /// A click released without moving, waiting to learn whether a second click follows.
        case waiting(releasedAt: Double)
    }

    private var phase = Phase.idle

    mutating func press(at time: Double, interval: Double) -> Step {
        if case .waiting(let released) = phase, time - released <= interval {
            phase = .resetting
            return .reset
        }
        phase = .pressed
        return .none
    }

    mutating func move(by distance: Double) -> Step {
        switch phase {
        case .following:
            return .follow
        case .pressed where distance >= Self.slop:
            phase = .following
            return .follow
        default:
            return .none
        }
    }

    /// Returns true when the released click now waits to set its value.
    mutating func release(at time: Double) -> Bool {
        guard phase == .pressed else {
            phase = .idle
            return false
        }
        phase = .waiting(releasedAt: time)
        return true
    }

    /// Returns true, once, when a waiting click has outlasted the double-click interval and should set its value.
    mutating func lapse(at time: Double, interval: Double) -> Bool {
        guard case .waiting(let released) = phase, time - released > interval else { return false }
        phase = .idle
        return true
    }
}
#endif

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
    @Environment(\.layoutDirection) private var layoutDirection
    @ScaledMetric(relativeTo: .body) private var thumbHeight: CGFloat = StudioSlider.baseThumbHeight
    @State private var drag: DragState?
    #if os(macOS)
    @State private var clicks = StudioSliderClicks()
    /// Where a click that is waiting out the double-click interval will set the value.
    @State private var waitingClick: (x: CGFloat, width: CGFloat)?
    #endif
    @State private var detentHits = 0
    /// Resets when the gesture ends or is cancelled, so an interrupted drag still closes its edit.
    @GestureState private var touching = false

    private struct DragState {
        var startX: CGFloat = 0
        var lastX: CGFloat = 0
        var width: CGFloat = 0
        var adjusting = false
        var ignored = false
    }

    /// Like the system slider, the minimum sits at the trailing edge in right-to-left layouts.
    private var mirrored: Bool { layoutDirection == .rightToLeft }
    #if os(macOS)
    /// A click sets a level where it lands and the value follows the pointer from there, as the system slider does.
    private static let levelDragThreshold: CGFloat = 0
    private static let levelFollowsPointer = true
    #else
    /// Level drags must travel this far first, so a vertical scroll that starts on the row never moves the value.
    /// They then move relative to the thumb, so touching beside it never jumps the value.
    private static let levelDragThreshold: CGFloat = 8
    private static let levelFollowsPointer = false
    #endif

    #if os(iOS)
    private static let minimumHeight: CGFloat = 44
    private static let baseThumbHeight: CGFloat = 22
    private static let detentHeight: CGFloat = 12
    #else
    private static let minimumHeight: CGFloat = 22
    private static let baseThumbHeight: CGFloat = 16
    private static let detentHeight: CGFloat = 10
    #endif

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
        #if os(iOS)
        .modifier(ResetOnDoubleTap(enabled: resets, action: reset))
        #endif
        // Keyboard focus only: a click must not take focus from the surrounding row (and its ⌘Z).
        .focusable(isEnabled, interactions: .activate)
        .onKeyPress(keys: [.leftArrow, .rightArrow, .upArrow, .downArrow]) { press in
            guard isEnabled else { return .ignored }
            let towardsLeft = press.key == .leftArrow
            let direction = press.key == .downArrow || (towardsLeft != mirrored && press.key != .upArrow) ? -1 : 1
            let count = press.modifiers.contains(.option) || press.modifiers.contains(.shift) ? 10 : 1
            commit(scale.nudged(value, by: direction * count))
            return .handled
        }
        .onChange(of: touching) { _, active in
            if !active { finishDrag() }
        }
        #if os(iOS)
        .sensoryFeedback(.impact(weight: .light), trigger: detentHits)
        #endif
        // Drawing and gestures use physical coordinates; `mirrored` flips the value axis instead.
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
        let accent = tint ?? (style == .time ? StudioPalette.pink : StudioPalette.ink)
        return ZStack(alignment: .topLeading) {
            Capsule()
                .fill(.white.opacity(0.17))
                .frame(width: width, height: 2)
                .position(x: width / 2, y: y)
            if let filled = scale.fill(for: value, from: fillOrigin) {
                let ends = [screen(filled.lowerBound), screen(filled.upperBound)]
                let start = (ends.min() ?? 0) * width
                let length = max(2, abs(ends[1] - ends[0]) * width)
                Capsule()
                    .fill(style == .time ? accent.opacity(0.45) : accent)
                    .frame(width: length, height: 3)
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

    /// Maps a value fraction to a left-to-right screen fraction, and back.
    private func screen(_ fraction: Double) -> Double { mirrored ? 1 - fraction : fraction }

    private func thumbX(_ fraction: Double, width: CGFloat) -> CGFloat {
        let inset: CGFloat = style == .time ? 1 : 1.5
        guard width > 2 * inset else { return width / 2 }
        return min(width - inset, max(inset, screen(fraction) * width))
    }

    private func dragGesture(width: CGFloat) -> some Gesture {
        DragGesture(minimumDistance: style == .time ? 0 : Self.levelDragThreshold)
            .updating($touching) { _, touching, _ in touching = true }
            .onChanged { gesture in
                guard isEnabled, width > 0 else { return }
                #if os(macOS)
                if resets {
                    clickResettable(gesture, width: width)
                    return
                }
                #endif
                var state = drag ?? DragState()
                let dx = abs(gesture.translation.width)
                let dy = abs(gesture.translation.height)
                if !state.adjusting && !state.ignored {
                    // A vertical swipe belongs to the surrounding scroll view.
                    if style == .level, dy > dx { state.ignored = true }
                    else {
                        state.startX = thumbX(scale.fraction(of: value), width: width)
                        state.adjusting = true
                        onEditingChanged(true)
                    }
                }
                drag = state
                guard state.adjusting, style == .level || dx >= dy else { return }
                // The playback cursor follows the finger, so a tap on the ruler seeks there. Levels do the same
                // under a pointer, and move relative to the thumb under a finger.
                let followsPointer = style == .time || Self.levelFollowsPointer
                let x = followsPointer ? gesture.location.x : state.startX + gesture.translation.width
                let fraction = screen(Double(x / width))
                let next = style == .time
                    ? scale.stepped(scale.value(atFraction: fraction))
                    : scale.dragValue(atFraction: fraction, trackLength: Double(width), from: value)
                set(next)
            }
            .onEnded { _ in finishDrag() }
    }

    private func finishDrag() {
        guard let state = drag else { return }
        drag = nil
        if state.adjusting { onEditingChanged(false) }
        #if os(macOS)
        if resets, clicks.release(at: Self.now) {
            waitingClick = (state.lastX, state.width)
            Task {
                try? await Task.sleep(for: .seconds(NSEvent.doubleClickInterval + 0.01))
                setWaitingClickIfLapsed()
            }
        }
        #endif
    }

    #if os(macOS)
    private static var now: Double { ProcessInfo.processInfo.systemUptime }

    /// A resettable Mac level: a press sets nothing until it moves or proves to be a single click.
    private func clickResettable(_ gesture: DragGesture.Value, width: CGFloat) {
        let interval = NSEvent.doubleClickInterval
        var state = drag ?? DragState()
        state.width = width
        state.lastX = gesture.location.x
        if drag == nil {
            // A press after the interval lapsed sets the earlier click first, as its own edit.
            setWaitingClickIfLapsed()
            if clicks.press(at: Self.now, interval: interval) == .reset {
                waitingClick = nil
                drag = state
                reset()
                return
            }
        }
        let distance = hypot(gesture.translation.width, gesture.translation.height)
        if clicks.move(by: Double(distance)) == .follow {
            waitingClick = nil
            if !state.adjusting {
                state.adjusting = true
                onEditingChanged(true)
            }
            drag = state
            set(scale.dragValue(atFraction: screen(Double(gesture.location.x / width)), trackLength: Double(width), from: value))
        } else {
            drag = state
        }
    }

    private func setWaitingClickIfLapsed() {
        guard let click = waitingClick, click.width > 0, clicks.lapse(at: Self.now, interval: NSEvent.doubleClickInterval)
        else { return }
        waitingClick = nil
        commit(scale.dragValue(atFraction: screen(Double(click.x / click.width)), trackLength: Double(click.width), from: value))
    }
    #endif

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

    private var resets: Bool { resetValue != nil && style == .level }

    private func reset() {
        guard isEnabled, let resetValue else { return }
        commit(scale.clamped(resetValue))
    }
}

#if os(iOS)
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
#endif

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
