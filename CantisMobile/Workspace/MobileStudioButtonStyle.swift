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

/// The studio's one segmented control, in two dialects that follow the Mac:
/// - `.view` switches what the page shows (Takes | Recordings, Timeline | Mixer): a paper thumb with a dark
///   label in the charcoal capsule, like Compose's Easy | Advanced.
/// - `.value` picks a value (15s | 30s): a cobalt thumb with a white label.
///
/// A single capsule thumb slides between the segments on the Mac's `.spring(duration: 0.32, bounce: 0.08)`.
/// It follows a finger as soon as it lands on a segment and springs back if the touch is cancelled, so a
/// change of mind mid-slide retargets the spring instead of restarting it. With Reduce Motion the thumb does
/// not travel: the old one fades out and the new one in, with the studio's Reduce Motion cross-fade.
///
/// Segments are `Button`s styled with `MobileStudioSegmentStyle(selected:)`; the call site keeps the
/// selection and the `.isSelected` trait.
struct MobileStudioSegments<Options: View>: View {
    typealias Dialect = MobileStudioSegmentDialect
    typealias Width = MobileStudioSegmentWidth

    static var minimumFittedSegment: CGFloat { 120 }

    private let dialect: Dialect
    private let width: Width
    private let options: Options
    @State private var group = MobileStudioSegmentGroup()
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init(_ dialect: Dialect = .value, width: Width = .fill, @ViewBuilder options: () -> Options) {
        self.dialect = dialect
        self.width = width
        self.options = options()
    }

    private var fits: Bool { width == .fit || (width == .fitWhenRegular && sizeClass == .regular) }

    var body: some View {
        let control = HStack(spacing: 1) { options }
            .padding(3)
            .backgroundPreferenceValue(MobileStudioThumbKey.self) { thumb in
                if !reduceMotion, let thumb {
                    GeometryReader { proxy in
                        let frame = proxy[thumb.bounds]
                        Capsule()
                            .fill(dialect.thumb)
                            // Holding the selected segment presses the thumb in place.
                            .scaleEffect(thumb.pressedInPlace ? 0.95 : 1)
                            .animation(MobileStudioMotion.press, value: thumb.pressedInPlace)
                            .frame(width: frame.width, height: frame.height)
                            .offset(x: frame.minX, y: frame.minY)
                            .animation(MobileStudioMotion.select, value: thumb.segment)
                    }
                    .allowsHitTesting(false)
                    .accessibilityHidden(true)
                }
            }
            .background(Color(white: 0.10), in: Capsule())
            .overlay { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
            .environment(\.mobileStudioSegments,
                         MobileStudioSegmentContext(group: group, dialect: dialect,
                                                    minimumWidth: fits ? Self.minimumFittedSegment : 44))
            .accessibilityElement(children: .contain)
        if fits {
            control.fixedSize()
        } else {
            control
        }
    }
}

enum MobileStudioSegmentDialect {
    /// Switches what the page shows: paper thumb, dark label.
    case view
    /// Picks a value: cobalt thumb, white label.
    case value

    var thumb: Color { self == .view ? StudioPalette.paper : StudioPalette.cobalt }
    var onThumb: Color { self == .view ? Color(white: 0.06) : .white }
}

/// `.fill` takes the width it is offered. `.fit` hugs its segments, each at least 120 pt wide;
/// `.fitWhenRegular` does so only in a regular-width size class, so a phone keeps the full-width switch.
enum MobileStudioSegmentWidth { case fill, fit, fitWhenRegular }

/// iPhone and iPad's names for the studio's one motion vocabulary, `StudioMotion`, which the Mac shares, so a
/// selection, a panel or a reflow moves the same way on every platform. Curves only the touch pages need are added
/// here, built from the same vocabulary.
enum MobileStudioMotion {
    /// A selection moves: segment thumbs, a selected lane, a sidebar mark.
    static let select = StudioMotion.select
    /// A panel arrives or leaves.
    static let panel = StudioMotion.panel
    /// A state flips in place: mute, solo, a drop slot.
    static let quick = StudioMotion.quick
    /// Content changes shape: lanes inserted or removed, a view swapped.
    static let layout = StudioMotion.layout
    /// Determinate progress.
    static let progress = StudioMotion.progress
    /// Reduce Motion: things cross-fade in place instead of travelling.
    static let fade = StudioMotion.reduced

    /// A finger press acknowledged, the touch counterpart of the Mac's pointer hover.
    static let press = StudioMotion.hover

    /// `animation`, or the Reduce Motion cross-fade.
    static func motion(_ animation: Animation, reduceMotion: Bool) -> Animation {
        StudioMotion.motion(animation, reduceMotion: reduceMotion)
    }
}

struct MobileStudioSegmentStyle: ButtonStyle {
    let selected: Bool

    func makeBody(configuration: Configuration) -> some View {
        MobileStudioSegment(configuration: configuration, selected: selected)
    }
}

private struct MobileStudioSegment: View {
    let configuration: ButtonStyleConfiguration
    let selected: Bool
    @State private var id = UUID()
    @Environment(\.mobileStudioSegments) private var context
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.dynamicTypeSize) private var typeSize

    /// The thumb sits under the segment being pressed, otherwise under the selected one.
    private var underThumb: Bool {
        guard let pressed = context?.group.pressed else { return selected }
        return pressed == id
    }

    private var dialect: MobileStudioSegmentDialect { context?.dialect ?? .value }

    var body: some View {
        let onThumb = underThumb
        // Without a container (or with Reduce Motion) each segment draws its own thumb and cross-fades it.
        let drawsOwnThumb = context == nil || reduceMotion
        configuration.label
            // One weight for both states, so labels never reflow while the thumb travels.
            .font(.subheadline.weight(.semibold))
            // At accessibility sizes a label gets room to breathe: it wraps, or gives a little, before it would
            // crowd the capsule, and the segment grows taller around it.
            .multilineTextAlignment(.center)
            .lineLimit(typeSize.isAccessibilitySize ? 2 : 1)
            .minimumScaleFactor(0.85)
            .padding(.horizontal, typeSize.isAccessibilitySize ? 14 : 0)
            .padding(.vertical, typeSize.isAccessibilitySize ? 10 : 0)
            // Only the colour follows the thumb; the label's place is the layout's business.
            .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.select) {
                $0.foregroundStyle(onThumb ? dialect.onThumb : .white.opacity(0.76))
            }
            .frame(minWidth: context?.minimumWidth ?? 44, minHeight: 44)
            .background {
                if drawsOwnThumb {
                    Capsule()
                        .fill(dialect.thumb)
                        .animation(MobileStudioMotion.fade) { $0.opacity(onThumb ? 1 : 0) }
                }
            }
            .anchorPreference(key: MobileStudioThumbKey.self, value: .bounds) { bounds in
                onThumb ? MobileStudioThumb(segment: id, bounds: bounds,
                                            pressedInPlace: configuration.isPressed && selected) : nil
            }
            .contentShape(Capsule())
            .contentShape(.hoverEffect, Capsule())
            .hoverEffect(.highlight)
            .opacity(isEnabled ? 1 : 0.45)
            .onChange(of: configuration.isPressed) { _, pressed in
                guard let group = context?.group else { return }
                if pressed {
                    group.pressed = id
                } else if group.pressed == id {
                    group.pressed = nil
                }
            }
            .onDisappear {
                if context?.group.pressed == id { context?.group.pressed = nil }
            }
    }
}

/// Which segment a finger is on, shared by one control's segments.
@MainActor @Observable
final class MobileStudioSegmentGroup {
    var pressed: UUID?
}

struct MobileStudioSegmentContext {
    let group: MobileStudioSegmentGroup
    let dialect: MobileStudioSegmentDialect
    let minimumWidth: CGFloat
}

extension EnvironmentValues {
    @Entry var mobileStudioSegments: MobileStudioSegmentContext? = nil
}

private struct MobileStudioThumb: Equatable {
    let segment: UUID
    let bounds: Anchor<CGRect>
    let pressedInPlace: Bool
}

private struct MobileStudioThumbKey: PreferenceKey {
    static var defaultValue: MobileStudioThumb? { nil }
    static func reduce(value: inout MobileStudioThumb?, nextValue: () -> MobileStudioThumb?) {
        value = value ?? nextValue()
    }
}
