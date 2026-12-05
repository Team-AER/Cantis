import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Spring-loaded navigation: a drag of audio that rests on a destination for a moment opens that page, so a
/// sleeve lifted in Library can travel on to a Mix lane or a Compose slot with one finger. It mirrors the Mac's
/// spring-loaded Mix tab: the same dwell, and a destination marked the way the Mac marks a drop target.
enum MobileSpringLoading {
    /// How long a drag rests on a destination before the page opens, as on the Mac.
    static let dwell: Duration = .milliseconds(600)
    /// The destinations a drag of audio can open. Library is where such drags start; Models takes no audio.
    static let destinations: Set<MobileSection> = [.compose, .mix]
    /// What counts as a drag of audio: a file, or audio itself. Text and other drags pass destinations by.
    static let types: [UTType] = [.audio, .fileURL]
}

/// Marks the destination a drag of audio is resting on: the Mac's drop-target capsule, which pulses once as the
/// dwell completes and the page opens. Reduce Motion keeps the plain highlight.
struct MobileSpringMark<S: InsettableShape>: View {
    let shape: S
    /// Counts completed dwells, so each opening pulses once.
    let opened: Int
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        shape.fill(StudioPalette.cobalt.opacity(0.24))
            .overlay { shape.strokeBorder(StudioPalette.ink, lineWidth: 1.5) }
            .keyframeAnimator(initialValue: 1.0, trigger: opened) { mark, scale in
                mark.scaleEffect(reduceMotion ? 1 : scale)
            } keyframes: { _ in
                // Swells with the quick curve and settles back on the selection spring.
                CubicKeyframe(1.08, duration: 0.11)
                SpringKeyframe(1.0, duration: 0.32, spring: Spring(duration: 0.32, bounce: 0.08))
            }
            .allowsHitTesting(false)
            .accessibilityHidden(true)
    }
}

/// The dwell made visible where a lifted sleeve covers the destination: a ring a little wider than the sleeve,
/// centred on the destination, that fills over the dwell and pulses once as the page opens. Reduce Motion shows it
/// filled, without the sweep or the pulse.
struct MobileSpringRing: View {
    /// Counts completed dwells, so each opening pulses once.
    let opened: Int
    /// Wider than the 96 pt sleeve, so the ring shows around it.
    static let diameter: CGFloat = 124
    @State private var fill = 0.0
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        ZStack {
            Circle().stroke(StudioPalette.cobalt.opacity(0.28), lineWidth: 3)
            Circle().trim(from: 0, to: fill)
                .stroke(StudioPalette.ink, style: StrokeStyle(lineWidth: 3, lineCap: .round))
                .rotationEffect(.degrees(-90))
        }
        .frame(width: Self.diameter, height: Self.diameter)
        .keyframeAnimator(initialValue: 1.0, trigger: opened) { ring, scale in
            ring.scaleEffect(reduceMotion ? 1 : scale)
        } keyframes: { _ in
            CubicKeyframe(1.06, duration: 0.11)
            SpringKeyframe(1.0, duration: 0.32, spring: Spring(duration: 0.32, bounce: 0.08))
        }
        .onAppear {
            let dwell = Double(MobileSpringLoading.dwell.components.attoseconds) / 1e18
                + Double(MobileSpringLoading.dwell.components.seconds)
            withAnimation(reduceMotion ? nil : .linear(duration: dwell)) { fill = 1 }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

/// Lets a phone's tab bar take part in spring-loading. The bar is the system's, so instead of changing it this
/// listens for drags over its tabs and reports which destination a drag of audio rests on, with that tab's frame in
/// the window for the workspace to mark. A drop on Mix adds the audio to the mix, as on the Mac.
@MainActor final class MobileTabBarDropTarget: NSObject, UIDropInteractionDelegate {
    /// The destinations along the bar, leading to trailing or top to bottom.
    var sections: [MobileSection] = []
    /// The destination a drag of audio rests on and its tab's frame in the window, or nil once it leaves.
    var hovered: (MobileSection?, CGRect?) -> Void = { _, _ in }
    /// Audio dropped on a destination. Returns whether it was taken.
    var dropped: (MobileSection, [URL]) -> Bool = { _, _ in false }

    private weak var bar: UITabBar?
    /// The view holding the bar's tab buttons, which is where drags over the tabs arrive.
    private weak var host: UIView?
    private lazy var interaction = UIDropInteraction(delegate: self)
    private var current: MobileSection?

    /// Listens on the tabs of `bar`, once. Tabs that have been replaced stop being listened to.
    ///
    /// A bar along the bottom holds its tab buttons. A bar along the side of the window, as on a closed iPhone Duo,
    /// is an empty strip, and its buttons sit on a floating platter elsewhere in the window; drags over them never
    /// reach the bar, so the listening goes to the view that holds them.
    func attach(to bar: UITabBar) {
        guard let window = bar.window else { return }
        let area = bar.convert(bar.bounds, to: window)
        let host: UIView? = if Self.tabButtons(in: bar, area: area, window: window).count == sections.count {
            bar
        } else {
            Self.tabButtons(in: window, area: area, window: window).count == sections.count
                ? Self.commonAncestor(of: Self.tabControls(in: window, area: area, window: window).map(\.view))
                : nil
        }
        guard let host, host !== self.host else { return }
        self.host?.removeInteraction(interaction)
        host.addInteraction(interaction)
        self.host = host
        self.bar = bar
    }

    func dropInteraction(_ interaction: UIDropInteraction, canHandle session: UIDropSession) -> Bool {
        session.hasItemsConforming(toTypeIdentifiers: MobileSpringLoading.types.map(\.identifier))
    }

    func dropInteraction(_ interaction: UIDropInteraction, sessionDidUpdate session: UIDropSession) -> UIDropProposal {
        guard let window = host?.window else { return UIDropProposal(operation: .cancel) }
        let point = session.location(in: window)
        let tab = tabs(in: window).first { $0.frame.insetBy(dx: -4, dy: -8).contains(point) }
        let section = tab.flatMap { MobileSpringLoading.destinations.contains($0.section) ? $0.section : nil }
        if section != current {
            current = section
            hovered(section, section == nil ? nil : tab?.frame)
        }
        return UIDropProposal(operation: section == .mix ? .copy : .cancel)
    }

    func dropInteraction(_ interaction: UIDropInteraction, sessionDidExit session: UIDropSession) { clear() }

    func dropInteraction(_ interaction: UIDropInteraction, sessionDidEnd session: UIDropSession) { clear() }

    func dropInteraction(_ interaction: UIDropInteraction, performDrop session: UIDropSession) {
        guard let section = current else { return }
        _ = session.loadObjects(ofClass: NSURL.self) { [weak self] objects in
            let urls = objects.compactMap { ($0 as? NSURL) as URL? }
            Task { @MainActor in _ = self?.dropped(section, urls) }
        }
        clear()
    }

    private func clear() {
        guard current != nil else { return }
        current = nil
        hovered(nil, nil)
    }

    /// The tab buttons in the window, matched to destinations by their order along the bar.
    private func tabs(in window: UIWindow) -> [(section: MobileSection, frame: CGRect)] {
        guard let bar, let host else { return [] }
        let area = bar.convert(bar.bounds, to: window)
        let frames = Self.tabButtons(in: host, area: area, window: window).map(\.frame)
            .sorted { area.width >= area.height ? $0.minX < $1.minX : $0.minY < $1.minY }
        guard frames.count == sections.count else { return [] }
        return Array(zip(sections, frames))
    }

    /// The tab-sized controls under `root` that sit within the bar's `area`. A tab can have more than one: nested
    /// controls, or the platter's copy of its buttons for the selection.
    private static func tabControls(in root: UIView, area: CGRect,
                                    window: UIWindow) -> [(view: UIView, frame: CGRect)] {
        views(in: root).compactMap { view -> (view: UIView, frame: CGRect)? in
            guard view is UIControl, !view.isHidden, view.alpha > 0.01 else { return nil }
            let rect = view.convert(view.bounds, to: window)
            guard rect.width <= 160, rect.height <= 120, area.contains(CGPoint(x: rect.midX, y: rect.midY))
            else { return nil }
            return (view, rect)
        }
    }

    /// The tab buttons under `root` within the bar's `area`, one per tab: the outermost of each tab's controls.
    private static func tabButtons(in root: UIView, area: CGRect,
                                   window: UIWindow) -> [(view: UIView, frame: CGRect)] {
        tabControls(in: root, area: area, window: window)
            .sorted { $0.frame.width * $0.frame.height > $1.frame.width * $1.frame.height }
            .reduce(into: []) { kept, button in
                let middle = CGPoint(x: button.frame.midX, y: button.frame.midY)
                if !kept.contains(where: { $0.frame.contains(middle) }) { kept.append(button) }
            }
    }

    /// The nearest view holding all of `views`.
    private static func commonAncestor(of views: [UIView]) -> UIView? {
        guard var ancestor = views.first?.superview else { return nil }
        while !views.allSatisfy({ $0.isDescendant(of: ancestor) }) {
            guard let parent = ancestor.superview else { return nil }
            ancestor = parent
        }
        return ancestor
    }

    private static func views(in root: UIView) -> [UIView] {
        root.subviews.flatMap { [$0] + views(in: $0) }
    }
}

/// Makes a sidebar destination spring-loaded: a drag of audio over it becomes the workspace's spring target, and
/// audio let go on Mix is handed to `drop`. Only Mix offers to take the drop, as the phone tab bar and the Mac do;
/// Compose opens without promising a drop it has no use for, since its slots are on the page.
struct MobileSpringDestination: ViewModifier {
    let section: MobileSection
    @Binding var target: MobileSection?
    let reduceMotion: Bool
    let drop: (MobileSection, [URL]) -> Bool

    func body(content: Content) -> some View {
        if MobileSpringLoading.destinations.contains(section) {
            content.onDrop(of: MobileSpringLoading.types,
                           delegate: Delegate(section: section, target: $target, reduceMotion: reduceMotion, drop: drop))
        } else {
            content
        }
    }

    private struct Delegate: DropDelegate {
        let section: MobileSection
        @Binding var target: MobileSection?
        let reduceMotion: Bool
        let drop: (MobileSection, [URL]) -> Bool

        private var takesDrops: Bool { section == .mix }

        func validateDrop(info: DropInfo) -> Bool { info.hasItemsConforming(to: MobileSpringLoading.types) }

        func dropEntered(info: DropInfo) { hover(true) }

        func dropExited(info: DropInfo) { hover(false) }

        func dropUpdated(info: DropInfo) -> DropProposal? {
            DropProposal(operation: takesDrops ? .copy : .cancel)
        }

        func performDrop(info: DropInfo) -> Bool {
            hover(false)
            let providers = info.itemProviders(for: [.fileURL])
            guard takesDrops, !providers.isEmpty else { return false }
            let section = section, drop = drop
            Task { @MainActor in
                var urls: [URL] = []
                for provider in providers {
                    if let url = await Self.url(from: provider) { urls.append(url) }
                }
                _ = drop(section, urls)
            }
            return true
        }

        private func hover(_ inside: Bool) {
            withAnimation(reduceMotion ? nil : MobileStudioMotion.quick) {
                if inside { target = section } else if target == section { target = nil }
            }
        }

        private static func url(from provider: NSItemProvider) async -> URL? {
            await withCheckedContinuation { done in
                _ = provider.loadObject(ofClass: URL.self) { url, _ in done.resume(returning: url) }
            }
        }
    }
}
