import CoreGraphics
import ImageIO
import SwiftUI
#if canImport(ImagePlayground)
import ImagePlayground
#endif

/// Image Playground's own view controller, embedded inline in the cover desk where the crate stands, for the Mac and
/// iPhone and iPad. It is never presented as a sheet, popover or window: it is a child view controller inside the
/// desk's frame, set in the studio's dark appearance, clipped to the desk's rounded panel.
///
/// It is seeded with Cantis's guidance: the plan's two to four short concepts (the subject, the musician's steering,
/// a lyric image and the genre's scene), which Image Playground also shows above its drawing; the plan's style;
/// personalization off so no faces from the musician's photos are drawn; a square size; and a Cantis pressed sleeve
/// as `sourceImage`, whose record-cover composition and inks Image Playground keeps as it draws.
///
/// Image Playground reads its concepts and source once, when it appears, and ignores later changes (checked on macOS
/// 27.2), so each new `revision` makes a fresh controller. On the Mac its content has one size, `macSize`, which the
/// desk makes room for. When the musician chooses Done, the image arrives through the delegate and `onImage` gets it,
/// decoded off the main thread, and Image Playground's file is removed; a file that can't be read calls
/// `onUnreadable` instead. Cancel calls `onCancel`.
struct ImagePlaygroundSurface: View {
    let plan: CoverGuidance.Plan
    let source: CGImage?
    let revision: Int
    let onImage: (CGImage) -> Void
    let onCancel: () -> Void
    /// Done's drawing couldn't be read.
    var onUnreadable: () -> Void = {}

    var body: some View {
        #if canImport(ImagePlayground)
        Embedded(plan: plan, source: source, onImage: onImage, onCancel: onCancel, onUnreadable: onUnreadable)
            .id(revision)
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Image Playground")
            .accessibilityHint("Draws a cover from the take. Choose Done to put it on the jacket.")
        #else
        Color.clear
        #endif
    }

    /// The frame Image Playground's content takes on the Mac. It lays itself out at this size and keeps it whatever
    /// frame its view is given (measured on macOS 27.2: smaller, its Done and prompt are cut off; resizing its content
    /// by hand sends SwiftUI's layout round in circles), so the desk gives it exactly this.
    static let macSize = CGSize(width: 800, height: 600)

    /// Whether this device can show Image Playground's view controller at all.
    static var isAvailable: Bool {
        #if canImport(ImagePlayground)
        ImagePlaygroundViewController.isAvailable
        #else
        false
        #endif
    }
}

#if canImport(ImagePlayground)
extension ImagePlaygroundSurface {
    /// Configures a controller from the plan. Shared by both platforms.
    @MainActor static func configure(_ controller: ImagePlaygroundViewController, plan: CoverGuidance.Plan) {
        // Cantis's own short concepts rather than `.extracted(from:title:)`: given the brief, extraction drew a choir of
        // people and lettering on an instrument (macOS 27.2), and it bypasses the rules in `CoverGuidance`.
        controller.concepts = plan.concepts.map { ImagePlaygroundConcept.text($0) }
        let style: ImagePlaygroundStyle = switch plan.style {
        case .illustration: .illustration
        case .animation: .animation
        case .sketch: .sketch
        }
        // The musician may still switch styles in Image Playground's own controls; emoji isn't a cover.
        controller.allowedGenerationStyles = [.illustration, .animation, .sketch]
        controller.selectedGenerationStyle = style
        if #available(macOS 26.4, iOS 26.4, *) {
            var options = ImagePlaygroundOptions()
            options.personalization = .disabled
            #if compiler(>=6.4) // `sizeSpecification` is in the 27 SDKs; the macOS 26 toolchain (Swift 6.3) lacks it.
            if #available(macOS 27.0, iOS 27.0, *) {
                options.sizeSpecification = .closest(to: CGSize(width: TakeCoverFile.maximumSide, height: TakeCoverFile.maximumSide))
            }
            #endif
            controller.options = options
        } else {
            #if os(macOS)
            controller.personalizationPolicy = .disabled
            #endif
        }
    }

    /// The delegate: the image the musician chose with Done, or their Cancel.
    @MainActor final class Coordinator: NSObject, ImagePlaygroundViewController.Delegate {
        var onImage: (CGImage) -> Void
        var onCancel: () -> Void
        var onUnreadable: () -> Void

        init(onImage: @escaping (CGImage) -> Void, onCancel: @escaping () -> Void, onUnreadable: @escaping () -> Void) {
            self.onImage = onImage
            self.onCancel = onCancel
            self.onUnreadable = onUnreadable
        }

        func imagePlaygroundViewController(_ imagePlaygroundViewController: ImagePlaygroundViewController, didCreateImageAt imageURL: URL) {
            Task {
                let box = await Task.detached(priority: .userInitiated) {
                    // Decoded, the drawing lives in memory; Image Playground's file isn't needed again.
                    defer { try? FileManager.default.removeItem(at: imageURL) }
                    return TakeCoverFile.load(imageURL, maxPixelSize: TakeCoverFile.maximumSide).map(ImageBox.init)
                }.value
                if let image = box?.image { onImage(image) } else { onUnreadable() }
            }
        }

        func imagePlaygroundViewControllerDidCancel(_ imagePlaygroundViewController: ImagePlaygroundViewController) {
            onCancel()
        }
    }

    private struct ImageBox: @unchecked Sendable { let image: CGImage }
}

#if os(macOS)
import AppKit

extension ImagePlaygroundSurface {
    /// A plain container that holds Image Playground as its child view controller, pinned to its edges, so it sits in
    /// the desk's frame (`ImagePlaygroundSurface.macSize`) rather than presenting itself.
    final class Host: NSViewController {
        let playground: ImagePlaygroundViewController

        init(_ playground: ImagePlaygroundViewController) {
            self.playground = playground
            super.init(nibName: nil, bundle: nil)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

        override func loadView() {
            view = NSView(frame: CGRect(origin: .zero, size: ImagePlaygroundSurface.macSize))
            view.appearance = NSAppearance(named: .darkAqua)
            addChild(playground)
            let inner = playground.view
            inner.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(inner)
            NSLayoutConstraint.activate([
                inner.leadingAnchor.constraint(equalTo: view.leadingAnchor),
                inner.trailingAnchor.constraint(equalTo: view.trailingAnchor),
                inner.topAnchor.constraint(equalTo: view.topAnchor),
                inner.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            ])
        }
    }

    fileprivate struct Embedded: NSViewControllerRepresentable {
        let plan: CoverGuidance.Plan
        let source: CGImage?
        let onImage: (CGImage) -> Void
        let onCancel: () -> Void
        let onUnreadable: () -> Void

        func makeCoordinator() -> Coordinator { Coordinator(onImage: onImage, onCancel: onCancel, onUnreadable: onUnreadable) }

        func makeNSViewController(context: Context) -> Host {
            let controller = ImagePlaygroundViewController()
            ImagePlaygroundSurface.configure(controller, plan: plan)
            if let source { controller.sourceImage = NSImage(cgImage: source, size: NSSize(width: source.width, height: source.height)) }
            controller.delegate = context.coordinator
            return Host(controller)
        }

        func updateNSViewController(_ host: Host, context: Context) {
            context.coordinator.onImage = onImage
            context.coordinator.onCancel = onCancel
            context.coordinator.onUnreadable = onUnreadable
        }

        /// Image Playground's own size, whatever the desk proposes.
        func sizeThatFits(_ proposal: ProposedViewSize, nsViewController: Host, context: Context) -> CGSize? {
            ImagePlaygroundSurface.macSize
        }
    }
}
#else
import UIKit

extension ImagePlaygroundSurface {
    /// A plain container that holds Image Playground as its child view controller, pinned to its edges, so it takes
    /// the desk's frame rather than presenting itself.
    final class Host: UIViewController {
        let playground: ImagePlaygroundViewController

        init(_ playground: ImagePlaygroundViewController) {
            self.playground = playground
            super.init(nibName: nil, bundle: nil)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }

        override func viewDidLoad() {
            super.viewDidLoad()
            overrideUserInterfaceStyle = .dark
            addChild(playground)
            let inner: UIView = playground.view
            inner.translatesAutoresizingMaskIntoConstraints = false
            view.addSubview(inner)
            NSLayoutConstraint.activate([
                inner.leadingAnchor.constraint(equalTo: view.leadingAnchor),
                inner.trailingAnchor.constraint(equalTo: view.trailingAnchor),
                inner.topAnchor.constraint(equalTo: view.topAnchor),
                inner.bottomAnchor.constraint(equalTo: view.bottomAnchor),
            ])
            playground.didMove(toParent: self)
        }
    }

    fileprivate struct Embedded: UIViewControllerRepresentable {
        let plan: CoverGuidance.Plan
        let source: CGImage?
        let onImage: (CGImage) -> Void
        let onCancel: () -> Void
        let onUnreadable: () -> Void

        func makeCoordinator() -> Coordinator { Coordinator(onImage: onImage, onCancel: onCancel, onUnreadable: onUnreadable) }

        func makeUIViewController(context: Context) -> Host {
            let controller = ImagePlaygroundViewController()
            ImagePlaygroundSurface.configure(controller, plan: plan)
            if let source { controller.sourceImage = UIImage(cgImage: source) }
            controller.delegate = context.coordinator
            return Host(controller)
        }

        func updateUIViewController(_ host: Host, context: Context) {
            context.coordinator.onImage = onImage
            context.coordinator.onCancel = onCancel
            context.coordinator.onUnreadable = onUnreadable
        }

        /// Image Playground takes exactly the desk's frame.
        func sizeThatFits(_ proposal: ProposedViewSize, uiViewController: Host, context: Context) -> CGSize? {
            CGSize(width: proposal.width ?? 360, height: proposal.height ?? 440)
        }
    }
}
#endif
#endif
