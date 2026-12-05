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
/// It is seeded with Cantis's guidance: the plan's concepts (the take's subject and lyric images, the musician's
/// steering, the genre's scene and the record-cover direction), the plan's style, personalization off so no faces from
/// the musician's photos are drawn, a square size, and a Cantis pressed sleeve as `sourceImage`, whose composition and
/// inks Image Playground keeps as it draws.
///
/// Image Playground reads its concepts and source once, when it appears, and ignores later changes (checked on macOS
/// 27.2), so each new `revision` makes a fresh controller. When the musician chooses Done, the image arrives through
/// the delegate and `onImage` gets it, decoded off the main thread; Cancel calls `onCancel`.
struct ImagePlaygroundSurface: View {
    let plan: CoverGuidance.Plan
    let source: CGImage?
    let revision: Int
    let onImage: (CGImage) -> Void
    let onCancel: () -> Void

    var body: some View {
        #if canImport(ImagePlayground)
        Embedded(plan: plan, source: source, onImage: onImage, onCancel: onCancel)
            .id(revision)
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Image Playground")
            .accessibilityHint("Draws a cover from the take. Choose Done to put it on the jacket.")
        #else
        Color.clear
        #endif
    }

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
            if #available(macOS 27.0, iOS 27.0, *) {
                options.sizeSpecification = .closest(to: CGSize(width: TakeCoverFile.maximumSide, height: TakeCoverFile.maximumSide))
            }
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

        init(onImage: @escaping (CGImage) -> Void, onCancel: @escaping () -> Void) {
            self.onImage = onImage
            self.onCancel = onCancel
        }

        func imagePlaygroundViewController(_ imagePlaygroundViewController: ImagePlaygroundViewController, didCreateImageAt imageURL: URL) {
            Task {
                let box = await Task.detached(priority: .userInitiated) {
                    TakeCoverFile.load(imageURL, maxPixelSize: TakeCoverFile.maximumSide).map(ImageBox.init)
                }.value
                if let image = box?.image { onImage(image) }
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
    fileprivate struct Embedded: NSViewControllerRepresentable {
        let plan: CoverGuidance.Plan
        let source: CGImage?
        let onImage: (CGImage) -> Void
        let onCancel: () -> Void

        func makeCoordinator() -> Coordinator { Coordinator(onImage: onImage, onCancel: onCancel) }

        func makeNSViewController(context: Context) -> ImagePlaygroundViewController {
            let controller = ImagePlaygroundViewController()
            ImagePlaygroundSurface.configure(controller, plan: plan)
            if let source { controller.sourceImage = NSImage(cgImage: source, size: NSSize(width: source.width, height: source.height)) }
            controller.delegate = context.coordinator
            controller.view.appearance = NSAppearance(named: .darkAqua)
            return controller
        }

        func updateNSViewController(_ controller: ImagePlaygroundViewController, context: Context) {
            context.coordinator.onImage = onImage
            context.coordinator.onCancel = onCancel
        }
    }
}
#else
import UIKit

extension ImagePlaygroundSurface {
    fileprivate struct Embedded: UIViewControllerRepresentable {
        let plan: CoverGuidance.Plan
        let source: CGImage?
        let onImage: (CGImage) -> Void
        let onCancel: () -> Void

        func makeCoordinator() -> Coordinator { Coordinator(onImage: onImage, onCancel: onCancel) }

        func makeUIViewController(context: Context) -> ImagePlaygroundViewController {
            let controller = ImagePlaygroundViewController()
            ImagePlaygroundSurface.configure(controller, plan: plan)
            if let source { controller.sourceImage = UIImage(cgImage: source) }
            controller.delegate = context.coordinator
            controller.overrideUserInterfaceStyle = .dark
            return controller
        }

        func updateUIViewController(_ controller: ImagePlaygroundViewController, context: Context) {
            context.coordinator.onImage = onImage
            context.coordinator.onCancel = onCancel
        }
    }
}
#endif
#endif
