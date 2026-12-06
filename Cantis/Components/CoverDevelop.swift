import CoreGraphics
import SwiftUI

/// A jacket's art that can receive a generated cover. `stock` is what the jacket shows without one (blank stock, or
/// the take's procedural print); when `cover` arrives it develops over the stock like the pressing printing a sleeve:
/// an edge runs from left to right, the image landing as a cobalt halftone that closes into a monotone and resolves
/// into full colour behind it. A cover that replaces another develops over the old one, so a print can cross-develop
/// into a generated cover and one cover into the next. A new cover arriving mid-develop starts its own edge over the
/// one still developing, so the motion never jumps.
///
/// `arrival` chooses how a change shows: `.develop` for a cover that has just been made or chosen, `.fade` for one
/// loaded from disk, `.instant` for none. Reduce Motion always cross-fades in place.
///
/// A cover taken away fades back to the stock by default. Where the environment's `coverRemoval` is `.undevelop`
/// (the Mac sets it), it runs its develop backwards instead: the colour drains into the cobalt halftone from right to
/// left and the dots shrink away, uncovering the stock.
struct DevelopingCover<Stock: View>: View {
    enum Arrival { case develop, fade, instant }

    /// The cover, or nil for the stock alone.
    var cover: CGImage?
    /// Identifies the cover, so a different image with the same pixels still counts as an arrival.
    var coverID: AnyHashable?
    /// How the cover shown first appears.
    var initialArrival: Arrival = .instant
    /// How a later change shows.
    var arrival: Arrival = .develop
    @ViewBuilder var stock: () -> Stock

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.coverRemoval) private var removal
    @State private var layers: [Layer] = []
    @State private var appeared = false

    private struct Layer: Identifiable {
        let id = UUID()
        let key: AnyHashable?
        let image: CGImage?
        var developed: Double
        /// Fades in rather than developing, for covers loaded from disk.
        var fades = false
    }

    private var key: AnyHashable? { coverID ?? cover.map { AnyHashable(ObjectIdentifier($0)) } }

    var body: some View {
        GeometryReader { proxy in
            ZStack {
                // The stock stays at full strength under a developing cover; a finished cover hides it.
                stock()
                    .frame(width: proxy.size.width, height: proxy.size.height)
                ForEach(layers) { layer in
                    if let image = layer.image {
                        CoverPrint(image: image, developed: layer.developed, reduceMotion: reduceMotion || layer.fades)
                            .frame(width: proxy.size.width, height: proxy.size.height)
                    } else {
                        // Back to the stock: a blank layer develops the stock over the old cover.
                        stock()
                            .frame(width: proxy.size.width, height: proxy.size.height)
                            .opacity(layer.developed)
                    }
                }
            }
            .frame(width: proxy.size.width, height: proxy.size.height)
            .clipped()
        }
        .onAppear {
            guard !appeared else { return }
            appeared = true
            show(initialArrival)
        }
        .onChange(of: key) { show(arrival) }
    }

    private func show(_ arrival: Arrival) {
        let incoming = cover
        let key = key
        guard layers.last?.key != key else { return }
        // The first stock-only state needs no layer.
        if incoming == nil && layers.isEmpty { return }
        let layer = Layer(key: key, image: incoming, developed: 0)
        let animation: Animation? = switch arrival {
        case .instant: nil
        case .fade: reduceMotion ? StudioMotion.reduced : StudioMotion.coverFade
        case .develop: reduceMotion ? StudioMotion.reduced : StudioMotion.coverDevelop
        }
        guard let animation else {
            layers = [Layer(key: key, image: incoming, developed: 1)].filter { $0.image != nil }
            return
        }
        if incoming == nil, removal == .undevelop, arrival == .develop, let top = layers.indices.last, layers[top].image != nil {
            undevelop(top, animation: animation)
            return
        }
        var fresh = layer
        fresh.fades = arrival == .fade
        layers.append(fresh)
        let id = fresh.id
        Task { @MainActor in
            // Commit the undeveloped pose first, so the edge starts at the left.
            try? await Task.sleep(for: .milliseconds(16))
            guard let index = layers.firstIndex(where: { $0.id == id }) else { return }
            withAnimation(animation) {
                layers[index].developed = 1
            } completion: {
                // Everything beneath a finished layer is hidden; keep only the top.
                guard let top = layers.firstIndex(where: { $0.id == id }) else { return }
                layers.removeFirst(top)
                if layers.first?.image == nil { layers.removeFirst() }
            }
        }
    }

    /// Runs the top cover's develop backwards, then lets it go, leaving the stock.
    private func undevelop(_ index: Int, animation: Animation) {
        let id = layers[index].id
        // A cover that faded in from disk still leaves through the halftone, unless motion is reduced.
        layers[index].fades = false
        withAnimation(animation) {
            layers[index].developed = 0
        } completion: {
            guard let gone = layers.firstIndex(where: { $0.id == id }), layers[gone].developed == 0 else { return }
            layers.removeSubrange(0...gone)
        }
    }
}

/// How a jacket lets a cover go when it is taken away.
enum CoverRemoval: Sendable {
    /// The stock fades back in over the cover.
    case fade
    /// The cover's develop runs backwards.
    case undevelop
}

extension EnvironmentValues {
    /// How `DevelopingCover` lets a cover go. `.fade` unless a platform chooses otherwise.
    @Entry var coverRemoval = CoverRemoval.fade
}

/// One cover at a stage of its develop, from 0 (blank) to 1 (full colour). Animatable, so a develop is one smooth,
/// interruptible move. Reduce Motion fades the finished image instead.
struct CoverPrint: View, Animatable {
    let image: CGImage
    var developed: Double
    var reduceMotion = false

    nonisolated var animatableData: Double {
        get { developed }
        set { developed = newValue }
    }

    nonisolated private static var shaders: ShaderLibrary {
        #if SWIFT_PACKAGE
        ShaderLibrary.bundle(.module)
        #else
        ShaderLibrary.default
        #endif
    }

    var body: some View {
        let picture = Image(decorative: image, scale: 1)
            .resizable()
            .interpolation(.high)
            .aspectRatio(contentMode: .fill)
        if reduceMotion || developed >= 1 {
            picture.opacity(reduceMotion ? min(max(developed, 0), 1) : 1)
        } else if developed <= 0.0005 {
            picture.opacity(0)
        } else {
            let progress = developed
            picture.visualEffect { content, proxy in
                let cell = max(2.5, min(proxy.size.width, proxy.size.height) / 46)
                return content.layerEffect(Self.shaders.coverDevelop(.float2(proxy.size), .float(progress), .float(cell)),
                                           maxSampleOffset: CGSize(width: cell, height: cell))
            }
        }
    }
}
