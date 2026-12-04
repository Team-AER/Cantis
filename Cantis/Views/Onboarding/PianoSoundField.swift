import SwiftUI

/// A single surface behind the entire welcome sheet. Both the moving harmonic
/// trace and the engraved grain read the same source clock as the audio timeline.
struct PianoSoundField: View {
    let piano: OnboardingPiano
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private static var resources: Bundle {
        #if SWIFT_PACKAGE
        .module
        #else
        .main
        #endif
    }

    var body: some View {
        GeometryReader { geometry in
            let size = geometry.size
            let time = reduceMotion ? 18.0 : piano.currentTime
            let levels = piano.resonance(at: time)
            Image("PianoResonance", bundle: Self.resources)
                .resizable().interpolation(.high).scaledToFill()
                .frame(width: size.width, height: size.height).clipped()
                .layerEffect(ShaderLibrary.bundle(Self.resources).pianoResonance(
                    .float2(size), .float(time), .float(max(1, piano.duration)),
                    .float3(levels.bass, levels.body, levels.air),
                    .image(Image("PianoHarmonics", bundle: Self.resources))
                ), maxSampleOffset: CGSize(width: 12, height: 12))
        }
        .overlay {
            // Protect type without dividing the window into an artwork card and a form.
            LinearGradient(stops: [.init(color: .black.opacity(0.42), location: 0),
                                   .init(color: .clear, location: 0.70)],
                           startPoint: .leading, endPoint: .trailing)
        }
        .overlay {
            LinearGradient(stops: [.init(color: .black.opacity(0.12), location: 0),
                                   .init(color: .clear, location: 0.24),
                                   .init(color: .black.opacity(0.13), location: 0.55),
                                   .init(color: .black.opacity(0.64), location: 1)],
                           startPoint: .top, endPoint: .bottom)
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}
