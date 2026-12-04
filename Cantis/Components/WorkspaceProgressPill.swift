import SwiftUI

/// Shows progress through the surface of a toolbar control while its label stays stationary.
struct WorkspaceProgressPill<Content: View>: View {
    let fraction: Double?
    var animatesProgress = true
    @ViewBuilder let content: Content

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        content
            .padding(.horizontal, 9)
            .frame(height: 30)
            .background {
                GeometryReader { geometry in
                    let width = geometry.size.width
                    ZStack(alignment: .leading) {
                        if let fraction {
                            let filled = width * min(1, max(0, fraction))
                            LinearGradient(stops: [
                                .init(color: StudioPalette.cobalt.opacity(0.28), location: 0),
                                .init(color: StudioPalette.ink.opacity(0.23), location: 0.87),
                                .init(color: StudioPalette.ink.opacity(0.07), location: 1)
                            ], startPoint: .leading, endPoint: .trailing)
                            .frame(width: filled)
                            .animation(reduceMotion || !animatesProgress ? nil : .linear(duration: 0.18), value: fraction)
                        } else if reduceMotion {
                            Rectangle().fill(StudioPalette.ink.opacity(0.13))
                        } else {
                            let band = width * 0.65
                            TimelineView(.animation(minimumInterval: 1.0 / 30)) { context in
                                let phase = context.date.timeIntervalSinceReferenceDate
                                    .truncatingRemainder(dividingBy: 1.8) / 1.8
                                LinearGradient(colors: [.clear, StudioPalette.ink.opacity(0.24), .clear],
                                               startPoint: .leading, endPoint: .trailing)
                                    .frame(width: band)
                                    .offset(x: (width + band) * phase - band)
                            }
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
                }
                .clipShape(Capsule())
                .allowsHitTesting(false)
                .accessibilityHidden(true)
            }
            .contentShape(Capsule())
    }
}
