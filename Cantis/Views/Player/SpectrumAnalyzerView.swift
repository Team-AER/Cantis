import SwiftUI

/// Dotted level strips use the same cool-to-warm spectrum as the Cantis site.
struct SpectrumAnalyzerView: View {
    let magnitudes: [Float]

    var body: some View {
        VStack(spacing: 4) {
            Canvas { context, size in
                let columns = 36
                let rows = 17
                let pitch = size.width / CGFloat(columns)
                let rowHeight = size.height / CGFloat(rows)
                var unlit = Path()
                for column in 0..<columns {
                    let band = magnitudes.isEmpty ? 0 : magnitudes[column * magnitudes.count / columns]
                    let litRows = Int((max(0, min(1, band)) * Float(rows)).rounded())
                    var lit = Path()
                    for row in 0..<rows {
                        let cell = CGRect(x: CGFloat(column) * pitch + 0.5,
                                          y: size.height - CGFloat(row + 1) * rowHeight,
                                          width: max(1, pitch - 2), height: max(1, rowHeight - 1.5))
                        if row < litRows {
                            lit.addRect(cell)
                        } else {
                            unlit.addRect(cell)
                        }
                    }
                    let fraction = Double(column) / Double(columns - 1)
                    let color = StudioPalette.ink.mix(with: StudioPalette.pink, by: fraction)
                    context.fill(lit, with: .color(color))
                }
                context.fill(unlit, with: .color(.white.opacity(0.05)))
            }
            HStack {
                Text("Bass")
                Spacer()
                Text("Treble")
            }
            .font(.caption2.monospaced()).foregroundStyle(.secondary)
        }
        .accessibilityHidden(true)
    }
}
