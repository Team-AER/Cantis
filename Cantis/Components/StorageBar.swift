import SwiftUI

/// One horizontal bar split by kind.
struct StorageBar: View {
    let usage: [StorageUsage]
    let total: Int64

    var body: some View {
        GeometryReader { proxy in
            HStack(spacing: 1.5) {
                if total > 0 {
                    ForEach(usage.filter { $0.bytes > 0 }) { item in
                        Rectangle()
                            .fill(item.kind.tint)
                            .frame(width: max(2, (proxy.size.width - 1.5 * CGFloat(usage.count)) * CGFloat(item.bytes) / CGFloat(total)))
                    }
                }
                Spacer(minLength: 0)
            }
            .frame(maxWidth: .infinity)
            .background(Color.white.opacity(0.07))
            .clipShape(Capsule())
        }
        .accessibilityHidden(true)
    }
}

extension StorageKind {
    /// Each kind's colour in the usage bar, from the studio palette.
    var tint: Color {
        switch self {
        case .takes: StudioPalette.cobalt
        case .covers: StudioPalette.pink
        case .mixes: StudioPalette.ink
        case .stems: StudioPalette.ink.opacity(0.55)
        case .recordings: Color(white: 0.78)
        case .soundVersions: Color(red: 0.62, green: 0.5, blue: 1)
        case .soundTraining: Color(red: 0.62, green: 0.5, blue: 1).opacity(0.55)
        case .caches: Color(white: 0.42)
        case .models: Color(white: 0.25)
        }
    }
}
