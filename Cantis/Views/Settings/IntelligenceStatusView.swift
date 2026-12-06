import SwiftUI

/// What Apple Intelligence can do on this Mac, as Settings shows it: a mark for the feature, a lamp, the state in a
/// word or two and, beneath, what it means or what to do, with a way to System Settings when that is where it's fixed.
struct IntelligenceStatusView: View {
    enum Feature { case lyrics, covers }

    let feature: Feature
    let status: IntelligenceStatus

    @Environment(\.openURL) private var openURL

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            mark
                .frame(width: 30, height: 30)
                // A feature that can't run here loses its ink.
                .saturation(status.lamp == .off ? 0 : 1)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 7) {
                    Circle()
                        .fill(status.lamp.color)
                        .frame(width: 7, height: 7)
                        .shadow(color: status.lamp == .ready ? StudioPalette.cobalt.opacity(0.8) : .clear, radius: 3)
                    Text(status.title)
                        .font(.system(size: 13, weight: .semibold))
                }
                Text(status.detail)
                    .font(.system(size: 13, design: .serif).italic())
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                if let url = status.settingsURL {
                    Button("Open System Settings…") { openURL.intelligenceSettings(url) }
                        .buttonStyle(.studioSecondary)
                        .padding(.top, 4)
                }
            }
        }
        .accessibilityElement(children: .contain)
    }

    @ViewBuilder private var mark: some View {
        switch feature {
        case .lyrics:
            // The lyric ink's nib on a ruled card.
            ZStack {
                RoundedRectangle(cornerRadius: 6).fill(Color(white: 0.1))
                VStack(spacing: 5) {
                    ForEach(0..<3, id: \.self) { _ in Rectangle().fill(StudioPalette.rule).frame(height: 0.75) }
                }
                .padding(.horizontal, 6)
                InkNib()
                    .frame(width: 8, height: 15)
                    .rotationEffect(.degrees(-32), anchor: .bottom)
                    .offset(x: 3, y: -1)
            }
            .overlay { RoundedRectangle(cornerRadius: 6).strokeBorder(StudioPalette.rule, lineWidth: 0.7) }
        case .covers:
            RecordSleeve(print: .horizon, lifted: status.lamp == .ready)
        }
    }
}

/// One feature's state, worded for Settings.
struct IntelligenceStatus: Equatable {
    enum Lamp: Equatable {
        case ready, off, checking

        var color: Color {
            switch self {
            case .ready: StudioPalette.cobalt
            case .off: StudioPalette.pink
            case .checking: Color.secondary
            }
        }
    }

    let lamp: Lamp
    let title: String
    let detail: String
    /// Where the musician fixes this in System Settings, if that is where.
    var settingsURL: URL? = nil

    static func lyrics(_ availability: IntelligenceAvailability) -> IntelligenceStatus {
        switch availability {
        case .available:
            IntelligenceStatus(lamp: .ready, title: "Ready",
                               detail: "Writes and refines lyrics on this Mac, shaped to each take’s length.")
        case .unavailable(let issue):
            IntelligenceStatus(lamp: issue.kind == .modelNotReady ? .checking : .off, title: issue.title,
                               detail: issue.recovery ?? issue.message, settingsURL: issue.settingsURL)
        }
    }

    static func covers(_ capability: CoverArtist.Capability) -> IntelligenceStatus {
        switch capability {
        case .unknown:
            IntelligenceStatus(lamp: .checking, title: "Checking…", detail: "Finding out what this Mac can draw.")
        case .automatic:
            IntelligenceStatus(lamp: .ready, title: "Automatic",
                               detail: "Apple Intelligence draws covers from each take’s lyrics, brief and style, and new takes can get one as they render.")
        case .playground:
            IntelligenceStatus(lamp: .ready, title: "Image Playground",
                               detail: "Covers are drawn in Image Playground inside the cover desk, seeded from the take.")
        case .unavailable(let issue):
            IntelligenceStatus(lamp: issue.kind == .modelNotReady ? .checking : .off, title: issue.title,
                               detail: issue.coverLine, settingsURL: issue.settingsURL)
        }
    }
}
