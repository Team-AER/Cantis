import SwiftUI

/// Apple Intelligence's place in Models, the studio's settings: whether lyrics and covers can be made on this device,
/// what to do when they can't, and "Make a cover for each new take", offered only while covers are made
/// automatically.
struct MobileIntelligencePanel: View {
    @Bindable var intelligence: MobileIntelligence
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        MobileSetupPanel {
            VStack(alignment: .leading, spacing: 3) {
                Label {
                    Text("Apple Intelligence")
                } icon: {
                    Image(systemName: "apple.intelligence").foregroundStyle(StudioPalette.ink)
                }
                .font(.headline)
                .foregroundStyle(.white)
                Text("Lyrics · Covers")
                    .font(.caption.weight(.medium))
                    .textCase(.uppercase)
                    .tracking(0.8)
                    .foregroundStyle(StudioPalette.ink)
            }
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.isHeader)
            if intelligence.isEligible {
                VStack(alignment: .leading, spacing: 0) {
                    row("Lyrics", status: lyricStatus, ready: intelligence.lyricAvailability == .available,
                        detail: lyricDetail, identifier: "lyrics")
                    Divider().overlay(StudioPalette.rule)
                    row("Covers", status: coverStatus, ready: intelligence.artist.capability.route == .generated || intelligence.artist.capability.route == .playground,
                        detail: coverDetail, identifier: "covers")
                }
                if intelligence.coversAreAutomatic {
                    Divider().overlay(StudioPalette.rule)
                    Toggle(isOn: $intelligence.coverEachTake) {
                        VStack(alignment: .leading, spacing: 3) {
                            Text("Make a cover for each new take")
                                .font(.subheadline.weight(.medium))
                            Text(intelligence.artist.capability.drawsUnattended
                                 ? "Apple Intelligence draws one while the take is pressed, and the jacket develops into it."
                                 : "A studio print is pressed with the take. Image Playground can’t draw unattended, so the take’s page then offers an Apple Intelligence cover.")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .tint(StudioPalette.cobalt)
                    .accessibilityIdentifier("intelligence-cover-each-take")
                    .transition(.opacity)
                }
            } else {
                Text("This device can’t run Apple Intelligence, so Cantis can’t write lyrics or make covers here.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout, value: intelligence.coversAreAutomatic)
    }

    private func row(_ title: String, status: String, ready: Bool, detail: String?, identifier: String) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) {
                Text(title).font(.subheadline.weight(.medium))
                Spacer(minLength: 12)
                Label(status, systemImage: ready ? "checkmark.circle.fill" : "circle.dashed")
                    .font(.subheadline)
                    .foregroundStyle(ready ? StudioPalette.ink : .secondary)
                    .multilineTextAlignment(.trailing)
            }
            if let detail {
                Text(detail)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.vertical, 9)
        .frame(minHeight: 36)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("intelligence-\(identifier)")
    }

    private var lyricStatus: String {
        switch intelligence.lyricAvailability {
        case nil: "Checking…"
        case .available?: "Ready"
        case .unavailable(let issue)?: issue.title
        }
    }

    private var lyricDetail: String? {
        switch intelligence.lyricAvailability {
        case .available?: "Write lyrics in Compose’s Style & lyrics."
        case .unavailable(let issue)?: [issue.message, issue.recovery].compactMap(\.self).joined(separator: " ")
        case nil: nil
        }
    }

    private var coverStatus: String {
        switch intelligence.artist.capability {
        case .unknown: "Checking…"
        case .automatic: "Automatic"
        case .playground: "Image Playground"
        case .pressed: "Studio prints only"
        case .unavailable(let issue): issue.title
        }
    }

    private var coverDetail: String? {
        switch intelligence.artist.capability {
        case .unknown: nil
        case .automatic:
            "Make cover on a take’s page: Apple Intelligence draws four covers from the take’s lyrics, brief and style."
        case .playground:
            "Make cover on a take’s page: Image Playground draws in the cover desk, seeded from the take. Choose Done to put it on the jacket."
        case .pressed:
            "Image Playground isn’t available here, so Apple Intelligence art-directs and Cantis presses four studio prints. Turn on Apple Intelligence in Settings and let Image Playground download to draw covers."
        case .unavailable(let issue):
            [issue.message, issue.recovery, "You can still choose a cover from Photos or Files on a take’s page."]
                .compactMap(\.self).joined(separator: " ")
        }
    }
}
