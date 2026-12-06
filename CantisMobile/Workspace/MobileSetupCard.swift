import SwiftUI
import UIKit

/// Plain-language names and device facts for the mobile model setup page.
enum MobileSetupFacts {
    /// "iPhone" or "iPad" on those devices. Compatibility runs on a Mac or Vision Pro get a neutral word.
    static var device: String {
        guard let named = namedDevice else { return "device" }
        return named
    }

    /// Where the prepared folder appears in the Files app, when this is a real iPhone or iPad.
    static var filesLocation: String? { namedDevice.map { "On My \($0) › Cantis" } }

    static let preparationGuide = URL(string: "https://github.com/Team-AER/Cantis/blob/main/tools/coreai/README.md")!

    private static var namedDevice: String? {
        let process = ProcessInfo.processInfo
        guard !process.isiOSAppOnMac, !process.isiOSAppOnVision, !process.isMacCatalystApp else { return nil }
        switch UIDevice.current.userInterfaceIdiom {
        case .phone: return "iPhone"
        case .pad: return "iPad"
        default: return nil
        }
    }

    static func freeBytes(in folder: URL = .documentsDirectory) -> Int64? {
        let values = try? folder.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }

    static func size(_ bytes: Int64) -> String {
        bytes.formatted(.byteCount(style: .file))
    }
}

extension MobilePack {
    var plainName: String { (self == .sft ? DiTVariant.sft : .turbo).modelName }
}

/// One numbered step of the setup card. VoiceOver reads the number, title and detail together.
struct MobileSetupStep: View {
    let number: Int
    let total: Int
    let title: String
    let detail: String

    @ScaledMetric(relativeTo: .headline) private var badge = 28.0

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            ZStack {
                Circle().strokeBorder(StudioPalette.ink, lineWidth: 1.2)
                Text(number, format: .number).font(.subheadline.weight(.semibold).monospacedDigit())
            }
            .foregroundStyle(.white)
            .frame(width: badge, height: badge)
            .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 5 }
            VStack(alignment: .leading, spacing: 4) {
                Text(title).font(.headline)
                Text(detail)
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Step \(number) of \(total). \(title)")
        .accessibilityValue(detail)
    }
}

/// A studio panel: the same surface and hairline used by the setup card, add-on and file checks.
struct MobileSetupPanel<Content: View>: View {
    var highlighted = false
    @ViewBuilder let content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 16) { content }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(20)
            .background(StudioPalette.panel, in: .rect(cornerRadius: 12))
            .overlay {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(highlighted ? StudioPalette.ink.opacity(0.6) : StudioPalette.rule)
                    .allowsHitTesting(false)
            }
    }
}

/// The name block shared by the setup and ready cards. The add-on says it is optional.
struct MobileSetupTitle: View {
    let pack: MobilePack
    let large: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(pack.plainName)
                .font(large ? .system(.title, design: .default, weight: .semibold) : .headline)
                .tracking(large ? -0.6 : 0)
                .foregroundStyle(.white)
            if pack == .turbo {
                Text("Optional")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isHeader)
    }
}

/// What a musician can do before any model is installed.
struct MobileSetupWithoutModel: View {
    var body: some View {
        Text("Playback, importing recordings and Mix work without a model.")
            .font(.footnote)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }
}
