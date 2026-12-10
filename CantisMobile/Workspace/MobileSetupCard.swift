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
    /// "Detailed" or "Fast", for buttons that already say what they do.
    var shortName: String { (self == .sft ? DiTVariant.sft : .turbo).plainName }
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

/// The second way to install a model: a folder prepared on a Mac with `prepare_mobile_model.py`, copied in through
/// Files or Finder, or chosen here and copied by `MobilePackInstaller`. Shows the import's progress in place.
struct MobileModelImportOption: View {
    let pack: MobilePack
    let installer: MobilePackInstaller
    /// The add-on offers the import as a quiet line under its download.
    var compact = false
    var disabled = false
    let choose: () -> Void

    private var guidance: String {
        let place = MobileSetupFacts.filesLocation.map { "Files › \($0)" } ?? "Cantis’s Documents folder"
        return "Copy the \(pack.rawValue) folder made with the Cantis model tools into \(place) and tap Check installed files, or choose it here. Importing keeps the original."
    }

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 6 : 10) {
            if !compact {
                Text("Or import a folder prepared on a Mac")
                    .font(.subheadline.weight(.semibold))
                Text(guidance)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                Link(destination: MobileSetupFacts.preparationGuide) {
                    Label("How to prepare the folder", systemImage: "arrow.up.right.square")
                        .font(.footnote.weight(.medium))
                        .frame(minHeight: 44, alignment: .leading)
                        .contentShape(Rectangle())
                }
                .foregroundStyle(StudioPalette.ink)
                .accessibilityHint("Opens the model preparation guide on GitHub")
            }
            if installer.pack == pack, let progress = installer.phase {
                MobileModelImportProgress(progress: progress, cancel: installer.cancel)
            } else {
                importButton
            }
            if installer.pack == pack, !installer.isInstalling, let message = installer.message {
                Label(message, systemImage: installer.outcome == .failed ? "exclamationmark.circle" : "info.circle")
                    .font(.footnote)
                    .foregroundStyle(installer.outcome == .failed ? StudioPalette.pink : .secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder private var importButton: some View {
        let button = Button(action: choose) {
            Label(compact ? "Import a folder instead" : "Import a folder", systemImage: "folder")
        }
        .accessibilityHint("Choose the \(pack.rawValue) folder in Files. Cantis copies it and checks it.")
        .accessibilityIdentifier("models-import-\(pack.rawValue)")
        .disabled(disabled)
        if compact {
            button
                .font(.footnote.weight(.medium))
                .foregroundStyle(StudioPalette.ink)
                .frame(minHeight: 44)
                .buttonStyle(.plain)
                .hoverEffect(.highlight)
        } else {
            button.buttonStyle(MobileStudioButtonStyle(.secondary))
        }
    }
}

/// A folder import copying and checking, with Cancel.
private struct MobileModelImportProgress: View {
    let progress: String
    let cancel: () -> Void

    var body: some View {
        HStack(spacing: 12) {
            ProgressView()
            Text(progress)
                .font(.subheadline)
                .lineLimit(2)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button("Cancel", action: cancel).buttonStyle(MobileStudioButtonStyle(.secondary))
        }
        .padding(12)
        .background(.white.opacity(0.05), in: .rect(cornerRadius: 10))
        .accessibilityElement(children: .contain)
    }
}
