import SwiftUI

/// Where a model is fetched on the Models page: one button with the download's size, which becomes the download's
/// progress in place, with its phase, bytes and Cancel, and says plainly what to do if it stops.
struct MobileModelDownloadControl: View {
    let pack: MobilePack
    let downloads: MobileModelDownloads
    /// Something else is busy with the models: a folder import, or the other model's download.
    var disabled = false
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var activity: MobileModelDownloads.Activity? {
        downloads.activity?.pack == pack ? downloads.activity : nil
    }

    var body: some View {
        Group {
            if let activity {
                MobileModelDownloadProgress(activity: activity, downloads: downloads)
                    .transition(reduceMotion ? .opacity : .opacity.combined(with: .scale(scale: 0.97, anchor: .topLeading)))
            } else {
                MobileModelDownloadButton(pack: pack, bytes: downloads.bytes(for: pack)) { downloads.download(pack) }
                    .disabled(disabled || downloads.isActive)
                    .transition(.opacity)
            }
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.panel, value: activity == nil)
    }
}

/// "Download Detailed" with its size, in the studio's capsule.
private struct MobileModelDownloadButton: View {
    let pack: MobilePack
    let bytes: Int64?
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: "arrow.down.circle")
                Text("Download \(pack.shortName)")
                if let bytes {
                    Text(MobileSetupFacts.size(bytes))
                        .foregroundStyle(.white.opacity(0.72))
                        .monospacedDigit()
                }
            }
        }
        .buttonStyle(MobileStudioButtonStyle(pack == .turbo ? .secondary : .primary))
        .accessibilityLabel("Download the \(pack.plainName)")
        .accessibilityValue(bytes.map(MobileSetupFacts.size) ?? "")
        .accessibilityHint("Downloads from Hugging Face and keeps going in the background.")
        .accessibilityIdentifier("models-download-\(pack.rawValue)")
    }
}

/// The download in progress: what it is doing, a bar for the bytes, and Cancel; or why it stopped, with Resume.
private struct MobileModelDownloadProgress: View {
    let activity: MobileModelDownloads.Activity
    let downloads: MobileModelDownloads
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var stoppedMessage: String? {
        if case let .stopped(message) = activity.phase { return message }
        return nil
    }

    private var title: String {
        switch activity.phase {
        case .downloading: "Downloading"
        case .checking: "Checking files"
        case .installing: "Installing"
        case .stopped: "Download stopped"
        }
    }

    private var amount: String {
        switch activity.phase {
        case .installing: "Moving the model into place"
        case .checking: "\(MobileSetupFacts.size(activity.done)) of \(MobileSetupFacts.size(activity.total)) checked"
        case .downloading, .stopped: "\(MobileSetupFacts.size(activity.done)) of \(MobileSetupFacts.size(activity.total))"
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .firstTextBaseline) {
                Text(title)
                    .font(.subheadline.weight(.semibold))
                    .contentTransition(.opacity)
                Spacer(minLength: 8)
                if let fraction = activity.fraction, stoppedMessage == nil {
                    Text(fraction.formatted(.percent.precision(.fractionLength(0))))
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                        .contentTransition(.numericText(value: fraction))
                }
            }
            MobileModelDownloadBar(fraction: activity.fraction, stopped: stoppedMessage != nil)
            Text(amount)
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.secondary)
                .contentTransition(.numericText())
            if let stoppedMessage {
                Label(stoppedMessage, systemImage: "exclamationmark.circle")
                    .font(.footnote)
                    .foregroundStyle(StudioPalette.pink)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("models-download-message")
            }
            MobileModelDownloadActions(stopped: stoppedMessage != nil, installing: activity.phase == .installing,
                                       resume: downloads.resume, cancel: downloads.cancel)
        }
        .padding(14)
        .background(.white.opacity(0.05), in: .rect(cornerRadius: 10))
        .animation(reduceMotion ? nil : MobileStudioMotion.progress, value: activity.done)
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.layout, value: activity.phase)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(title)
        .accessibilityValue(amount)
        .accessibilityIdentifier("models-download-progress-\(activity.pack.rawValue)")
    }
}

/// A slim determinate bar in the studio's ink, pink once stopped, indeterminate only while the folder moves into
/// place, which reports no bytes.
private struct MobileModelDownloadBar: View {
    let fraction: Double?
    let stopped: Bool

    var body: some View {
        if let fraction {
            ProgressView(value: fraction)
                .tint(stopped ? StudioPalette.pink : StudioPalette.ink)
                .accessibilityHidden(true)
        } else {
            ProgressView()
                .progressViewStyle(.linear)
                .tint(StudioPalette.ink)
                .accessibilityHidden(true)
        }
    }
}

private struct MobileModelDownloadActions: View {
    let stopped: Bool
    let installing: Bool
    let resume: () -> Void
    let cancel: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            if stopped {
                Button("Resume", systemImage: "arrow.clockwise", action: resume)
                    .buttonStyle(MobileStudioButtonStyle(.primary))
                    .accessibilityIdentifier("models-download-resume")
            } else {
                Text("Keeps going in the background.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            Button("Cancel", role: .cancel, action: cancel)
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .disabled(installing)
                .accessibilityHint("Stops the download and removes what it fetched.")
                .accessibilityIdentifier("models-download-cancel")
        }
    }
}
