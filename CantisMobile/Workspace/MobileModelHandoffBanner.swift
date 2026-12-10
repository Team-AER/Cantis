import SwiftUI

/// Hears a model package opened in Cantis and shows its import over every page, since one can arrive by AirDrop
/// whichever page is open. Applied once, at the top of the window.
struct MobileModelHandoffReceiver: ViewModifier {
    let handoff: MobileModelHandoff
    let installer: MobilePackInstaller
    let studio: MobileStudio

    func body(content: Content) -> some View {
        content
            .onOpenURL { url in
                if MobileModelHandoff.accepts(url) { handoff.receive(url, installer: installer, studio: studio) }
            }
            .overlay(alignment: .top) { MobileModelHandoffBanner(handoff: handoff, installer: installer) }
    }
}

/// "Adding the Detailed model from your Mac", with the installer's step and Cancel, then how it went. It drops in
/// from the top edge and leaves the same way; with Reduce Motion it fades.
struct MobileModelHandoffBanner: View {
    let handoff: MobileModelHandoff
    let installer: MobilePackInstaller
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.horizontalSizeClass) private var sizeClass

    var body: some View {
        ZStack {
            if let stage = handoff.stage {
                card(stage)
                    .transition(reduceMotion ? .opacity : .move(edge: .top).combined(with: .opacity))
            }
        }
        .animation(MobileStudioMotion.motion(MobileStudioMotion.panel, reduceMotion: reduceMotion), value: handoff.stage)
        .sensoryFeedback(trigger: handoff.stage) { _, stage in
            switch stage {
            case .installed?: .success
            case .failed?: .error
            default: nil
            }
        }
        .onChange(of: handoff.stage) { _, stage in
            if let stage, stage != .importing { AccessibilityNotification.Announcement(title(stage)).post() }
        }
    }

    private var model: String { handoff.pack?.plainName ?? "model" }

    private func title(_ stage: MobileModelHandoff.Stage) -> String {
        switch stage {
        case .importing: "Adding the \(model) from your Mac"
        case .installed: "The \(model) is ready"
        case .alreadyInstalled: "The \(model) is already here"
        case .failed: "Couldn’t add the \(model)"
        }
    }

    private func card(_ stage: MobileModelHandoff.Stage) -> some View {
        HStack(alignment: .center, spacing: 14) {
            MobileModelHandoffMark(stage: stage)
            VStack(alignment: .leading, spacing: 3) {
                heading(stage)
                Text(detail(stage))
                    .font(.footnote)
                    .foregroundStyle(stage.isFailure ? StudioPalette.pink : .secondary)
                    .lineLimit(stage.isFailure ? 4 : 2)
                    .fixedSize(horizontal: false, vertical: true)
                    .contentTransition(.opacity)
                    .animation(MobileStudioMotion.fade, value: step)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityElement(children: .combine)
            if stage == .importing {
                Button("Cancel") { installer.cancel() }
                    .buttonStyle(MobileStudioButtonStyle(.secondary))
            } else {
                Button("Dismiss", systemImage: "xmark") { handoff.dismiss() }
                    .labelStyle(.iconOnly)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
            }
        }
        .padding(.leading, 16)
        .padding(.trailing, 10)
        .padding(.vertical, 10)
        .frame(maxWidth: 460)
        .background(.regularMaterial, in: .rect(cornerRadius: 22))
        .overlay { RoundedRectangle(cornerRadius: 22).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
        .padding(.horizontal, sizeClass == .regular ? 24 : 12)
        .padding(.top, 6)
        .accessibilityIdentifier("model-handoff")
    }

    /// The plain sentence with the model's name in the studio's serif italic.
    private func heading(_ stage: MobileModelHandoff.Stage) -> Text {
        let name = Text(model).font(.system(.headline, design: .serif).italic().weight(.regular))
        return switch stage {
        case .importing: Text("Adding the \(name)")
        case .installed: Text("The \(name) is ready")
        case .alreadyInstalled: Text("The \(name) is already here")
        case .failed: Text("Couldn’t add the \(name)")
        }
    }

    /// The installer's step in plain words; its file names belong to the folder import's own progress row.
    private var step: String {
        switch installer.phase {
        case let phase? where phase.hasPrefix("Copying"): "Copying the files"
        case let phase? where phase.hasPrefix("Verifying"): "Checking the files"
        default: "Reading the model"
        }
    }

    private func detail(_ stage: MobileModelHandoff.Stage) -> String {
        let device = MobileSetupFacts.device
        switch stage {
        case .importing:
            return "From your Mac · " + step
        case .installed:
            return handoff.pack == .turbo ? "Choose Fast under Advanced in Compose for quicker takes." : "Make 15 and 30 second takes on this \(device)."
        case .alreadyInstalled:
            return "Nothing was copied. It’s ready in Compose."
        case .failed(let reason):
            return reason
        }
    }
}

/// The card's leading mark: the installer working, a check that lands with a bounce, or a warning.
private struct MobileModelHandoffMark: View {
    let stage: MobileModelHandoff.Stage

    var body: some View {
        ZStack {
            if stage == .importing {
                ProgressView().controlSize(.regular)
            } else {
                Image(systemName: stage.isFailure ? "exclamationmark.circle" : "checkmark.circle.fill")
                    .font(.title2)
                    .foregroundStyle(stage.isFailure ? StudioPalette.pink : StudioPalette.ink)
                    .symbolEffect(.bounce, value: stage)
                    .transition(.symbolEffect(.drawOn))
            }
        }
        .frame(width: 30, height: 30)
        .accessibilityHidden(true)
    }
}

private extension MobileModelHandoff.Stage {
    var isFailure: Bool {
        if case .failed = self { return true }
        return false
    }
}
