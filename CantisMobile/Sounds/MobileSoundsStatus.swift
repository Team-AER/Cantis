import SwiftUI

/// Why sound sync can't run, in the musician's words, and the one thing that helps.
struct MobileSoundProblem: Equatable {
    enum Action: Equatable {
        case openSettings, useThisAccount, importFile, tryAgain, sendAgain
    }

    let title: String
    let detail: String
    let action: Action?

    var actionTitle: String? {
        switch action {
        case .openSettings: "Open Settings"
        case .useThisAccount: "Sync with this account"
        case .importFile: "Import a sound file…"
        case .tryAgain: "Try again"
        case .sendAgain: "Send them to iCloud again"
        case nil: nil
        }
    }

    init(title: String, detail: String, action: Action?) {
        self.title = title
        self.detail = detail
        self.action = action
    }

    init(_ reason: SoundSyncUnavailable, device: String) {
        switch reason {
        case .notSignedIn:
            self.init(title: "Not signed in to iCloud",
                      detail: "Sounds already on this \(device) keep working. Sign in to iCloud in Settings to get new ones and send changes.",
                      action: .openSettings)
        case .storageFull:
            self.init(title: "iCloud storage is full",
                      detail: "Changes from this \(device) can’t be sent until there’s room. The sounds already in iCloud still work here. Free up space or choose a larger plan in Settings.",
                      action: .openSettings)
        case .accountChanged:
            self.init(title: "A different iCloud account is signed in",
                      detail: "Nothing is deleted from either account. Sounds from the previous account stay on this \(device) and aren’t sent to this one, and they sync with it again when it signs back in. Sync with this account to get its sounds. To add one of the others to this account, open it and choose Add to This iCloud Account.",
                      action: .useThisAccount)
        case .notInThisBuild:
            self.init(title: "iCloud isn’t available in this build",
                      detail: "This copy of Cantis was built without iCloud, so sounds stay on this \(device). Import a version file to bring a sound here.",
                      action: .importFile)
        case .restricted:
            self.init(title: "iCloud is turned off for Cantis",
                      detail: "Screen Time or this \(device)’s management doesn’t allow iCloud for Cantis. Sounds already here keep working.",
                      action: .openSettings)
        case .network:
            self.init(title: "Waiting for a connection",
                      detail: "Sounds on this \(device) keep working. Cantis syncs when it’s back online.",
                      action: .tryAgain)
        case .temporarilyUnavailable:
            self.init(title: "iCloud isn’t ready yet",
                      detail: "This often happens just after signing in. Cantis tries again on its own.",
                      action: .tryAgain)
        case .iCloudDataRemoved:
            self.init(title: "Cantis’ data was removed from iCloud",
                      detail: "Your sounds on this \(device) are safe. Sync stays paused here until you send them to iCloud again.",
                      action: .sendAgain)
        }
    }
}

/// The page's sync line: up to date, what is moving, or what is in the way and what to do about it.
struct MobileSoundsStatus: View {
    let shelf: MobileSoundShelf
    let importFile: () -> Void
    @Environment(\.openURL) private var openURL
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    private var sync: SoundSync { shelf.sync }

    var body: some View {
        Group {
            if case .unavailable(let reason) = sync.status {
                MobileSoundProblemCard(problem: MobileSoundProblem(reason, device: MobileSoundShelf.deviceName)) { act($0) }
            } else {
                line
            }
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: sync.status)
    }

    private var line: some View {
        let count = shelf.sounds.count
        let sounds = count == 1 ? "1 sound" : "\(count) sounds"
        return HStack(spacing: 6) {
            switch sync.status {
            case .syncing(let progress):
                Image(systemName: "arrow.triangle.2.circlepath")
                    .symbolEffect(.rotate, options: .repeat(.continuous), isActive: !reduceMotion)
                Text("\(Self.activity(progress)) · \(sounds)")
            case .upToDate:
                Image(systemName: "checkmark.circle")
                Text("iCloud is up to date · \(sounds)")
            default:
                Image(systemName: "icloud")
                Text("Connecting to iCloud · \(sounds)")
            }
        }
        .font(.subheadline)
        .foregroundStyle(.secondary)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("sounds-status")
    }

    static func activity(_ progress: SoundSyncProgress) -> String {
        if progress.downloads > 0 {
            return progress.downloads == 1 ? "Getting 1 file from iCloud" : "Getting \(progress.downloads) files from iCloud"
        }
        if progress.changesToSend > 0 { return "Sending changes to iCloud" }
        return "Syncing with iCloud"
    }

    private func act(_ action: MobileSoundProblem.Action) {
        switch action {
        case .openSettings:
            if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
        case .useThisAccount:
            Task { await sync.useCurrentAccount() }
        case .importFile:
            importFile()
        case .tryAgain:
            sync.refresh()
        case .sendAgain:
            // Turning sync on again is the answer the engine waits for after the data was removed.
            sync.setEnabled(false)
            sync.setEnabled(true)
        }
    }
}

/// Something in the way, said plainly, with its action.
struct MobileSoundProblemCard: View {
    let problem: MobileSoundProblem
    let act: (MobileSoundProblem.Action) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Circle().fill(MobileSoundInk.amber).frame(width: 8, height: 8)
                    .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 5 }
                    .accessibilityHidden(true)
                Text(problem.title).font(.headline)
            }
            Text(problem.detail)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let action = problem.action, let title = problem.actionTitle {
                Button(title) { act(action) }
                    .font(.body.weight(.semibold))
                    .foregroundStyle(StudioPalette.ink)
                    .buttonStyle(.plain)
                    .frame(minHeight: 44, alignment: .leading)
                    .contentShape(Rectangle())
                    .hoverEffect(.highlight)
                    .accessibilityIdentifier("sounds-problem-action")
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
        .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("sounds-problem")
    }
}

/// iCloud for sounds in the masthead: the switch, importing a file, and what iCloud holds. On a phone it is the only
/// way to import; on iPad the masthead also has its own Import button.
struct MobileSoundCloudMenu: View {
    let shelf: MobileSoundShelf
    let importFile: () -> Void

    @State private var confirmingOff: String?

    private var sync: SoundSync { shelf.sync }

    var body: some View {
        Menu {
            Toggle("Keep sounds in iCloud", systemImage: "icloud", isOn: Binding(get: { sync.isEnabled }, set: setEnabled))
                .disabled(!sync.isAvailableInThisBuild && !sync.isEnabled)
            Button("Import a sound file…", systemImage: "square.and.arrow.down", action: importFile)
            Section { Text(summary) }
        } label: {
            HStack(spacing: 6) {
                Image(systemName: sync.isEnabled ? "icloud.fill" : "icloud.slash")
                    .foregroundStyle(sync.isEnabled ? StudioPalette.ink : .secondary)
                Text(sync.isEnabled ? "iCloud" : "iCloud off")
                Image(systemName: "chevron.down")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
            }
            .font(.footnote.weight(.semibold))
            .foregroundStyle(.primary)
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(.white.opacity(0.08), in: Capsule())
            .overlay { Capsule().strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .hoverEffect(.highlight)
        .accessibilityLabel(sync.isEnabled ? "iCloud and import, sounds sync" : "iCloud and import, sync is off")
        .accessibilityIdentifier("sounds-cloud-menu")
        // This device keeps only some files. When some are only in iCloud, say what turning it off leaves behind.
        .confirmationDialog("Turn off iCloud for sounds on this \(MobileSoundShelf.deviceName)?",
                            isPresented: Binding(get: { confirmingOff != nil }, set: { if !$0 { confirmingOff = nil } }),
                            titleVisibility: .visible) {
            Button("Turn Off iCloud", role: .destructive) { sync.setEnabled(false) }
            Button("Keep iCloud On", role: .cancel) {}
        } message: {
            Text(confirmingOff ?? "")
        }
    }

    private func setEnabled(_ on: Bool) {
        guard !on else { return sync.setEnabled(true) }
        let away = shelf.onlyInCloud
        if let warning = MobileSoundShelf.turningOffWarning(versions: away.versions, recordings: away.recordings,
                                                            device: MobileSoundShelf.deviceName) {
            confirmingOff = warning
        } else {
            sync.setEnabled(false)
        }
    }

    private var summary: String {
        guard sync.isEnabled else { return "Sounds stay on this \(MobileSoundShelf.deviceName) until you turn this on." }
        let cloud = sync.cloud
        guard cloud.sounds > 0 else { return "Nothing in iCloud yet." }
        let sounds = cloud.sounds == 1 ? "1 sound" : "\(cloud.sounds) sounds"
        let versions = cloud.versions == 1 ? "1 version" : "\(cloud.versions) versions"
        return "\(sounds) and \(versions), \(StorageMeter.format(cloud.bytes)) of your iCloud storage."
    }
}
