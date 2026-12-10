import SwiftUI

/// The Sounds page's one iCloud switch, with what sync is doing in plain words and, when something is in the way,
/// the one thing that helps. While it's off it explains what turning it on does.
struct SoundCloudCard: View {
    let sync: SoundSync

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var choosingAccount = false

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Label("Sounds in iCloud", systemImage: "icloud")
                    .font(.headline)
                    .labelStyle(.titleAndIcon)
                    .foregroundStyle(sync.isAvailableInThisBuild ? .primary : .secondary)
                Spacer(minLength: 8)
                // A build that can't reach iCloud says so quietly, without a switch that can't move.
                if sync.isAvailableInThisBuild {
                    Toggle("Keep sounds in iCloud", isOn: Binding(get: { sync.isEnabled }, set: { on in
                        withAnimation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout) { sync.setEnabled(on) }
                    }))
                    .toggleStyle(.switch).labelsHidden().tint(StudioPalette.cobalt)
                    .accessibilityIdentifier("sounds-icloud-switch")
                }
            }
            details
                .font(.callout)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .transition(.opacity)
                .id(stateKey)
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 12))
        .overlay { RoundedRectangle(cornerRadius: 12).strokeBorder(needsAttention ? StudioPalette.pink.opacity(0.5) : StudioPalette.rule) }
        .animation(reduceMotion ? StudioMotion.reduced : StudioMotion.layout, value: stateKey)
        .accessibilityElement(children: .contain)
    }

    /// Changes whenever the words change kind, so the card cross-fades between them rather than jumping.
    private var stateKey: String {
        guard sync.isAvailableInThisBuild else { return "build" }
        switch sync.status {
        case .off: return "off"
        case .unavailable(let reason): return "unavailable-\(reason.rawValue)"
        case .syncing: return "syncing"
        case .upToDate: return "upToDate"
        }
    }

    private var needsAttention: Bool {
        guard sync.isEnabled, case .unavailable(let reason) = sync.status else { return false }
        return [.notSignedIn, .storageFull, .accountChanged, .restricted].contains(reason)
    }

    @ViewBuilder private var details: some View {
        if !sync.isAvailableInThisBuild {
            Text("iCloud isn’t available in this build of Cantis. Your sounds stay on this Mac.")
                .font(.caption)
        } else {
            switch sync.status {
            case .off: explanation
            case .unavailable(let reason): unavailable(reason)
            case .syncing(let progress): syncing(progress)
            case .upToDate(let date): upToDate(date)
            }
        }
    }

    /// What turning it on does, before it's on.
    @ViewBuilder private var explanation: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Your recordings and the versions you tune from them go to your private iCloud, so your other Macs, iPhone and iPad can use them.")
            Text("Cantis has no account and no server. Takes and mixes stay on the device that made them.")
            Text("Off until you turn it on, on each device. Turning it off keeps every sound on this Mac.")
                .font(.caption).foregroundStyle(.tertiary)
        }
    }

    @ViewBuilder private func upToDate(_ date: Date?) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(contents)
            if let held { Text(held).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
            if let date {
                Text("Up to date · checked \(date, format: .relative(presentation: .named))")
                    .font(.caption).foregroundStyle(.tertiary)
            } else {
                Text("Up to date").font(.caption).foregroundStyle(.tertiary)
            }
        }
    }

    @ViewBuilder private func syncing(_ progress: SoundSyncProgress) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(contents)
            if let held { Text(held).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true) }
            HStack(spacing: 6) {
                SoundCloudGlyph(badge: progress.downloads > 0 ? .receiving(fraction: fraction(progress)) : .sending(bytes: 0), size: 13)
                Text(movement(progress)).contentTransition(.numericText())
            }
            .font(.caption)
            if progress.downloads > 0, let value = fraction(progress) {
                PressingGroove(fraction: value).accessibilityLabel("Receiving sounds")
            }
        }
    }

    private func fraction(_ progress: SoundSyncProgress) -> Double? {
        progress.bytesToReceive > 0 ? Double(progress.bytesReceived) / Double(progress.bytesToReceive) : nil
    }

    private func movement(_ progress: SoundSyncProgress) -> String {
        var parts: [String] = []
        if progress.downloads > 0 {
            let total = progress.bytesToReceive > 0 ? ", \(StorageMeter.format(progress.bytesReceived)) of \(StorageMeter.format(progress.bytesToReceive))" : ""
            parts.append("Receiving \(Self.count(progress.downloads, "file"))\(total)")
        }
        if progress.changesToSend > 0 {
            let size = progress.bytesToSend > 0 ? ", \(StorageMeter.format(progress.bytesToSend))" : ""
            parts.append("Sending \(Self.count(progress.changesToSend, "change"))\(size)")
        }
        if parts.isEmpty { return "Checking iCloud…" }
        return parts.joined(separator: " · ")
    }

    static func count(_ value: Int, _ noun: String) -> String { value == 1 ? "1 \(noun)" : "\(value) \(noun)s" }

    /// Sounds this Mac keeps out of the signed-in account, which each say why on their own page.
    private var held: String? {
        let states = sync.sounds.values
        let other = states.filter(\.fromAnotherAccount).count
        let kept = states.filter { $0.keptAfterDeleteElsewhere && !$0.fromAnotherAccount }.count
        var lines: [String] = []
        if other > 0 {
            lines.append(other == 1 ? "1 sound from your previous iCloud account stays on this Mac."
                                    : "\(other) sounds from your previous iCloud account stay on this Mac.")
        }
        if kept > 0 {
            lines.append(kept == 1 ? "1 sound deleted on another device is kept on this Mac."
                                   : "\(kept) sounds deleted on another device are kept on this Mac.")
        }
        return lines.isEmpty ? nil : lines.joined(separator: " ")
    }

    /// "4 sounds with their recordings and 7 versions, 412 MB of your iCloud storage."
    private var contents: String {
        let cloud = sync.cloud
        guard cloud.sounds > 0 else {
            if case .syncing = sync.status { return "Sending your sounds to iCloud for the first time." }
            return "Nothing in iCloud yet."
        }
        let sounds = Self.count(cloud.sounds, "sound")
        let versions = Self.count(cloud.versions, "version")
        let size = cloud.bytes > 0 ? ", \(StorageMeter.format(cloud.bytes)) of your iCloud storage" : ""
        return cloud.versions > 0 ? "\(sounds) with their recordings and \(versions)\(size)." : "\(sounds) with their recordings\(size)."
    }

    @ViewBuilder private func unavailable(_ reason: SoundSyncUnavailable) -> some View {
        switch reason {
        case .notSignedIn:
            attention("Sign in to iCloud to keep your sounds there. Sounds on this Mac keep working.",
                      action: "Open System Settings…", perform: SystemSettingsLink.openAccount)
        case .storageFull:
            let waiting = sync.waitingForRoom
            attention(waiting > 0
                      ? "Your iCloud storage is full. \(waiting == 1 ? "A recording or version" : "\(waiting) recordings and versions") on this Mac can’t be sent until there’s room. Those already in iCloud keep working everywhere."
                      : "Your iCloud storage is full. New recordings and versions stay on this Mac until there’s room. Those already in iCloud keep working everywhere.",
                      action: "Manage iCloud storage…", perform: SystemSettingsLink.openCloudStorage)
        case .accountChanged:
            VStack(alignment: .leading, spacing: 8) {
                Text("A different iCloud account is signed in on this Mac. Nothing syncs until you choose.")
                Text("Using this account brings its sounds to this Mac. The sounds already here stay on this Mac without joining it, and sync with their own account when it’s back. Nothing is deleted from either account.")
                    .font(.caption).foregroundStyle(.tertiary)
                    .fixedSize(horizontal: false, vertical: true)
                HStack(spacing: 10) {
                    Button(choosingAccount ? "Switching…" : "Use this account") {
                        choosingAccount = true
                        Task {
                            await sync.useCurrentAccount()
                            choosingAccount = false
                        }
                    }
                    .buttonStyle(.studioSecondary).disabled(choosingAccount)
                    Button("Turn off iCloud") { sync.setEnabled(false) }.buttonStyle(.link)
                }
            }
        case .restricted:
            Text("iCloud is turned off for Cantis by Screen Time or this Mac’s management. Your sounds stay on this Mac.")
        case .network:
            Text("Waiting for a connection. Changes go to iCloud when this Mac is back online.")
        case .temporarilyUnavailable:
            Text("iCloud isn’t answering yet. Cantis tries again on its own.")
        case .iCloudDataRemoved:
            Text("Cantis’ data was removed from iCloud. Your sounds on this Mac are safe. Turn this on to send them again.")
        case .notInThisBuild:
            Text("iCloud isn’t available in this build of Cantis. Your sounds stay on this Mac.").font(.caption)
        }
    }

    private func attention(_ message: String, action: String, perform: @escaping () -> Void) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(message)
            Button(action, action: perform).buttonStyle(.studioSecondary)
        }
    }
}
