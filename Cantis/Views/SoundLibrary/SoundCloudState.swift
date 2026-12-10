import AppKit
import SwiftUI

/// Where one recording or version stands with iCloud, in the page's words. Nil while sync is off, so a page that
/// doesn't sync shows no iCloud marks at all.
enum SoundCloudBadge: Equatable {
    case inCloud
    case sending(bytes: Int64)
    case receiving(fraction: Double?)
    case onlyHere
    /// In iCloud and not on this Mac yet.
    case notHere(bytes: Int64?)
    /// Over iCloud's size limit: it stays on this Mac, and that's settled rather than a fault.
    case tooLarge
    case issue(SoundSyncItemFailure)

    /// A file in iCloud and not here, or one whose download failed, can be asked for again. A file waiting to go up
    /// is already here and carries on by itself.
    var canDownload: Bool {
        switch self {
        case .notHere: true
        case .issue(let failure): failure.canRetryDownload
        default: false
        }
    }

    var title: String {
        switch self {
        case .inCloud: "In iCloud"
        case .sending(let bytes): bytes > 0 ? "Sending · \(StorageMeter.format(bytes))" : "Sending"
        case .receiving(let fraction?): "Receiving · \(fraction.formatted(.percent.precision(.fractionLength(0))))"
        case .receiving: "Receiving"
        case .onlyHere: "Only on this Mac"
        case .notHere(let bytes?): "In iCloud · \(StorageMeter.format(bytes))"
        case .notHere: "In iCloud, not on this Mac"
        case .tooLarge: "Too large for iCloud, so it stays on this Mac"
        case .issue(let failure): failure.macMessage
        }
    }
}

extension SoundSyncItemFailure {
    /// The failure in this Mac's words.
    var macMessage: String {
        switch self {
        case .tooLarge: "Too large for iCloud, so it stays on this Mac."
        case .missing: "Not on this Mac or in iCloud."
        default: message
        }
    }

    /// Whether asking for the file again can help: it failed on the way down, not on the way up.
    var canRetryDownload: Bool {
        switch self {
        case .damaged, .notUploadedYet: true
        default: false
        }
    }
}

/// Why a sound stays on this Mac without being asked to, for the sound's row and page.
enum SoundHeldReason: Equatable {
    /// It came with the iCloud account signed in before this one.
    case fromAnotherAccount
    /// Another device deleted it; this Mac kept the work iCloud never had.
    case keptAfterDeleteElsewhere

    /// Why sync keeps the sound here, while sync is on; nil when it's where the musician put it.
    init?(_ state: SoundSyncSoundState, syncing: Bool) {
        guard syncing else { return nil }
        if state.fromAnotherAccount { self = .fromAnotherAccount }
        else if state.keptAfterDeleteElsewhere { self = .keptAfterDeleteElsewhere }
        else { return nil }
    }

    /// The words beside the sound's counts.
    var note: String {
        switch self {
        case .fromAnotherAccount: "from your previous iCloud account"
        case .keptAfterDeleteElsewhere: "deleted elsewhere, kept on this Mac"
        }
    }

    /// The sentence on the sound's page.
    var explanation: String {
        switch self {
        case .fromAnotherAccount:
            "This sound belongs to the iCloud account that was signed in before. It stays on this Mac and isn’t sent to this account, and it syncs with its own account again when that account is back."
        case .keptAfterDeleteElsewhere:
            "This sound was deleted on another device. This Mac kept it because some of its recordings or versions never reached iCloud, so it’s now only on this Mac."
        }
    }

    /// The action that lets it sync with the account signed in now.
    var action: String {
        switch self {
        case .fromAnotherAccount: "Add to this iCloud account"
        case .keptAfterDeleteElsewhere: "Send to iCloud again"
        }
    }
}

/// What a whole sound is doing in iCloud, for its row on the shelf.
struct SoundCloudSummary: Equatable {
    var sending = 0
    var receiving = 0
    var notHere = 0
    /// Files over iCloud's size limit, which stay on this Mac.
    var tooLarge = 0
    var failure: SoundSyncItemFailure?
    var keepOnThisMac = false
    var inCloud = false
    var held: SoundHeldReason?

    var badge: SoundCloudBadge? {
        if held != nil { return .onlyHere }
        if let failure { return .issue(failure) }
        if receiving > 0 { return .receiving(fraction: nil) }
        if sending > 0 { return .sending(bytes: 0) }
        if keepOnThisMac { return .onlyHere }
        if inCloud { return .inCloud }
        return nil
    }

    /// The words beside the sound's counts: "sending 1", "only on this Mac".
    var note: String? {
        if let held { return held.note }
        switch failure {
        case .storageFull?: return "waiting for room in iCloud"
        case .network?: return "waiting for a connection"
        case .notUploadedYet?: return "still uploading from another device"
        case .some: return "needs attention"
        case nil: break
        }
        if receiving > 0 { return "receiving \(receiving)" }
        if sending > 0 { return "sending \(sending)" }
        if keepOnThisMac { return "only on this Mac" }
        if notHere > 0 { return "\(notHere) in iCloud only" }
        if tooLarge > 0 { return tooLarge == 1 ? "1 too large for iCloud" : "\(tooLarge) too large for iCloud" }
        return nil
    }
}

extension SoundSync {
    /// Whether the page marks sounds and files with where they stand. Not while sync is off, and not while it waits
    /// for the musician to choose an account, when "in iCloud" would mean another account's iCloud.
    var showsItemStates: Bool {
        guard isEnabled else { return false }
        if case .unavailable(let reason) = status, reason == .accountChanged || reason == .iCloudDataRemoved { return false }
        return true
    }

    /// Recordings and versions waiting for room in iCloud.
    var waitingForRoom: Int { items.values.filter { $0 == .failed(.storageFull) }.count }

    func badge(for item: UUID) -> SoundCloudBadge? {
        guard showsItemStates, let state = items[item] else { return nil }
        switch state {
        case .onThisDeviceOnly: return .onlyHere
        case .sending(_, let total): return .sending(bytes: total)
        case .inCloudAndHere: return .inCloud
        case .inCloudOnly(let size): return .notHere(bytes: size)
        case .downloading(let received, let total): return .receiving(fraction: total > 0 ? Double(received) / Double(total) : nil)
        case .failed(.tooLarge): return .tooLarge
        case .failed(let failure): return .issue(failure)
        }
    }

    func summary(of project: SoundProject) -> SoundCloudSummary? {
        guard showsItemStates else { return nil }
        let state = soundState(project.id)
        var summary = SoundCloudSummary(keepOnThisMac: state.keepOnThisDevice, inCloud: state.inCloud, held: held(project.id))
        for id in project.clips.map(\.id) + project.versions.map(\.id) {
            switch items[id] {
            case .sending: summary.sending += 1
            case .downloading: summary.receiving += 1
            case .inCloudOnly: summary.notHere += 1
            case .failed(.tooLarge): summary.tooLarge += 1
            case .failed(let failure):
                summary.failure = summary.failure ?? failure
            default: break
            }
        }
        return summary
    }

    /// The sentence a delete adds when the sound, or one of its files, is also in iCloud: it leaves iCloud and the
    /// other devices now, or when sync is next on, since iCloud keeps what it has while sync is off here. Nil for
    /// something only on this Mac.
    func deletionNote(sound: UUID, item: UUID? = nil) -> String? {
        let state = soundState(sound)
        guard !state.keepOnThisDevice else { return nil }
        let reaches: Bool
        if let item {
            switch items[item] {
            case .inCloudAndHere, .inCloudOnly, .downloading: reaches = true
            default: reaches = isEnabled && state.inCloud
            }
        } else {
            reaches = isEnabled || state.inCloud
        }
        guard reaches else { return nil }
        return isEnabled ? SoundCloudWording.removedEverywhere : SoundCloudWording.removedWhenSyncIsNextOn
    }

    /// Why a sound stays on this Mac without the musician asking, while sync is on.
    func held(_ sound: UUID) -> SoundHeldReason? { SoundHeldReason(soundState(sound), syncing: isEnabled) }

    /// The arrival waiting for a version, if it came from another device and hasn't been greeted yet.
    func arrival(of version: UUID) -> SoundSyncArrival? { arrivals.first { $0.id == version } }
}

/// The line under a page that deletes something synced.
enum SoundCloudWording {
    static let removedEverywhere = "It’s also removed from iCloud and from your other devices."
    /// Sync is off here, and iCloud has it: the deletion goes up when sync is turned on again.
    static let removedWhenSyncIsNextOn = "It’s also removed from iCloud and from your other devices when sync is next on."
}

/// A small mark for a badge: a cloud, a filling ring while a file travels, or a warning.
struct SoundCloudGlyph: View {
    let badge: SoundCloudBadge
    var size: CGFloat = 15

    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        Group {
            switch badge {
            case .inCloud: Image(systemName: "icloud").foregroundStyle(.secondary)
            case .notHere: Image(systemName: "icloud.and.arrow.down").foregroundStyle(.secondary)
            case .onlyHere: Image(systemName: "laptopcomputer").foregroundStyle(.tertiary)
            case .tooLarge: Image(systemName: "icloud.slash").foregroundStyle(.tertiary)
            case .issue: Image(systemName: "exclamationmark.icloud").foregroundStyle(StudioPalette.pink)
            case .sending: TravelRing(fraction: nil, size: size)
            case .receiving(let fraction): TravelRing(fraction: fraction, size: size)
            }
        }
        .font(.system(size: size * 0.86, weight: .medium))
        .frame(width: size + 2, height: size + 2)
        .accessibilityLabel(badge.title)
    }
}

/// A ring that fills as a file travels. Without a known fraction it turns slowly, as the design's sending ring does.
private struct TravelRing: View {
    let fraction: Double?
    let size: CGFloat
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var turning = false

    var body: some View {
        ZStack {
            Circle().stroke(Color.white.opacity(0.18), lineWidth: 1.6)
            Circle()
                .trim(from: 0, to: fraction.map { max(0.06, min($0, 1)) } ?? 0.62)
                .stroke(StudioPalette.ink, style: StrokeStyle(lineWidth: 1.6, lineCap: .round))
                .rotationEffect(.degrees(-90 + (fraction == nil && turning ? 360 : 0)))
                .animation(fraction == nil && !reduceMotion ? .linear(duration: 2.4).repeatForever(autoreverses: false) : StudioMotion.progress,
                           value: turning)
                .animation(reduceMotion ? nil : StudioMotion.progress, value: fraction)
        }
        .frame(width: size - 2, height: size - 2)
        .onAppear { if !reduceMotion { turning = true } }
    }
}

/// A badge with its words, for a version or recording row.
struct SoundCloudLabel: View {
    let badge: SoundCloudBadge
    /// Asks for a file that's in iCloud and not on this Mac.
    var download: (() -> Void)?

    var body: some View {
        HStack(spacing: 5) {
            SoundCloudGlyph(badge: badge, size: 13)
            Text(badge.title).lineLimit(1).truncationMode(.tail)
            if case .notHere = badge, let download {
                Button("Download", action: download).buttonStyle(.link).font(.caption.weight(.semibold))
            }
            if case .issue = badge, let download {
                Button("Try again", action: download).buttonStyle(.link).font(.caption.weight(.semibold))
            }
        }
        .font(.caption)
        .foregroundStyle(badgeIsIssue ? AnyShapeStyle(StudioPalette.pink) : AnyShapeStyle(.secondary))
        .accessibilityElement(children: .combine)
        .transition(.opacity)
    }

    private var badgeIsIssue: Bool { if case .issue = badge { true } else { false } }
}

/// Opens the system's Apple Account settings, or Storage within them.
enum SystemSettingsLink {
    static func openAccount() { open("x-apple.systempreferences:com.apple.systempreferences.AppleIDSettings") }
    static func openCloudStorage() { open("x-apple.systempreferences:com.apple.systempreferences.AppleIDSettings:icloud") }

    private static func open(_ address: String) {
        if let url = URL(string: address), NSWorkspace.shared.open(url) { return }
        if let url = URL(string: "x-apple.systempreferences:") { NSWorkspace.shared.open(url) }
    }
}

extension SoundProject {
    /// The models this sound has versions for, in the order the model picker lists them.
    var tunedModelsInOrder: [DiTVariant] { DiTVariant.studioChoices.filter(tunedModels.contains) }

    /// "Detailed and Fast", or nil before the first version.
    var tunedModelNames: String? {
        let names = tunedModelsInOrder.map(\.plainName)
        return names.isEmpty ? nil : names.formatted(.list(type: .and))
    }
}
