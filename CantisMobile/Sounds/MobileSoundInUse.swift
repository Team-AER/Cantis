import SwiftUI

/// What a sound in use can't do right now, and the one thing that helps.
enum MobileSoundRemedy: Equatable {
    /// Render with another model the sound is tuned for, which is installed.
    case switchModel(MobileRenderProfile)
    /// The model it is tuned for runs here once its pack is installed.
    case installModel(MobileRenderProfile)
    /// It needs a version for a model this device runs, made on the Mac.
    case tuneOnMac
    /// Its version isn't on this device: download it.
    case download(version: UUID)
    /// Its version is in iCloud and iCloud is off here: turn it on and download the version.
    case turnOnICloud(version: UUID)
    /// Its version is neither here nor in iCloud.
    case unreachable

    /// What to offer for `issue`, given which models this device has installed and where the version is.
    static func remedy(for issue: SoundAdapterError, sound: SoundSelection, profile: MobileRenderProfile,
                       installed: (MobileRenderProfile) -> Bool, place: (UUID) -> MobileSoundItemPlace) -> Self? {
        switch issue {
        case .notTuned:
            let others = MobileRenderProfile.clipModels.filter { $0 != profile && sound.version(for: $0.variant) != nil }
            if let ready = others.first(where: installed) { return .switchModel(ready) }
            if let other = others.first { return .installModel(other) }
            return .tuneOnMac
        case .unavailable:
            guard let version = sound.version(for: profile.variant) else { return nil }
            switch place(version.id) {
            case .missing: return .unreachable
            case .away: return .turnOnICloud(version: version.id)
            default: return .download(version: version.id)
            }
        default:
            return nil
        }
    }
}

/// "In your sound" in Compose and in Record's brief: the sound a take renders in, the version it will use for the
/// selected model, and a way to choose another or render without one. When the sound can't render on the selected
/// model, it says why in place and offers the way through.
struct MobileSoundInUse: View {
    let shelf: MobileSoundShelf
    let sound: SoundSelection
    let issue: SoundAdapterError?
    let profile: MobileRenderProfile
    /// The Fast pack is installed, so the musician can choose between Fast and Detailed here.
    let turboInstalled: Bool
    let installed: (MobileRenderProfile) -> Bool
    let choose: () -> Void
    let remove: () -> Void
    let setProfile: (MobileRenderProfile) -> Void
    let openModels: () -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .title3) private var sleeveHeight: CGFloat = 40
    /// Why the last download asked for here didn't start, said under its button.
    @State private var failure: String?

    private var device: String { MobileSoundShelf.deviceName }
    private var version: SoundSelection.Version? { sound.version(for: profile.variant) }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("In your sound")
                .font(.system(.title3, design: .serif).italic())
                .accessibilityAddTraits(.isHeader)
            row
            Button("Choose another sound", action: choose)
                .font(.subheadline)
                .foregroundStyle(StudioPalette.ink)
                .buttonStyle(.plain)
                .frame(minHeight: 44, alignment: .leading)
                .contentShape(Rectangle())
                .hoverEffect(.highlight)
                .accessibilityIdentifier("sound-in-use-choose")
            if turboInstalled { modelChoice }
            note
        }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: issue)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("sound-in-use")
    }

    private var row: some View {
        HStack(alignment: typeSize.isAccessibilitySize ? .top : .center, spacing: 12) {
            if !typeSize.isAccessibilitySize {
                MobileSoundSleeve(name: sound.name, out: 0.5)
                    .frame(height: sleeveHeight)
            }
            VStack(alignment: .leading, spacing: 2) {
                Text(sound.name)
                    .font(.system(.title3, design: .serif).italic())
                    .lineLimit(2)
                    .fixedSize(horizontal: false, vertical: true)
                Text(versionLine)
                    .font(.footnote)
                    .foregroundStyle(issue == nil ? .secondary : Color(MobileSoundInk.amber))
                    .fixedSize(horizontal: false, vertical: true)
                    .contentTransition(.opacity)
            }
            Spacer(minLength: 0)
            Button(action: remove) {
                Image(systemName: "xmark")
                    .font(.body.weight(.medium))
                    .foregroundStyle(.secondary)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .hoverEffect(.highlight)
            .accessibilityLabel("Render without \(sound.name)")
            .accessibilityIdentifier("sound-in-use-remove")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
        .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
    }

    /// "Version 4 · tuned for Detailed", or why there's no version to use.
    private var versionLine: String {
        switch issue {
        case .notTuned?: return "Not tuned for \(profile.label) yet"
        case .unavailable?: return version.map { "\($0.name) · not on this \(device) yet" } ?? "Not on this \(device) yet"
        default: return version.map { "\($0.name) · tuned for \(profile.label)" } ?? ""
        }
    }

    private var modelChoice: some View {
        HStack(spacing: 12) {
            Text("Model").font(.subheadline)
            Spacer(minLength: 8)
            MobileStudioSegments(.value, width: .fit) {
                ForEach(MobileRenderProfile.clipModels.reversed()) { choice in
                    let selected = choice == profile
                    Button { setProfile(choice) } label: { Text(choice.label).padding(.horizontal, 12) }
                        .buttonStyle(MobileStudioSegmentStyle(selected: selected))
                        .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
            .accessibilityLabel("Model")
        }
    }

    @ViewBuilder private var note: some View {
        if let issue {
            issueNote(issue)
        } else if let line = otherModelLine {
            Text(line)
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    /// "Midnight tape is tuned for both. Pick Fast and Cantis uses Version 3 instead."
    private var otherModelLine: String? {
        guard turboInstalled else { return nil }
        let other = MobileRenderProfile.clipModels.first { $0 != profile } ?? .sft
        guard let otherVersion = sound.version(for: other.variant) else { return nil }
        return "\(sound.name) is tuned for both. Pick \(other.label) and Cantis uses \(otherVersion.name) instead."
    }

    @ViewBuilder private func issueNote(_ issue: SoundAdapterError) -> some View {
        let remedy = MobileSoundRemedy.remedy(for: issue, sound: sound, profile: profile, installed: installed) {
            shelf.itemPlace($0, in: sound.id)
        }
        VStack(alignment: .leading, spacing: 6) {
            Text(explanation(issue, remedy: remedy))
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            remedyControl(remedy)
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("sound-in-use-issue")
    }

    private func explanation(_ issue: SoundAdapterError, remedy: MobileSoundRemedy?) -> String {
        if profile == .flash {
            return "Personal sounds work with Detailed or Fast. Choose a tuned model or remove the sound to use Flash."
        }
        let said = issue.localizedDescription
        switch remedy {
        case .switchModel(let other)?:
            return "\(said) It has a version for \(other.label). Render with \(other.label), or tune it for \(profile.label) in Cantis on your Mac and it will arrive here."
        case .installModel(let other)?:
            return "\(said) It has a version for \(other.label), which needs the \(other.label) pack in Models. Or tune it for \(profile.label) in Cantis on your Mac."
        case .tuneOnMac?:
            return "\(said) Tune it for \(profile.label) in Cantis on your Mac, and the version arrives here."
        case .download?:
            return said
        case .turnOnICloud?:
            return "\(said) It’s in iCloud, which is off on this \(device)."
        case .unreachable?:
            return "\(said) It isn’t in iCloud either. Turn on iCloud in Sounds on the Mac that has it, or import the version file here."
        case nil:
            return said
        }
    }

    @ViewBuilder private func remedyControl(_ remedy: MobileSoundRemedy?) -> some View {
        switch remedy {
        case .switchModel(let other)?:
            Button("Render with \(other.label)") { setProfile(other) }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .accessibilityIdentifier("sound-in-use-switch")
        case .installModel?:
            Button("Open Models", action: openModels)
                .buttonStyle(MobileStudioButtonStyle(.secondary))
        case .download(let id)?, .turnOnICloud(let id)?:
            downloadControl(id)
        default:
            EmptyView()
        }
    }

    @ViewBuilder private func downloadControl(_ id: UUID) -> some View {
        let place = shelf.itemPlace(id, in: sound.id)
        switch place {
        case let .downloading(received, total):
            VStack(alignment: .leading, spacing: 4) {
                ProgressView(value: place.fraction)
                    .tint(StudioPalette.ink)
                    .animation(MobileStudioMotion.progress, value: place.fraction)
                Text(total > 0 ? "Downloading \(StorageMeter.format(received)) of \(StorageMeter.format(total))" : "Downloading…")
                    .font(.footnote.monospacedDigit())
                    .foregroundStyle(.secondary)
                    .contentTransition(.numericText())
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("sound-in-use-progress")
        default:
            VStack(alignment: .leading, spacing: 6) {
                if let reason = Self.failureLine(place: place, thrown: failure) {
                    Label(reason, systemImage: "exclamationmark.circle")
                        .font(.footnote)
                        .foregroundStyle(MobileSoundInk.amber)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("sound-in-use-failure")
                }
                Button(Self.downloadTitle(place)) {
                    let sync = shelf.sync
                    Task {
                        if case .away = place { sync.setEnabled(true) }
                        failure = await shelf.download(id, in: sound.id)
                    }
                }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .accessibilityIdentifier("sound-in-use-download")
            }
            .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.quick, value: failure)
        }
    }
}

extension MobileSoundInUse {
    /// "Download · 24 MB", "Try again", or "Turn on iCloud and download".
    static func downloadTitle(_ place: MobileSoundItemPlace) -> String {
        switch place {
        case .inCloud(let bytes?): "Download · \(StorageMeter.format(bytes))"
        case .away: "Turn on iCloud and download"
        case .failed: "Try again"
        default: "Download"
        }
    }

    /// What went wrong with the version's download, from the request itself or from the download afterwards.
    static func failureLine(place: MobileSoundItemPlace, thrown: String?) -> String? {
        if let thrown { return thrown }
        if case .failed(let reason) = place { return "Couldn’t download it. \(reason)" }
        return nil
    }
}

/// The way into a sound when none is chosen: a quiet link under the brief, offered once the library has a sound.
struct MobileSoundOffer: View {
    let choose: () -> Void

    var body: some View {
        Button(action: choose) {
            HStack(spacing: 6) {
                Image(systemName: "waveform")
                Text("Render in one of your sounds")
                Image(systemName: "chevron.right").font(.caption2.weight(.semibold))
            }
            .font(.subheadline.weight(.medium))
            .frame(minHeight: 44)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .foregroundStyle(StudioPalette.ink)
        .hoverEffect(.highlight)
        .accessibilityIdentifier("sound-offer")
    }
}

/// Choosing a sound to render in, from Compose or Record.
struct MobileSoundPicker: View {
    let shelf: MobileSoundShelf
    let current: UUID?
    let choose: (SoundProject) -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            List {
                Section {
                    ForEach(shelf.usable) { sound in
                        Button {
                            choose(sound)
                            dismiss()
                        } label: {
                            HStack(spacing: 12) {
                                MobileSoundSleeve(name: sound.name, out: 0.5).frame(height: 44)
                                VStack(alignment: .leading, spacing: 2) {
                                    Text(sound.name).font(.system(.body, design: .serif).italic())
                                    Text(MobileSoundShelf.tunedLine(sound).map { $0.prefix(1).uppercased() + $0.dropFirst() } ?? "Not tuned yet")
                                        .font(.footnote)
                                        .foregroundStyle(.secondary)
                                }
                                Spacer(minLength: 0)
                                if sound.id == current {
                                    Image(systemName: "checkmark").foregroundStyle(StudioPalette.ink)
                                }
                            }
                            .frame(minHeight: 52)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .listRowBackground(StudioPalette.panel)
                        .accessibilityAddTraits(sound.id == current ? .isSelected : [])
                    }
                } footer: {
                    Text("Each take uses the sound’s version for the model you pick. Tuning happens in Cantis on a Mac.")
                }
            }
            .scrollContentBackground(.hidden)
            .background(StudioPalette.backdrop)
            .overlay {
                if shelf.sounds.isEmpty {
                    ContentUnavailableView("No sounds yet", systemImage: "waveform",
                                           description: Text("Sounds tuned in Cantis on your Mac arrive in Sounds when iCloud is on."))
                }
            }
            .navigationTitle("Your sounds")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
            }
        }
        .presentationDetents([.medium, .large])
        .presentationBackground(StudioPalette.backdrop)
        .preferredColorScheme(.dark)
        .tint(StudioPalette.ink)
    }
}

/// Record's capture stage on a phone, before there is a brief: the sound the next take renders in, in one line.
struct MobileSoundTakeLine: View {
    let sound: SoundSelection
    let issue: SoundAdapterError?
    let profile: MobileRenderProfile
    let remove: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            MobileSoundSleeve(name: sound.name, out: 0.5).frame(height: 32)
            VStack(alignment: .leading, spacing: 1) {
                Text("Takes render in \(Text(sound.name).font(.system(.subheadline, design: .serif).italic()))")
                    .font(.subheadline)
                    .lineLimit(2)
                Text(issue?.localizedDescription ?? sound.version(for: profile.variant).map { "\($0.name) · \(profile.label)" } ?? "")
                    .font(.footnote)
                    .foregroundStyle(issue == nil ? .secondary : Color(MobileSoundInk.amber))
                    .lineLimit(2)
            }
            Spacer(minLength: 0)
            Button(action: remove) {
                Image(systemName: "xmark")
                    .foregroundStyle(.secondary)
                    .frame(width: 44, height: 44)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Render without \(sound.name)")
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("sound-take-line")
    }
}
