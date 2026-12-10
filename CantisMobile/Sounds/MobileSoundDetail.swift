import SwiftUI

/// A sound's page: its sleeve and the ways to use it, its versions with the model each was tuned for, and the
/// recordings it was tuned from. A phone pushes it from the shelf; a wide iPad shows it beneath the shelf, the hero
/// beside the versions and recordings.
struct MobileSoundDetail: View {
    let shelf: MobileSoundShelf
    let soundID: UUID
    let player: MobilePlayer
    let actions: MobileSoundActions
    /// Laid out in two columns beneath the iPad shelf, rather than as a page of its own.
    let columns: Bool
    @Binding var presenting: Bool

    @Environment(\.dynamicTypeSize) private var typeSize
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.mobileFoldLine) private var foldLine
    @State private var renaming = false
    @State private var newName = ""
    @State private var confirmingDelete = false
    @State private var confirmingKeep = false
    @State private var importingVersion = false
    @State private var allRecordings = false
    /// A recording asked to play before it was on this device. It plays when it arrives.
    @State private var pendingPlay: UUID?
    /// What went wrong with the last thing asked of this page, shown here.
    @State private var failure: String?

    private var sync: SoundSync { shelf.sync }
    private var device: String { MobileSoundShelf.deviceName }
    private static let columnGap: CGFloat = 30

    var body: some View {
        Group {
            if let sound = shelf.sound(soundID) {
                if columns && !typeSize.isAccessibilitySize {
                    GeometryReader { geometry in
                        twoColumns(sound, in: geometry.frame(in: .global))
                    }
                    .frame(minHeight: 560)
                } else if columns {
                    stacked(sound)
                } else {
                    ScrollView {
                        stacked(sound)
                            .padding(.horizontal, sizeClass == .regular ? 28 : 20)
                            .padding(.top, 8)
                            .padding(.bottom, 32)
                            .frame(maxWidth: 720)
                            .frame(maxWidth: .infinity)
                    }
                    .background(StudioPalette.backdrop)
                    .toolbar {
                        ToolbarItem(placement: .topBarTrailing) { moreMenu(sound) }
                    }
                }
            }
        }
        .navigationTitle("")
        .navigationBarTitleDisplayMode(.inline)
        .toolbar(columns ? .hidden : .visible, for: .navigationBar)
        .alert("Rename sound", isPresented: $renaming) {
            TextField("Name", text: $newName)
            Button("Rename") {
                let name = newName
                run { await shelf.rename(soundID, to: name) }
            }
            .disabled(newName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            Button("Cancel", role: .cancel) {}
        } message: {
            Text(sync.isEnabled ? "The new name shows on all your devices." : "")
        }
        .confirmationDialog(deleteTitle, isPresented: $confirmingDelete, titleVisibility: .visible) {
            Button(deleteButton, role: .destructive) {
                run { await shelf.delete(soundID) }
            }
        } message: { Text(deleteMessage) }
        .confirmationDialog("Keep \(shelf.sound(soundID)?.name ?? "it") only on this \(device)?",
                            isPresented: $confirmingKeep, titleVisibility: .visible) {
            Button("Keep only on this \(device)", role: .destructive) {
                run { await shelf.setKeepOnThisDevice(true, sound: soundID) }
            }
        } message: {
            Text("It’s removed from iCloud and from your other devices. Anything of it still in iCloud is downloaded here first.")
        }
        .fileImporter(isPresented: $importingVersion, allowedContentTypes: [MobileSoundsView.versionType]) { result in
            guard case .success(let url) = result else { return }
            Task {
                if case .failure(let problem) = await shelf.importVersion(from: url, into: soundID) { failure = problem.message }
            }
        }
        .soundFailureAlert($failure)
        .onChange(of: renaming || confirmingDelete || confirmingKeep || importingVersion || failure != nil, initial: true) { _, value in
            presenting = value
        }
        .onChange(of: pendingPlace) { _, place in
            guard let id = pendingPlay, let place else { return }
            switch Self.pendingOutcome(place) {
            case .waiting:
                return
            case .play:
                pendingPlay = nil
                if let sound = shelf.sound(soundID), let clip = sound.clips.first(where: { $0.id == id }) { play(clip, in: sound) }
            case .stop(let reason):
                // The download failed or can't happen: the ring goes, and the page says why.
                pendingPlay = nil
                failure = reason
            }
        }
    }

    /// Where the recording waiting to play is now.
    private var pendingPlace: MobileSoundItemPlace? {
        pendingPlay.map { shelf.itemPlace($0, in: soundID) }
    }

    enum PendingOutcome: Equatable {
        case waiting, play
        case stop(String)
    }

    /// What a recording waiting to play should do once it is at `place`: keep waiting, play, or give up and say why.
    static func pendingOutcome(_ place: MobileSoundItemPlace) -> PendingOutcome {
        switch place {
        case .here, .sending, .onlyHere: .play
        case .downloading, .inCloud: .waiting
        case .failed(let reason): .stop("Couldn’t download the recording. \(reason)")
        case .missing: .stop("The recording isn’t on this device or in iCloud.")
        case .away: .stop("The recording is in iCloud. Turn on iCloud in Sounds to play it here.")
        case .otherAccount: .stop("The recording is in the iCloud account signed in before. It comes here when that account signs back in.")
        }
    }

    /// Runs a change and shows what went wrong with it here.
    private func run(_ change: @escaping @MainActor () async -> String?) {
        Task { @MainActor in
            if let problem = await change() { failure = problem }
        }
    }

    /// Downloads a file, turning iCloud on first when the musician asked for a file that is only there.
    private func fetch(_ item: UUID) {
        run {
            if !sync.isEnabled { sync.setEnabled(true) }
            return await shelf.download(item, in: soundID)
        }
    }

    // MARK: Layouts

    private func stacked(_ sound: SoundProject) -> some View {
        VStack(alignment: .leading, spacing: 26) {
            hero(sound)
            versions(sound)
            recordings(sound)
            footerActions(sound)
        }
    }

    private func twoColumns(_ sound: SoundProject, in frame: CGRect) -> some View {
        HStack(alignment: .top, spacing: Self.columnGap) {
            hero(sound)
                .frame(width: leadingWidth(in: frame))
            VStack(alignment: .leading, spacing: 26) {
                versions(sound)
                recordings(sound)
                footerActions(sound)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    /// The hero's column: about two fifths of the row, or the leading half of a half-open hinge.
    private func leadingWidth(in frame: CGRect) -> CGFloat {
        let standard = ((frame.width - Self.columnGap) * 0.45).rounded()
        guard let folded = MobileFold.leadingWidth(foldLine: foldLine, rowMinX: frame.minX, rowWidth: frame.width,
                                                   gutter: Self.columnGap, minimumLeading: 260,
                                                   minimumTrailing: 300) else { return standard }
        return folded
    }

    // MARK: Hero

    private func hero(_ sound: SoundProject) -> some View {
        let playing = player.isPlaying && sound.clips.contains { shelf.store.clipURL($0, in: sound.id) == player.url }
        let sleeve = MobileSoundSleeve(name: sound.name, out: playing ? 0.56 : 0.5, turning: playing)
            .animation(reduceMotion ? nil : StudioMotion.recordOut, value: playing)
        return VStack(alignment: .leading, spacing: 14) {
            if columns {
                HStack(alignment: .top) {
                    sleeve.frame(height: 132)
                    Spacer(minLength: 0)
                    moreMenu(sound)
                }
                heading(sound)
            } else if typeSize.isAccessibilitySize {
                sleeve.frame(height: 96)
                heading(sound)
            } else {
                // A phone keeps the sleeve beside the name, so the versions start higher up the page.
                HStack(alignment: .center, spacing: 14) {
                    sleeve.frame(height: 78)
                    heading(sound)
                }
            }
            Group {
                if typeSize.isAccessibilitySize {
                    VStack(alignment: .leading, spacing: 10) { useButtons(sound) }
                } else {
                    // Side by side where they fit whole; a narrow hero column stacks them rather than cut a word.
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 10) { useButtons(sound) }
                        VStack(alignment: .leading, spacing: 10) { useButtons(sound) }
                    }
                }
            }
            .padding(.top, 2)
            Text(MobileSoundShelf.tunedSentence(sound))
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let note = shelf.note(of: sound.id) { noteCard(note) }
        }
    }

    /// What sync decided about this sound, in a sentence, with the way through.
    private func noteCard(_ note: MobileSoundNote) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(note.sentence(device: device))
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Button(note.actionTitle) { run { await shelf.letSync(soundID) } }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .disabled(!sync.isAvailableInThisBuild)
                .accessibilityIdentifier("sound-note-action")
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(StudioPalette.panel, in: .rect(cornerRadius: 14))
        .overlay { RoundedRectangle(cornerRadius: 14).strokeBorder(StudioPalette.rule).allowsHitTesting(false) }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("sound-note")
    }

    private func heading(_ sound: SoundProject) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(sound.name)
                .font(.system(columns ? .largeTitle : .title, design: .serif).italic())
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
                .accessibilityIdentifier("sound-title")
            if let line = Self.description(sound) {
                Text(line)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    @ViewBuilder private func useButtons(_ sound: SoundProject) -> some View {
        Button { actions.useInCompose(sound) } label: {
            Text("Use in Compose").lineLimit(1)
        }
            .buttonStyle(MobileStudioButtonStyle(.primary))
            .accessibilityIdentifier("sound-use-compose")
            .disabled(sound.tunedModels.isEmpty)
        Button { actions.useInRecord(sound) } label: {
            Text("Use in Record").lineLimit(1)
        }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .accessibilityIdentifier("sound-use-record")
            // Versions only for models this build doesn't know can't render here.
            .disabled(sound.tunedModels.isEmpty)
    }

    /// What the sound is, in the musician's own words where there are some: its first recording's caption.
    static func description(_ sound: SoundProject) -> String? {
        let caption = (sound.trainingClips.first ?? sound.clips.first)?.caption.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return caption.isEmpty ? nil : caption
    }

    /// The page's More menu. It is built from plain values and compared by them, so a download reporting progress
    /// elsewhere on the page never rebuilds the menu while it is open.
    private func moreMenu(_ sound: SoundProject) -> some View {
        let state = sync.soundState(sound.id)
        // The menu is compared by its values, so its actions look the sound up by ID when chosen, never through a
        // sound captured when the menu was last built.
        return MobileSoundMoreMenu(name: sound.name, device: device, syncOn: sync.isEnabled,
                                   keepHere: state.keepOnThisDevice, canRemove: !shelf.removable(in: sound).isEmpty,
                                   deleteLabel: deleteButton) { [soundID] choice in
            switch choice {
            case .rename:
                newName = shelf.sound(soundID)?.name ?? ""
                renaming = true
            case .importVersion:
                importingVersion = true
            case .keepHere:
                confirmingKeep = true
            case .keepInCloud:
                run { await shelf.setKeepOnThisDevice(false, sound: soundID) }
            case .remove:
                run { await shelf.evictAll(in: soundID) }
            case .delete:
                confirmingDelete = true
            }
        }
        .equatable()
    }

    // MARK: Versions

    private func versions(_ sound: SoundProject) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Versions")
                .font(.system(.title2, design: .serif).italic())
                .accessibilityAddTraits(.isHeader)
                .padding(.bottom, 4)
            if sound.versions.isEmpty {
                Text("No versions yet. Tune this sound in Cantis on a Mac, and each version arrives here.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                ForEach(sound.versions) { version in
                    versionRow(version, in: sound)
                }
                Text(sync.isEnabled
                     ? "One version is active for each model. Making one active does so on all your devices."
                     : "One version is active for each model.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 6)
            }
        }
    }

    private func versionRow(_ version: SoundVersion, in sound: SoundProject) -> some View {
        let place = shelf.itemPlace(version.id, in: sound.id)
        let active = version.knownModel.map { sound.activeVersion(for: $0)?.id == version.id } ?? false
        return MobileSoundVersionRow(version: version, active: active,
                                     place: place, file: fileChoices(version.id, place: place),
                                     device: device) { choice in
            switch choice {
            case .makeActive: run { await shelf.setActive(version, in: sound.id) }
            case .download: fetch(version.id)
            case .remove: run { await shelf.evict(version.id, in: sound.id) }
            }
        }
        .equatable()
    }

    /// What can be done with one file's copy on this device.
    private func fileChoices(_ item: UUID, place: MobileSoundItemPlace) -> MobileSoundFileChoice {
        switch place {
        case .inCloud(let bytes): .download(bytes: bytes, again: false)
        case .away: .turnOnICloud
        case .failed: .download(bytes: nil, again: true)
        case .here where sync.items[item] == .inCloudAndHere: .remove
        default: .none
        }
    }

    /// "Today · 80 updates · 6 recordings".
    static func facts(_ version: SoundVersion, now: Date = .now, calendar: Calendar = .current) -> String {
        var parts: [String] = []
        if calendar.isDate(version.createdAt, inSameDayAs: now) {
            parts.append("Today")
        } else if let yesterday = calendar.date(byAdding: .day, value: -1, to: now), calendar.isDate(version.createdAt, inSameDayAs: yesterday) {
            parts.append("Yesterday")
        } else if calendar.isDate(version.createdAt, equalTo: now, toGranularity: .year) {
            parts.append(version.createdAt.formatted(.dateTime.month(.abbreviated).day()))
        } else {
            parts.append(version.createdAt.formatted(.dateTime.month(.abbreviated).day().year()))
        }
        if version.origin == .imported && version.steps == 0 {
            parts.append("imported")
        } else if version.steps > 0 {
            parts.append(version.steps == 1 ? "1 update" : "\(version.steps) updates")
        }
        if !version.clips.isEmpty {
            parts.append(version.clips.count == 1 ? "1 recording" : "\(version.clips.count) recordings")
        }
        return parts.joined(separator: " · ")
    }

    // MARK: Recordings

    private func recordings(_ sound: SoundProject) -> some View {
        let shown = allRecordings ? sound.clips : Array(sound.clips.prefix(4))
        return VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) {
                Text("Recordings")
                    .font(.system(.title2, design: .serif).italic())
                    .accessibilityAddTraits(.isHeader)
                Spacer(minLength: 8)
                if sound.clips.count > 4 {
                    Button(allRecordings ? "Fewer" : "All \(sound.clips.count)") {
                        withAnimation(reduceMotion ? MobileStudioMotion.fade : StudioMotion.layout) { allRecordings.toggle() }
                    }
                    .font(.subheadline)
                    .foregroundStyle(StudioPalette.ink)
                    .buttonStyle(.plain)
                    .frame(minHeight: 44)
                    .contentShape(Rectangle())
                    .hoverEffect(.highlight)
                }
            }
            if sound.clips.isEmpty {
                Text("The recordings it was tuned from arrive with the sound.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            ForEach(shown) { clip in
                recordingRow(clip, in: sound)
            }
            if !sound.clips.isEmpty {
                Text("Recordings travel with the sound, so any Mac can tune it further.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.top, 6)
            }
        }
    }

    private func recordingRow(_ clip: SoundSourceClip, in sound: SoundProject) -> some View {
        let url = shelf.store.clipURL(clip, in: sound.id)
        let place = shelf.itemPlace(clip.id, in: sound.id)
        let playing = player.url == url && player.isPlaying
        let title = Self.title(of: clip)
        return HStack(spacing: 12) {
            Button {
                if playing { player.pause() } else { play(clip, in: sound) }
            } label: {
                ZStack {
                    Circle().fill(.white.opacity(0.08))
                    Circle().strokeBorder(StudioPalette.rule)
                    if case .downloading = place {
                        MobileSoundProgressRing(fraction: place.fraction).padding(9)
                    } else if pendingPlay == clip.id {
                        MobileSoundProgressRing(fraction: 0).padding(9)
                    } else {
                        Image(systemName: playing ? "pause.fill" : "play.fill")
                            .font(.subheadline)
                            .contentTransition(.symbolEffect(.replace))
                    }
                }
                .frame(width: 44, height: 44)
                .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .hoverEffect(.highlight)
            .accessibilityLabel(playing ? "Pause \(title)" : "Play \(title)")
            .accessibilityHint(place.isHere ? "" : "Downloads it from iCloud first.")
            .accessibilityIdentifier("sound-recording-play")
            VStack(alignment: .leading, spacing: 1) {
                Text(title).font(.subheadline).lineLimit(2)
                Text(MobileRecordRoom.clock(clip.duration))
                    .font(.footnote.monospacedDigit())
                    .foregroundStyle(.secondary)
            }
            Spacer(minLength: 4)
            MobileSoundRecordingMenu(title: title, place: place, file: fileChoices(clip.id, place: place),
                                     device: device) { choice in
                switch choice {
                case .reference: actions.useAsReference(url)
                case .mix: actions.addToMix(url)
                case .download: fetch(clip.id)
                case .remove: run { await shelf.evict(clip.id, in: sound.id) }
                }
            }
            .equatable()
        }
        .frame(minHeight: 56)
        .overlay(alignment: .top) { Rectangle().fill(StudioPalette.rule).frame(height: 0.5) }
    }

    static func title(of clip: SoundSourceClip) -> String {
        let name = (clip.originalName as NSString).deletingPathExtension
        return name.isEmpty ? "Recording" : name
    }

    private func play(_ clip: SoundSourceClip, in sound: SoundProject) {
        let place = shelf.itemPlace(clip.id, in: sound.id)
        guard place.isHere else {
            if case .stop(let reason) = Self.pendingOutcome(place) {
                failure = reason
                return
            }
            pendingPlay = clip.id
            if case .downloading = place { return }
            Task {
                if let problem = await shelf.download(clip.id, in: sound.id) {
                    pendingPlay = nil
                    failure = problem
                }
            }
            return
        }
        do { try player.toggle(shelf.store.clipURL(clip, in: sound.id)) }
        catch { failure = "Playback unavailable. \(error.localizedDescription)" }
    }

    // MARK: Removing

    @ViewBuilder private func footerActions(_ sound: SoundProject) -> some View {
        let removable = !shelf.removable(in: sound).isEmpty
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) { removeButtons(sound, removable: removable) }
            VStack(alignment: .leading, spacing: 10) { removeButtons(sound, removable: removable) }
        }
        .padding(.top, 4)
    }

    @ViewBuilder private func removeButtons(_ sound: SoundProject, removable: Bool) -> some View {
        if removable {
            Button("Remove from this \(device)") { run { await shelf.evictAll(in: soundID) } }
                .buttonStyle(MobileStudioButtonStyle(.secondary))
                .accessibilityHint("Its files stay in iCloud and download again when you need them.")
        }
        Button(deleteButton + "…", role: .destructive) { confirmingDelete = true }
            .buttonStyle(MobileStudioButtonStyle(.secondary))
            .accessibilityIdentifier("sound-delete")
    }

    private var reachesOtherDevices: Bool {
        sync.isEnabled || sync.soundState(soundID).inCloud
    }

    private var deleteButton: String { reachesOtherDevices ? "Delete everywhere" : "Delete" }

    private var deleteTitle: String {
        let name = shelf.sound(soundID)?.name ?? "this sound"
        return reachesOtherDevices ? "Delete \(name) everywhere?" : "Delete \(name)?"
    }

    private var deleteMessage: String {
        if sync.isEnabled {
            return "Its recordings and versions are removed from this \(device), from iCloud and from your other devices. This can’t be undone."
        }
        if sync.soundState(soundID).inCloud {
            return "Its recordings and versions are removed from this \(device) now, and from iCloud and your other devices when sync is next on. This can’t be undone."
        }
        return "Its recordings and versions are removed from this \(device). This can’t be undone."
    }
}

/// A sound's More menu: rename, import a version, where it is kept, and removing or deleting it.
struct MobileSoundMoreMenu: View, Equatable {
    enum Choice { case rename, importVersion, keepHere, keepInCloud, remove, delete }

    let name: String
    let device: String
    let syncOn: Bool
    let keepHere: Bool
    let canRemove: Bool
    let deleteLabel: String
    let choose: (Choice) -> Void

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.name == rhs.name && lhs.device == rhs.device && lhs.syncOn == rhs.syncOn && lhs.keepHere == rhs.keepHere
            && lhs.canRemove == rhs.canRemove && lhs.deleteLabel == rhs.deleteLabel
    }

    var body: some View {
        Menu {
            Button("Rename…", systemImage: "pencil") { choose(.rename) }
            Button("Import a version…", systemImage: "square.and.arrow.down") { choose(.importVersion) }
            if syncOn {
                if keepHere {
                    Button("Keep in iCloud", systemImage: "icloud") { choose(.keepInCloud) }
                } else {
                    Button("Keep only on this \(device)…", systemImage: "iphone") { choose(.keepHere) }
                }
            }
            if canRemove {
                Button("Remove from this \(device)", systemImage: "icloud.and.arrow.down") { choose(.remove) }
            }
            Divider()
            Button(deleteLabel + "…", systemImage: "trash", role: .destructive) { choose(.delete) }
        } label: {
            Image(systemName: "ellipsis")
                .font(.body.weight(.semibold))
                .frame(width: 44, height: 44)
                .contentShape(Rectangle())
        }
        .accessibilityLabel("More for \(name)")
        .accessibilityIdentifier("sound-more")
    }
}

/// What a file's menu offers for its copy on this device.
enum MobileSoundFileChoice: Equatable {
    case none, remove
    /// The file is in iCloud and iCloud is off here: offered as turning iCloud on and downloading it.
    case turnOnICloud
    case download(bytes: Int64?, again: Bool)
}

/// Download, or remove from this device, for one file, as menu items.
private struct MobileSoundFileItems: View {
    let file: MobileSoundFileChoice
    let device: String
    let download: () -> Void
    let remove: () -> Void

    var body: some View {
        switch file {
        case .download(let bytes, let again):
            if again {
                Button("Try downloading again", systemImage: "arrow.clockwise", action: download)
            } else {
                Button(bytes.map { "Download · \(StorageMeter.format($0))" } ?? "Download", systemImage: "icloud.and.arrow.down",
                       action: download)
            }
        case .turnOnICloud:
            Button("Turn on iCloud and download", systemImage: "icloud.and.arrow.down", action: download)
        case .remove:
            Button("Remove from this \(device)", systemImage: "minus.circle", action: remove)
        case .none:
            EmptyView()
        }
    }
}

/// One version: its number, name, model, note and facts, and where it is. Tapping it offers making it active for
/// its model and its copy on this device. Compared by its values, so another file's progress never rebuilds it.
struct MobileSoundVersionRow: View, Equatable {
    enum Choice { case makeActive, download, remove }

    let version: SoundVersion
    let active: Bool
    let place: MobileSoundItemPlace
    let file: MobileSoundFileChoice
    let device: String
    let choose: (Choice) -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.version == rhs.version && lhs.active == rhs.active && lhs.place == rhs.place && lhs.file == rhs.file
            && lhs.device == rhs.device
    }

    /// What VoiceOver says for a version: its name, model and whether it's active, its note and facts.
    static func spoken(_ version: SoundVersion, active: Bool, facts: String) -> String {
        let model = version.knownModel.map { ", \($0.plainName)" } ?? ""
        let unknown = version.isForUnknownModel ? " \(MobileSoundShelf.unknownModelSentence)" : ""
        return "\(version.name)\(model)\(active ? ", active" : ""). \(version.note) \(facts)\(unknown)"
    }

    @ViewBuilder private var title: some View {
        Text(version.name).font(.body.weight(.semibold)).fixedSize()
        if let model = version.knownModel {
            Text(model.plainName).font(.subheadline).foregroundStyle(.secondary).fixedSize()
        }
        if active {
            Text("Active")
                .font(.caption.weight(.semibold))
                .foregroundStyle(StudioPalette.ink)
                .fixedSize()
                .transition(.opacity.combined(with: .scale(scale: 0.8)))
        }
    }

    var body: some View {
        let facts = MobileSoundDetail.facts(version)
        Menu {
            if let model = version.knownModel {
                if active {
                    Text("Active for \(model.plainName)")
                } else {
                    Button("Make active for \(model.plainName)", systemImage: "checkmark.circle") { choose(.makeActive) }
                }
            } else {
                Text(MobileSoundShelf.unknownModelSentence)
            }
            MobileSoundFileItems(file: file, device: device, download: { choose(.download) }, remove: { choose(.remove) })
        } label: {
            HStack(alignment: .top, spacing: 12) {
                MobileSoundVersionMark(number: version.number, active: active)
                VStack(alignment: .leading, spacing: 2) {
                    // The name, its model and Active share a line while they fit, and stack when they don't.
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .firstTextBaseline, spacing: 8) { title }
                        VStack(alignment: .leading, spacing: 1) { title }
                    }
                    if !version.note.isEmpty {
                        Text(version.note)
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                            .multilineTextAlignment(.leading)
                            .lineLimit(3)
                    }
                    Text(facts)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    if version.isForUnknownModel {
                        Text(MobileSoundShelf.unknownModelSentence)
                            .font(.footnote)
                            .foregroundStyle(MobileSoundInk.amber)
                            .multilineTextAlignment(.leading)
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityIdentifier("sound-version-unknown-model")
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                MobileSoundPlaceMark(place)
                    .frame(width: 32, height: 32)
            }
            .foregroundStyle(.primary)
            .padding(.vertical, 10)
            .frame(minHeight: 60)
            .contentShape(Rectangle())
        }
        .menuOrder(.fixed)
        // A menu tints its label; the row keeps the page's own ink.
        .buttonStyle(.plain)
        .overlay(alignment: .top) { Rectangle().fill(StudioPalette.rule).frame(height: 0.5) }
        .animation(reduceMotion ? MobileStudioMotion.fade : MobileStudioMotion.select, value: active)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(Self.spoken(version, active: active, facts: facts))
        .accessibilityValue(place.accessibilityLabel)
        .accessibilityHint("Shows what you can do with this version.")
        .accessibilityIdentifier("sound-version-\(version.number)")
    }
}

/// A recording's menu, behind where it is: use it as a reference or a Mix lane, and its copy on this device.
struct MobileSoundRecordingMenu: View, Equatable {
    enum Choice { case reference, mix, download, remove }

    let title: String
    let place: MobileSoundItemPlace
    let file: MobileSoundFileChoice
    let device: String
    let choose: (Choice) -> Void

    nonisolated static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.title == rhs.title && lhs.place == rhs.place && lhs.file == rhs.file && lhs.device == rhs.device
    }

    var body: some View {
        Menu {
            Button("Use as reference in Compose", systemImage: "waveform.badge.magnifyingglass") { choose(.reference) }
                .disabled(!place.isHere)
            Button("Add to Mix", systemImage: "slider.horizontal.3") { choose(.mix) }
                .disabled(!place.isHere)
            MobileSoundFileItems(file: file, device: device, download: { choose(.download) }, remove: { choose(.remove) })
        } label: {
            MobileSoundPlaceMark(place)
                .frame(width: 44, height: 44)
                .contentShape(Rectangle())
        }
        .accessibilityLabel("\(title), \(place.accessibilityLabel)")
        .accessibilityHint("Use it as a reference, add it to Mix, or download or remove it.")
    }
}
