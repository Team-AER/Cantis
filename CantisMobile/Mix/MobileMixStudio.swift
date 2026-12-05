import AVFAudio
import Foundation
import MediaPlayer
import Observation

@MainActor
@Observable
final class MobileMixStudio {
    let playback: MixPlayback
    private(set) var session = MixSession()
    private(set) var savedMixes: [MixSession] = []
    var selectedID: UUID?
    var errorMessage: String?
    private(set) var operation: String?
    private(set) var exportedMix: URL?
    private(set) var exportedTracks: URL?

    @ObservationIgnored private let store: MixSessionStore
    @ObservationIgnored private var work: Task<Void, Never>?
    /// Files waiting to import, each with the lane it was dropped on. New lanes go below that lane, or at the end.
    @ObservationIgnored private var pendingImports: [(url: URL, after: UUID?)] = []
    /// The name a lane takes for audio the app knows by another name, such as a take's title for its `track` file.
    /// Audio it does not know is named after its file.
    @ObservationIgnored var describe: (URL) -> String? = { _ in nil }
    private var undoStack: [MixSession] = []
    private var redoStack: [MixSession] = []
    @ObservationIgnored private var adjustmentStart: MixSession?
    @ObservationIgnored private var nowPlaying: NowPlayingSession?
    @ObservationIgnored private var nowPlayingState: NowPlayingState?

    /// What the system shows for a mix. Fader and pan edits leave it unchanged.
    private struct NowPlayingState: Equatable {
        var title: String
        var duration: Double
        var hasTracks: Bool
        var isPlaying: Bool
        var isRequested: Bool
    }

    init(store: MixSessionStore = MixSessionStore()) {
        self.store = store
        playback = MixPlayback(store: store)
        playback.didFail = { [weak self] error in self?.errorMessage = error.localizedDescription }
        nowPlaying = NowPlayingSession(commands: .init(
            play: { [weak self] in
                guard let self, !session.tracks.isEmpty, !busy else { return false }
                if !isPlaying { togglePlayback() }
                return true
            },
            pause: { [weak self] in
                guard let self, isPlaying else { return false }
                pause()
                return true
            },
            toggle: { [weak self] in
                guard let self, !session.tracks.isEmpty, !busy else { return false }
                togglePlayback()
                return true
            },
            seek: { [weak self] time in
                guard let self, !session.tracks.isEmpty, !busy else { return false }
                seek(to: time)
                return true
            }))
        observeTransport()
        do {
            if let current = try store.load() { show(current) }
        } catch {
            errorMessage = "Couldn’t reopen the last mix. \(error.localizedDescription)"
        }
        do {
            savedMixes = try store.sessions()
        } catch {
            errorMessage = "Couldn’t list saved mixes. \(error.localizedDescription)"
        }
    }

    var busy: Bool { operation != nil }
    var isPlaying: Bool { playback.isPlaybackRequested }
    var selectedTrack: MixTrack? { session.tracks.first { $0.id == selectedID } }
    var canUndo: Bool { !undoStack.isEmpty }
    var canRedo: Bool { !redoStack.isEmpty }
    var canSplitAtPlayhead: Bool { selectedTrack.map { splitFrame(in: $0) != nil } ?? false }

    func add(_ url: URL) { importFiles([url]) }

    func importFiles(_ urls: [URL], after lane: UUID? = nil) {
        pendingImports += urls.map { ($0, lane) }
        importQueuedAudio()
    }

    /// Inserts each group of imported lanes below the lane it targets, keeping drop order when several groups
    /// target the same lane. Groups without a target, or whose lane has gone, are appended.
    static func placing(_ groups: [(after: UUID?, tracks: [MixTrack])], in tracks: [MixTrack]) -> [MixTrack] {
        var result = tracks
        var lastInserted: [UUID: UUID] = [:]
        for group in groups {
            guard let last = group.tracks.last else { continue }
            if let lane = group.after, let index = result.firstIndex(where: { $0.id == (lastInserted[lane] ?? lane) }) {
                result.insert(contentsOf: group.tracks, at: index + 1)
                lastInserted[lane] = last.id
            } else {
                result += group.tracks
            }
        }
        return result
    }

    private func importQueuedAudio() {
        guard !busy, !pendingImports.isEmpty else { return }
        let store = self.store
        let id = session.id
        let requests = pendingImports.map { ($0.url, $0.after, describe($0.url)) }
        pendingImports.removeAll()
        run("Importing audio…") {
            let (groups, failures) = try await Self.background {
                var imported: [(after: UUID?, tracks: [MixTrack])] = []
                var failures: [String] = []
                do {
                    for (url, after, name) in requests {
                        do {
                            try Task.checkCancellation()
                            let title = Self.title(name ?? url.deletingPathExtension().lastPathComponent)
                            imported.append((after, try store.importAudio(url, into: id, name: title)))
                        } catch is CancellationError {
                            throw CancellationError()
                        } catch {
                            failures.append("\(url.lastPathComponent)\n\(error.localizedDescription)")
                        }
                    }
                    return (imported, failures)
                } catch {
                    store.discardImportedAudio(imported.flatMap(\.tracks), in: id)
                    throw error
                }
            }
            let tracks = groups.flatMap(\.tracks)
            var adopted = false
            defer { if !adopted { store.discardImportedAudio(tracks, in: id) } }
            try Task.checkCancellation()
            if let first = tracks.first {
                var mix = self.session
                if mix.tracks.isEmpty, mix.title == MixSession().title { mix.title = first.name }
                mix.tracks = Self.placing(groups, in: mix.tracks)
                try self.commit(mix)
                self.selectedID = first.id
                adopted = true
            }
            if !failures.isEmpty { self.errorMessage = failures.joined(separator: "\n\n") }
        }
    }

    func createMix(title: String) {
        guard !busy else { return }
        activate(MixSession(title: Self.title(title)))
    }

    func open(_ id: UUID) {
        guard !busy, id != session.id else { return }
        do { activate(try store.load(id)) }
        catch { errorMessage = error.localizedDescription }
    }

    func removeSavedMix(_ id: UUID) {
        guard !busy, savedMixes.contains(where: { $0.id == id }) else { return }
        let replacingCurrent = id == session.id
        let replacementID = replacingCurrent ? savedMixes.first { $0.id != id }?.id : nil
        let store = self.store
        run("Removing mix…") {
            let replacement = try await Self.background {
                let next = try replacementID.map { try store.load($0) }
                try store.remove(id, opening: next)
                return next
            }
            self.savedMixes.removeAll { $0.id == id }
            if replacingCurrent { self.show(replacement ?? MixSession()) }
        }
    }

    func renameMix(_ title: String) {
        guard !busy else { return }
        adjusting(false)
        var changed = session
        changed.title = Self.title(title)
        do { try commit(changed) }
        catch { errorMessage = error.localizedDescription }
    }

    func update(_ id: UUID, _ edit: (inout MixTrack) -> Void) {
        guard !busy, let index = session.tracks.firstIndex(where: { $0.id == id }) else { return }
        var mix = session
        edit(&mix.tracks[index])
        guard mix != session else { return }
        if adjustmentStart != nil {
            session = mix
            playback.update(mix)
        } else {
            do { try commit(mix) }
            catch { errorMessage = error.localizedDescription }
        }
    }

    func adjusting(_ editing: Bool) {
        if editing {
            guard !busy, adjustmentStart == nil else { return }
            adjustmentStart = session
            return
        }
        guard let previous = adjustmentStart else { return }
        adjustmentStart = nil
        guard previous != session else { return }
        do {
            try persist(session)
            remember(previous)
            clearExport()
        } catch {
            adopt(previous)
            errorMessage = error.localizedDescription
        }
    }

    func setTiming(_ id: UUID, start: Double, end: Double, offset: Double) throws {
        guard !busy, let index = session.tracks.firstIndex(where: { $0.id == id }) else { throw MixAudioError.invalidTrack }
        adjusting(false)
        var mix = session
        mix.tracks[index].trimStart = start
        mix.tracks[index].trimEnd = end
        mix.tracks[index].offset = offset
        try MixSessionStore.validate(mix)
        guard !mix.tracks[index].timelineFrames.isEmpty else { throw MixAudioError.invalidTrack }
        try commit(mix)
    }

    func splitAtPlayhead() {
        guard !busy else { return }
        adjusting(false)
        guard let track = selectedTrack, let frame = splitFrame(in: track) else { return }
        let rate = MixSessionStore.sampleRate
        let sourceFrame = MixSessionStore.frame(track.trimStart) + frame - track.timelineFrames.lowerBound
        var first = track
        first.trimEnd = Double(sourceFrame) / rate
        var second = track
        second.id = UUID()
        second.trimStart = first.trimEnd
        second.offset = Double(frame) / rate
        replace(track, with: [first, second], selection: second.id)
    }

    func splitStereo() {
        guard !busy else { return }
        adjusting(false)
        guard let track = selectedTrack else { return }
        do {
            let lanes = try store.splitChannels(track)
            replace(track, with: lanes, selection: lanes.first?.id)
        } catch { errorMessage = error.localizedDescription }
    }

    func splitTonalAndTransients() {
        guard !busy else { return }
        adjusting(false)
        guard let track = selectedTrack else { return }
        let store = self.store
        let id = session.id
        run("Splitting tonal and transient audio…") {
            let lanes = try await Self.makeTonalLanes(track, in: id, store: store)
            var adopted = false
            defer { if !adopted { store.discardImportedAudio(lanes, in: id) } }
            try Task.checkCancellation()
            guard let index = self.session.tracks.firstIndex(where: { $0.id == track.id }) else { throw MixAudioError.invalidTrack }
            var mix = self.session
            mix.tracks.replaceSubrange(index...index, with: lanes)
            try self.commit(mix)
            self.selectedID = lanes.first?.id
            adopted = true
        }
    }

    @concurrent private static func makeTonalLanes(_ track: MixTrack, in id: UUID, store: MixSessionStore) async throws -> [MixTrack] {
        let manager = FileManager.default
        let directory = manager.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? manager.removeItem(at: directory) }
        let clip = directory.appending(path: "Clip.caf")
        try store.renderClip(track, in: id, to: clip)
        let files = try await MusicStemSeparator.separate(clip, method: .harmonicPercussive, into: directory)
        var lanes: [MixTrack] = []
        do {
            for url in files {
                let label = url.deletingPathExtension().lastPathComponent
                var parts = try store.importAudio(url, into: id, name: "\(track.name) · \(label)")
                for index in parts.indices {
                    parts[index].offset = track.offset
                    parts[index].gainDB = track.gainDB
                    parts[index].pan = track.pan
                    parts[index].isMuted = track.isMuted
                    parts[index].isSolo = track.isSolo
                }
                lanes += parts
            }
            try Task.checkCancellation()
            return lanes
        } catch {
            store.discardImportedAudio(lanes, in: id)
            throw error
        }
    }

    func remove(_ track: MixTrack) { replace(track, with: []) }

    private func splitFrame(in track: MixTrack) -> Int64? {
        let time = MixSessionStore.frame(playback.position)
        let range = track.timelineFrames
        return time > range.lowerBound && time < range.upperBound ? time : nil
    }

    private func replace(_ track: MixTrack, with lanes: [MixTrack], selection: UUID? = nil) {
        guard !busy, let index = session.tracks.firstIndex(where: { $0.id == track.id }) else { return }
        adjusting(false)
        var mix = session
        mix.tracks.replaceSubrange(index...index, with: lanes)
        do {
            try commit(mix)
            if let selection { selectedID = selection }
        } catch { errorMessage = error.localizedDescription }
    }

    func undo() { stepHistory(backward: true) }
    func redo() { stepHistory(backward: false) }

    private func stepHistory(backward: Bool) {
        guard !busy else { return }
        adjusting(false)
        guard let mix = backward ? undoStack.last : redoStack.last else { return }
        do {
            try persist(mix)
            if backward {
                undoStack.removeLast()
                redoStack.append(session)
            } else {
                redoStack.removeLast()
                undoStack.append(session)
            }
            adopt(mix)
        } catch { errorMessage = error.localizedDescription }
    }

    private func commit(_ mix: MixSession) throws {
        guard mix != session else { return }
        try persist(mix)
        remember(session)
        adopt(mix)
    }

    private func remember(_ mix: MixSession) {
        undoStack.append(mix)
        if undoStack.count > 30 { undoStack.removeFirst() }
        redoStack.removeAll()
    }

    private func activate(_ mix: MixSession) {
        adjusting(false)
        do {
            try persist(mix)
            show(mix)
        } catch { errorMessage = error.localizedDescription }
    }

    private func show(_ mix: MixSession) {
        playback.stop()
        adopt(mix)
        selectedID = mix.tracks.first?.id
        undoStack.removeAll()
        redoStack.removeAll()
    }

    private func persist(_ mix: MixSession) throws {
        try store.save(mix)
        savedMixes.removeAll { $0.id == mix.id }
        savedMixes.insert(mix, at: 0)
    }

    private func adopt(_ mix: MixSession) {
        session = mix
        playback.update(mix)
        if selectedTrack == nil { selectedID = mix.tracks.first?.id }
        clearExport()
    }

    private func clearExport() {
        exportedMix = nil
        exportedTracks = nil
    }

    func togglePlayback() {
        guard !busy, !session.tracks.isEmpty else { return }
        if isPlaying {
            playback.pause()
        } else {
            startPlayback(at: playback.position)
        }
    }

    private func startPlayback(at position: Double, through end: Double? = nil,
                               inMono: Bool = false, comparison: MixSession? = nil) {
        do {
            let audio = AVAudioSession.sharedInstance()
            try audio.setCategory(.playback)
            try audio.setActive(true)
            playback.play(session, from: position, through: end, inMono: inMono, comparison: comparison)
        } catch { errorMessage = error.localizedDescription }
    }

    /// Keeps the playhead and the system's paused Now Playing entry, for example through a call.
    func pause() {
        playback.pause()
    }

    func stop() {
        playback.yieldPlayback()
        nowPlaying?.clear()
        nowPlayingState = nil
    }

    func seek(to position: Double) {
        playback.seek(to: position)
        publishNowPlaying(force: true)
    }

    /// Republish when the transport, title, length or emptiness changes. The system extrapolates position
    /// from the rate. Observation tracks `session` as a whole, so gain and pan edits still wake this up;
    /// they are dropped by comparing `NowPlayingState` before anything is published.
    private func observeTransport() {
        withObservationTracking {
            _ = playback.isPlaying
            _ = playback.isPlaybackRequested
            _ = session.title
            _ = session.duration
            _ = session.tracks.isEmpty
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                self?.publishNowPlaying()
                self?.observeTransport()
            }
        }
    }

    private func publishNowPlaying(force: Bool = false) {
        guard let nowPlaying else { return }
        let state = NowPlayingState(title: session.title, duration: session.duration, hasTracks: !session.tracks.isEmpty,
                                    isPlaying: playback.isPlaying, isRequested: playback.isPlaybackRequested)
        guard force || state != nowPlayingState else { return }
        nowPlayingState = state
        guard state.hasTracks else {
            nowPlaying.clear()
            return
        }
        nowPlaying.update(.init(title: session.title, artist: "Cantis mix", duration: session.duration,
                                elapsed: playback.position, isPlaying: playback.isPlaying),
                          claim: playback.isPlaybackRequested, artworkKey: "mix") {
            NowPlayingSession.appIconArtwork()
        }
    }

    func checkMix(_ snapshot: MixSession, selectedID: UUID?, near position: Double) async throws -> MixCheck.Report {
        guard !busy, session == snapshot else { throw CancellationError() }
        stop()
        operation = "Checking mix…"
        defer {
            operation = nil
            importQueuedAudio()
        }
        let store = self.store
        return try await Self.background { try MixCheck.analyze(snapshot, selectedID: selectedID, near: position, store: store) }
    }

    func jumpToFinding(at position: Double, trackID: UUID?, in snapshot: MixSession) {
        guard !busy, session == snapshot else { return }
        stop()
        if let trackID { selectedID = trackID }
        seek(to: position)
    }

    func previewFinding(at position: Double, in snapshot: MixSession, fix: MixCheck.Fix? = nil, inMono: Bool = false) {
        guard !busy, session == snapshot else { return }
        let start = max(0, position - 0.6)
        let end = min(session.duration, position + 3.5)
        let comparison = fix?.preview(of: snapshot)
        guard end > start, fix == nil || comparison != nil else { return }
        startPlayback(at: start, through: end, inMono: inMono, comparison: comparison)
    }

    func applyMixFix(_ fix: MixCheck.Fix, to snapshot: MixSession) -> Bool {
        guard !busy, session == snapshot, let edited = fix.preview(of: snapshot) else { return false }
        do {
            try commit(edited)
            return true
        } catch {
            errorMessage = error.localizedDescription
            return false
        }
    }

    func reimagineSelected(using handoff: @escaping @MainActor (URL) async throws -> Void) {
        guard !busy else { return }
        adjusting(false)
        guard let track = selectedTrack else { return }
        let store = self.store
        let id = session.id
        run("Preparing source recording…") {
            let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
            defer { try? FileManager.default.removeItem(at: directory) }
            let url = directory.appending(path: MixSessionStore.exportName(track.name) + ".caf")
            try await Self.background {
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                try store.renderClip(track, in: id, to: url)
            }
            try Task.checkCancellation()
            try await handoff(url)
        }
    }

    func exportMix() {
        guard !busy, !session.tracks.isEmpty else { return }
        adjusting(false)
        let store = self.store
        let mix = session
        run("Rendering stereo WAV…") {
            self.exportedMix = try await Self.background {
                let manager = FileManager.default
                let directory = manager.temporaryDirectory.appending(path: UUID().uuidString, directoryHint: .isDirectory)
                try manager.createDirectory(at: directory, withIntermediateDirectories: true)
                let url = directory.appending(path: MixSessionStore.exportName(mix.title) + ".wav")
                do {
                    try store.render(mix, to: url)
                    return url
                } catch {
                    try? manager.removeItem(at: directory)
                    throw error
                }
            }
        }
    }

    func exportTracks(into folder: URL) {
        guard !busy, !session.tracks.isEmpty else { return }
        adjusting(false)
        let store = self.store
        let mix = session
        run("Exporting track WAVs…") {
            self.exportedTracks = try await Self.background { try store.exportTracks(mix, into: folder) }
        }
    }

    func cancelOperation() {
        pendingImports.removeAll()
        work?.cancel()
    }

    private func run(_ label: String, _ action: @escaping @MainActor () async throws -> Void) {
        adjusting(false)
        stop()
        operation = label
        work = Task {
            do { try await action() }
            catch is CancellationError { }
            catch { errorMessage = error.localizedDescription }
            operation = nil
            work = nil
            importQueuedAudio()
        }
    }

    private nonisolated static func background<T: Sendable>(_ action: @escaping @Sendable () throws -> T) async throws -> T {
        try Task.checkCancellation()
        let task = Task.detached(priority: .userInitiated, operation: action)
        return try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
    }

    private nonisolated static func title(_ name: String) -> String {
        let trimmed = name.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? MixSession().title : String(trimmed.prefix(160))
    }
}
