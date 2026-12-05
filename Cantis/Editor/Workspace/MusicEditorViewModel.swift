import AppKit
import Foundation
import Observation

@MainActor
@Observable
final class MusicEditorViewModel {
    let store: MixSessionStore
    let playback: MixPlayback
    private(set) var session = MixSession()
    private(set) var savedMixes: [MixSession] = []
    var selectedID: UUID?
    var errorMessage: String?
    private(set) var operation: String?
    private(set) var progress: Double?
    private(set) var lastExport: URL?
    private(set) var canUndo = false
    private(set) var canRedo = false

    @ObservationIgnored private var undoStack: [MixSession] = []
    @ObservationIgnored private var redoStack: [MixSession] = []
    @ObservationIgnored private var continuousStart: MixSession?
    @ObservationIgnored private var operationID: UUID?
    @ObservationIgnored private var job: Task<Void, Never>?
    @ObservationIgnored private var pendingImports: [(URL, String?, Double)] = []
    @ObservationIgnored private var importing: Set<URL> = []
    @ObservationIgnored var willPlay: (() -> Void)?
    /// Names an added file after its Library take, when it is one.
    @ObservationIgnored var trackTitle: @MainActor (URL) -> String? = { _ in nil }
    @ObservationIgnored private var loadFailed = false
    private var openingOnboardingPiano = false

    // A stable project identity lets people rename, split or remove every lane and still reopen their own edit.
    private static let onboardingPianoID = UUID(uuidString: "F0809A8B-9917-45AB-A143-A12B19458103")!

    init(store: MixSessionStore = .init()) {
        self.store = store
        self.playback = MixPlayback(store: store)
        playback.didFail = { [weak self] error in self?.errorMessage = error.localizedDescription }
        do {
            savedMixes = try store.sessions()
            if let current = try store.load() {
                session = current
                selectedID = current.tracks.first?.id
                playback.update(current)
            }
        } catch {
            loadFailed = true
            errorMessage = "Couldn’t open the saved mix. " + error.localizedDescription
        }
    }

    var selectedTrack: MixTrack? { session.tracks.first { $0.id == selectedID } }
    var busy: Bool { operation != nil || openingOnboardingPiano }
    var canTrashMix: Bool { !busy && !loadFailed && savedMixes.contains { $0.id == session.id } }
    var hasOnboardingPianoMix: Bool { savedMixes.contains { $0.id == Self.onboardingPianoID } }

    /// Copy the complete recording once. Only its non-destructive trim follows the phrase from the tour.
    func openOnboardingPiano(at url: URL, selection: ClosedRange<Double>?) async throws {
        guard !busy else { throw PianoHandoffError.editorBusy }
        guard !loadFailed else { throw PianoHandoffError.unreadableProject }
        adjusting(false)
        try Task.checkCancellation()
        let id = Self.onboardingPianoID
        if hasOnboardingPianoMix {
            if session.id != id { try activate(store.load(id)) }
            return
        }

        openingOnboardingPiano = true
        defer {
            openingOnboardingPiano = false
            importPendingAudio()
        }

        let store = self.store
        var tracks = try await Self.background { try store.importAudio(url, into: id, name: "Piano sonata") }
        var adopted = false
        defer { if !adopted { store.discardImportedAudio(tracks, in: id) } }
        try Task.checkCancellation()
        // A new external file may have been opened while the sample was decoding. Keep it in its original mix.
        guard pendingImports.isEmpty else { throw PianoHandoffError.editorBusy }
        if let selection {
            for index in tracks.indices {
                let start = selection.lowerBound
                let end = min(selection.upperBound, tracks[index].sourceDuration)
                guard start.isFinite, end.isFinite, start >= 0,
                      (end - start) * MixSessionStore.sampleRate >= 1
                else { throw MixAudioError.invalidTrack }
                tracks[index].trimStart = start
                tracks[index].trimEnd = end
            }
        }
        var mix = MixSession(title: "Piano sonata")
        mix.id = id
        mix.tracks = tracks
        try activate(mix)
        adopted = true
    }

    func addAudio(_ url: URL, name: String? = nil, offset: Double = 0) {
        guard !loadFailed else { return }
        if busy {
            pendingImports.append((url, name, offset))
        } else {
            importAudio([(url, name, offset)])
        }
    }

    /// Adds files as new tracks before `index`, or after the last track. While the editor is
    /// busy they wait and join the end of the mix. Returns false when nothing will be added.
    @discardableResult
    func importFiles(_ urls: [URL], at index: Int? = nil) -> Bool {
        guard !urls.isEmpty else { return false }
        guard !loadFailed else {
            errorMessage = "Your saved mix couldn’t be opened, so the audio wasn’t added. Start a new mix from Your mixes, then add it again."
            return false
        }
        let files = urls.map { ($0, nil as String?, 0.0) }
        if busy {
            pendingImports += files
        } else {
            importAudio(files, at: index)
        }
        return true
    }

    /// Files being copied into the mix or waiting to be.
    var filesBeingAdded: [URL] { Array(importing) + pendingImports.map(\.0) }

    func addRedraw(_ url: URL, sourceID: UUID, in mixID: UUID, instrument: InstrumentLayer?) {
        guard !busy, !loadFailed, session.id == mixID,
              let source = session.tracks.first(where: { $0.id == sourceID }) else {
            errorMessage = "The source track is unavailable. You can still find the redraw in the track library."
            return
        }
        let store = self.store
        run("Adding redraw…") { _ in
            let title = Self.shortTitle(instrument?.title ?? "\(source.name) · Redraw")
            var tracks = try await Self.background { try store.importAudio(url, into: mixID, name: title) }
            var adopted = false
            defer { if !adopted { store.discardImportedAudio(tracks, in: mixID) } }
            try Task.checkCancellation()
            for index in tracks.indices {
                tracks[index].offset = source.offset
                if instrument != nil {
                    tracks[index].trimEnd = min(tracks[index].trimEnd, source.duration)
                    tracks[index].gainDB = tracks[index].initialLayerGain(against: source)
                }
            }
            var updated = self.session
            if let index = updated.tracks.firstIndex(where: { $0.id == sourceID }) {
                updated.tracks.insert(contentsOf: tracks, at: index + 1)
            }
            try self.commit(updated)
            self.selectedID = tracks.first?.id
            adopted = true
        }
    }

    private func importAudio(_ files: [(URL, String?, Double)], at insertion: Int? = nil) {
        guard !busy, !loadFailed, !files.isEmpty else { return }
        let store = self.store, id = session.id
        importing = Set(files.map(\.0))
        run("Adding audio…") { _ in
            defer { self.importing = [] }
            var tracks: [MixTrack] = []
            var failures: [String] = []
            var firstTitle: String?
            var adopted = false
            defer { if !adopted { store.discardImportedAudio(tracks, in: id) } }
            for (number, entry) in files.enumerated() {
                try Task.checkCancellation()
                let (url, name, offset) = entry
                do {
                    let title = Self.shortTitle(name ?? self.trackTitle(url) ?? url.deletingPathExtension().lastPathComponent)
                    var newTracks = try await Self.background { try store.importAudio(url, into: id, name: title) }
                    if firstTitle == nil, !newTracks.isEmpty { firstTitle = title }
                    for i in newTracks.indices { newTracks[i].offset = max(0, offset) }
                    tracks.append(contentsOf: newTracks)
                } catch is CancellationError { throw CancellationError() }
                catch { failures.append("\(url.lastPathComponent) — \(error.localizedDescription)") }
                self.progress = Double(number + 1) / Double(files.count)
            }
            try Task.checkCancellation()
            if let first = tracks.first {
                var changed = self.session
                if changed.tracks.isEmpty, changed.title == "Untitled mix" {
                    changed.title = firstTitle ?? first.name
                }
                let position = min(max(0, insertion ?? changed.tracks.count), changed.tracks.count)
                changed.tracks.insert(contentsOf: tracks, at: position)
                try self.commit(changed)
                self.selectedID = first.id
                adopted = true
            }
            if !failures.isEmpty { self.errorMessage = failures.joined(separator: "\n") }
        }
    }

    func update(_ id: UUID, _ change: (inout MixTrack) -> Void) {
        guard !busy, !loadFailed, let index = session.tracks.firstIndex(where: { $0.id == id }) else { return }
        var updated = session
        change(&updated.tracks[index])
        guard updated != session else { return }
        if continuousStart != nil {
            session = updated
            playback.update(updated)
        } else {
            do { try commit(updated) } catch { errorMessage = error.localizedDescription }
        }
    }

    func setTiming(_ trackID: UUID, start: Double, end: Double, offset: Double) -> Bool {
        guard let track = session.tracks.first(where: { $0.id == trackID }),
              start.isFinite, end.isFinite, offset.isFinite, start >= 0, offset >= 0,
              end <= track.sourceDuration + 0.000_001, start < end,
              offset <= Double(Int32.max), (min(end, track.sourceDuration) - start) * MixSessionStore.sampleRate >= 1
        else {
            errorMessage = "Choose an end after the start and within the source recording. The timeline position must be zero or later."
            return false
        }
        update(trackID) { $0.trimStart = start; $0.trimEnd = min(end, track.sourceDuration); $0.offset = offset }
        return true
    }

    func timingHint(for trackID: UUID, referenceID: UUID, start: Double, end: Double,
                    position: Double) async throws -> RhythmAlignment.Hint? {
        guard !busy, trackID != referenceID,
              let track = session.tracks.first(where: { $0.id == trackID }),
              let reference = session.tracks.first(where: { $0.id == referenceID }),
              start.isFinite, end.isFinite, position.isFinite,
              start >= 0, end > start, end <= track.sourceDuration else { return nil }
        let source = RhythmAlignment.Input(url: store.sourceURL(for: track, in: session.id),
                                           channels: track.channels, trim: start..<end, position: position)
        let guide = RhythmAlignment.Input(url: store.sourceURL(for: reference, in: session.id),
                                          channels: reference.channels, trim: reference.trimStart..<reference.trimEnd,
                                          position: reference.offset)
        return try await Self.background { try RhythmAlignment.hint(for: source, against: guide) }
    }

    func matchBPM(_ trackID: UUID, start: Double, end: Double, hint: RhythmAlignment.Hint) -> Bool {
        let rate = 1 / hint.stretch
        guard !busy, !loadFailed, rate.isFinite, (0.25...4).contains(rate), abs(rate - 1) >= 0.015,
              let anchor = hint.anchors.first,
              let index = session.tracks.firstIndex(where: { $0.id == trackID }) else { return false }

        var region = session.tracks[index]
        guard start.isFinite, end.isFinite, start >= 0, end <= region.sourceDuration, end > start,
              anchor.source >= start, anchor.source < end else { return false }
        region.trimStart = start
        region.trimEnd = end
        let source = region
        let position = anchor.target - (anchor.source - start) / rate
        guard position.isFinite else { return false }
        let store = self.store, id = session.id
        run("Matching tempo…") { _ in
            let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let destination = directory.appending(path: "Tempo matched.caf")
            let imported = try await Self.background {
                try store.renderTempoMatchedClip(source, in: id, rate: rate, to: destination)
                return try store.importAudio(destination, into: id, name: source.name)
            }
            var adopted = false
            defer { if !adopted { store.discardImportedAudio(imported, in: id) } }
            try Task.checkCancellation()
            guard imported.count == 1, var matched = imported.first else { throw MixAudioError.invalidTrack }
            matched.id = source.id
            matched.offset = max(0, position)
            matched.trimStart = max(0, -position)
            guard (matched.trimEnd - matched.trimStart) * MixSessionStore.sampleRate >= 1
            else { throw MixAudioError.invalidTrack }
            matched.gainDB = source.gainDB
            matched.pan = source.pan
            matched.isMuted = source.isMuted
            matched.isSolo = source.isSolo
            var updated = self.session
            updated.tracks[index] = matched
            try self.commit(updated)
            adopted = true
        }
        return true
    }

    func adjusting(_ active: Bool) {
        if active {
            if continuousStart == nil { continuousStart = session }
        } else if let before = continuousStart {
            continuousStart = nil
            guard session != before else { return }
            do { try persist(session); remember(before) }
            catch { session = before; playback.update(before); errorMessage = error.localizedDescription }
        }
    }

    func rename(_ title: String) {
        let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !busy, !title.isEmpty else { return }
        var copy = session
        copy.title = Self.shortTitle(title)
        do { try commit(copy) } catch { errorMessage = error.localizedDescription }
    }

    func rename(_ id: UUID, title: String) {
        let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !title.isEmpty else { return }
        update(id) { $0.name = Self.shortTitle(title) }
    }

    private static func shortTitle(_ title: String) -> String {
        var value = ""
        for character in title {
            guard value.utf8.count + String(character).utf8.count <= 160 else { break }
            value.append(character)
        }
        return value.isEmpty ? "Untitled mix" : value
    }

    func cut(_ track: MixTrack) {
        let time = playback.position
        guard !busy, time > track.offset, time < track.offset + track.duration,
              let index = session.tracks.firstIndex(where: { $0.id == track.id }) else { return }
        let rate = MixSessionStore.sampleRate
        let timelineFrame = (time * rate).rounded()
        let frame = timelineFrame / rate
        let sourceTime = ((track.trimStart * rate).rounded() + timelineFrame - (track.offset * rate).rounded()) / rate
        guard sourceTime > track.trimStart, sourceTime < track.trimEnd else { return }
        var left = track
        left.trimEnd = sourceTime
        var right = track
        right.id = UUID()
        right.trimStart = sourceTime
        right.offset = frame
        var updated = session
        updated.tracks.replaceSubrange(index...index, with: [left, right])
        do { try commit(updated); selectedID = right.id } catch { errorMessage = error.localizedDescription }
    }

    func splitChannels(_ track: MixTrack) {
        guard !busy, let index = session.tracks.firstIndex(where: { $0.id == track.id }) else { return }
        do {
            let lanes = try store.splitChannels(track)
            var copy = session
            copy.tracks.replaceSubrange(index...index, with: lanes)
            try commit(copy)
            selectedID = lanes.first?.id
        } catch { errorMessage = error.localizedDescription }
    }

    func separate(_ track: MixTrack, method: StemSeparationMethod, engine: NativeInferenceEngine) {
        guard !busy, let index = session.tracks.firstIndex(where: { $0.id == track.id }) else { return }
        var usesModel = false
        if case .instruments = method {
            guard MusicStemSeparator.supportsInstruments else {
                errorMessage = "Instrument separation requires macOS 27 or later."
                return
            }
            guard engine.beginTraining(.stemSeparation) else {
                errorMessage = "Finish the current model operation before extracting an instrument."
                return
            }
            usesModel = true
        }
        let store = self.store, id = session.id
        run("Separating \(track.name)…") { token in
            defer { if usesModel { engine.endTraining() } }
            let directory = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let clip = directory.appending(path: "Source.wav")
            try await Self.background { try store.renderClip(track, in: id, to: clip) }
            let files = try await MusicStemSeparator.separate(clip, method: method, into: directory) { fraction in
                Task { @MainActor in
                    guard self.operationID == token else { return }
                    self.progress = max(self.progress ?? 0, fraction)
                }
            }
            var parts: [MixTrack] = []
            var adopted = false
            defer { if !adopted { store.discardImportedAudio(parts, in: id) } }
            for url in files {
                let name = url.deletingPathExtension().lastPathComponent
                var imported = try await Self.background { try store.importAudio(url, into: id, name: name) }
                for i in imported.indices {
                    imported[i].offset = track.offset
                    imported[i].gainDB = track.gainDB
                    imported[i].pan = track.pan
                    imported[i].isMuted = track.isMuted
                    imported[i].isSolo = track.isSolo
                }
                parts += imported
            }
            try Task.checkCancellation()
            var updated = self.session
            updated.tracks.replaceSubrange(index...index, with: parts)
            try self.commit(updated)
            self.selectedID = parts.first?.id
            adopted = true
        }
    }

    func remove(_ track: MixTrack) {
        removeTracks([track.id])
    }

    func removeTracks(_ ids: Set<UUID>) {
        guard !busy, !loadFailed, !ids.isEmpty else { return }
        var updated = session
        updated.tracks.removeAll { ids.contains($0.id) }
        let nextSelection: UUID?
        if let index = session.tracks.firstIndex(where: { $0.id == selectedID && ids.contains($0.id) }) {
            nextSelection = session.tracks[index...].first { !ids.contains($0.id) }?.id ?? updated.tracks.last?.id
        } else {
            nextSelection = selectedID
        }
        do {
            try commit(updated)
            selectedID = nextSelection
        } catch { errorMessage = error.localizedDescription }
    }

    func setMuted(_ muted: Bool, for ids: Set<UUID>) {
        editTrackStates { track in
            if ids.contains(track.id) { track.isMuted = muted }
        }
    }

    func soloTracks(_ ids: Set<UUID>) {
        editTrackStates { $0.isSolo = ids.contains($0.id) }
    }

    func canMoveTracks(_ ids: Set<UUID>, down: Bool) -> Bool {
        movableIndices(ids, down: down).contains { index in
            ids.contains(session.tracks[index].id) && !ids.contains(session.tracks[index + (down ? 1 : -1)].id)
        }
    }

    func moveTracks(_ ids: Set<UUID>, down: Bool) {
        guard !busy, !loadFailed else { return }
        var updated = session
        let step = down ? 1 : -1
        for index in movableIndices(ids, down: down) {
            let next = index + step
            if ids.contains(updated.tracks[index].id), !ids.contains(updated.tracks[next].id) {
                updated.tracks.swapAt(index, next)
            }
        }
        do { try commit(updated) } catch { errorMessage = error.localizedDescription }
    }

    private func movableIndices(_ ids: Set<UUID>, down: Bool) -> [Int] {
        guard !ids.isEmpty, session.tracks.count > 1 else { return [] }
        return down ? Array((0..<(session.tracks.count - 1)).reversed()) : Array(1..<session.tracks.count)
    }

    func reorderTracks(_ ids: Set<UUID>, beside target: UUID, after: Bool) {
        guard !busy, !loadFailed, !ids.isEmpty, !ids.contains(target) else { return }
        let moved = session.tracks.filter { ids.contains($0.id) }
        guard moved.count == ids.count else { return }
        var updated = session
        updated.tracks.removeAll { ids.contains($0.id) }
        guard let index = updated.tracks.firstIndex(where: { $0.id == target }) else { return }
        updated.tracks.insert(contentsOf: moved, at: after ? index + 1 : index)
        do { try commit(updated) } catch { errorMessage = error.localizedDescription }
    }

    private func editTrackStates(_ change: (inout MixTrack) -> Void) {
        guard !busy, !loadFailed else { return }
        var updated = session
        for index in updated.tracks.indices { change(&updated.tracks[index]) }
        do { try commit(updated) } catch { errorMessage = error.localizedDescription }
    }

    func trashMix(_ id: UUID) {
        guard canTrashMix, session.id == id else { return }
        do {
            let replacement = try savedMixes.first { $0.id != id }.map { try store.load($0.id) }
            try store.trash(session, opening: replacement)
            savedMixes.removeAll { $0.id == id }
            if let replacement { recordSavedMix(replacement) }
            showMix(replacement ?? MixSession())
        } catch { errorMessage = "Couldn’t move the mix to Trash. " + error.localizedDescription }
    }

    func createMix() {
        if loadFailed || !session.tracks.isEmpty { open(MixSession()) }
    }

    func open(_ requested: MixSession) {
        guard !busy else { return }
        do {
            let mix = savedMixes.contains(where: { $0.id == requested.id }) ? try store.load(requested.id) : requested
            try activate(mix)
        } catch { errorMessage = error.localizedDescription }
    }

    private func activate(_ mix: MixSession) throws {
        try persist(mix)
        showMix(mix)
    }

    private func showMix(_ mix: MixSession) {
        stopPlayback()
        session = mix
        playback.update(mix)
        selectedID = mix.tracks.first?.id
        undoStack.removeAll()
        redoStack.removeAll()
        continuousStart = nil
        syncHistory()
        loadFailed = false
        lastExport = nil
    }

    func undo() { stepHistory(backward: true) }
    func redo() { stepHistory(backward: false) }

    private func stepHistory(backward: Bool) {
        guard !busy, let previous = backward ? undoStack.last : redoStack.last else { return }
        do {
            try persist(previous)
            if backward { undoStack.removeLast(); redoStack.append(session) }
            else { redoStack.removeLast(); undoStack.append(session) }
            adopt(previous)
            syncHistory()
        } catch { errorMessage = error.localizedDescription }
    }

    private func commit(_ changed: MixSession) throws {
        guard changed != session else { return }
        try persist(changed)
        remember(session)
        adopt(changed)
    }

    private func adopt(_ mix: MixSession) {
        session = mix
        playback.update(mix)
        if !mix.tracks.contains(where: { $0.id == selectedID }) { selectedID = mix.tracks.first?.id }
        lastExport = nil
    }

    private func remember(_ mix: MixSession) {
        undoStack.append(mix)
        if undoStack.count > 30 { undoStack.removeFirst() }
        redoStack.removeAll()
        syncHistory()
    }

    private func syncHistory() { canUndo = !undoStack.isEmpty; canRedo = !redoStack.isEmpty }

    private func persist(_ mix: MixSession) throws {
        try store.save(mix)
        recordSavedMix(mix)
    }

    private func recordSavedMix(_ mix: MixSession) {
        savedMixes.removeAll { $0.id == mix.id }
        savedMixes.insert(mix, at: 0)
    }

    var hasPlaybackSession: Bool { playback.hasPlaybackSession }
    var isPlaybackRequested: Bool { playback.isPlaybackRequested }

    func togglePlayback() {
        guard !session.tracks.isEmpty else { return }
        if isPlaybackRequested {
            playback.pause()
        } else {
            willPlay?()
            playback.play(session, from: playback.position)
        }
    }

    func pausePlayback() { playback.pause() }
    func yieldPlayback() { playback.yieldPlayback() }
    func stopPlayback() { playback.stop() }
    func seek(_ value: Double) { playback.seek(to: min(session.duration, max(0, value))) }

    func checkMix(_ snapshot: MixSession, selectedID: UUID?, near position: Double) async throws -> MixCheck.Report {
        let store = self.store
        return try await Self.background {
            try MixCheck.analyze(snapshot, selectedID: selectedID, near: position, store: store)
        }
    }

    @discardableResult
    func jumpToMixFinding(at position: Double, trackID: UUID?, in snapshot: MixSession) -> Bool {
        guard !busy, session == snapshot else { return false }
        pausePlayback()
        if let trackID, session.tracks.contains(where: { $0.id == trackID }) { selectedID = trackID }
        seek(position)
        return true
    }

    @discardableResult
    func auditionMix(at position: Double, in snapshot: MixSession, fix: MixCheck.Fix? = nil, inMono: Bool = false) -> Bool {
        guard !busy, session == snapshot else { return false }
        let start = max(0, position - 0.6)
        let end = min(session.duration, position + 3.5)
        let comparison = fix?.preview(of: snapshot)
        guard end > start, fix == nil || comparison != nil else { return false }
        willPlay?()
        playback.play(session, from: start, through: end, inMono: inMono, comparison: comparison)
        return true
    }

    func endMixAudition() {
        if playback.isAuditioning { pausePlayback() }
    }

    @discardableResult
    func applyMixFix(_ fix: MixCheck.Fix, to snapshot: MixSession) -> Bool {
        guard !busy, !loadFailed, continuousStart == nil, session == snapshot,
              let edited = fix.preview(of: snapshot) else { return false }
        do {
            try commit(edited)
            return true
        } catch {
            errorMessage = error.localizedDescription
            return false
        }
    }

    func export(to url: URL) {
        guard !busy, !session.tracks.isEmpty else { return }
        let snapshot = session, store = self.store
        run("Exporting stereo mix…") { _ in
            try await Self.background { _ = try store.render(snapshot, to: url) }
            self.lastExport = url
        }
    }

    func exportTracks(to parent: URL) {
        guard !busy, !session.tracks.isEmpty else { return }
        let snapshot = session, store = self.store
        run("Exporting individual tracks…") { _ in
            self.lastExport = try await Self.background { try store.exportTracks(snapshot, into: parent) }
        }
    }

    func cancel() { job?.cancel() }

    private func run(_ title: String, work: @escaping @MainActor (UUID) async throws -> Void) {
        adjusting(false)
        let token = UUID()
        operationID = token
        operation = title
        progress = nil
        lastExport = nil
        job = Task {
            do { try await work(token) }
            catch is CancellationError { }
            catch { errorMessage = error.localizedDescription }
            operation = nil
            operationID = nil
            progress = nil
            job = nil
            importPendingAudio()
        }
    }

    private func importPendingAudio() {
        let next = pendingImports
        pendingImports.removeAll()
        if !next.isEmpty { importAudio(next) }
    }

    private enum PianoHandoffError: LocalizedError {
        case editorBusy, unreadableProject

        var errorDescription: String? {
            switch self {
            case .editorBusy: "The editor is working on another track. Open the piano mix when it finishes."
            case .unreadableProject: "Open a saved mix in the editor before starting the piano demo."
            }
        }
    }

    private nonisolated static func background<T: Sendable>(_ work: @Sendable @escaping () throws -> T) async throws -> T {
        let task = Task.detached(priority: .userInitiated, operation: work)
        return try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
    }
}
