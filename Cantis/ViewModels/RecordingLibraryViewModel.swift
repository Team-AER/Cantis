import Foundation
import Observation
import SwiftUI

/// Library's Recordings collection: audio imported in Library and every clip chosen in Compose.
@MainActor
@Observable
final class RecordingLibraryViewModel {
    let store: RecordingLibraryStore
    private(set) var recordings: [LibraryRecording] = []
    /// Recordings whose saved audio file is missing or empty.
    private(set) var missingAudio: Set<UUID> = []
    /// Recordings that share a name and day with another, so their rows add the time of day.
    private(set) var showsTime: Set<UUID> = []
    private(set) var issues: [RecordingLibraryStore.Issue] = []
    private(set) var importing = false
    private(set) var waveforms: [UUID: [Float]] = [:]
    /// False until the first listing returns, so an unread library is not shown as empty.
    private(set) var loaded = false
    var selectedID: UUID?
    /// A short confirmation, such as a file that was already in the library.
    var notice: String?
    var errorMessage: String?

    /// Files dropped or chosen while an import runs. That import takes them in before it finishes.
    @ObservationIgnored private var queuedImports: [URL] = []
    /// Sleeve waveforms being read, by recording. A row that reappears joins the read in flight.
    @ObservationIgnored private var waveformReads: [UUID: (token: UUID, task: Task<Void, Never>)] = [:]
    /// Decoding is disk- and CPU-heavy, so only a few sleeves read at once.
    @ObservationIgnored private let waveformSlots = Slots(2)

    init(store: RecordingLibraryStore = RecordingLibraryStore()) {
        self.store = store
    }

    var available: [LibraryRecording] { recordings.filter { !missingAudio.contains($0.id) } }

    func url(for recording: LibraryRecording) -> URL { store.audioURL(recording) }

    func reload() async {
        let contents = await store.contents()
        recordings = contents.recordings
        missingAudio = contents.missingAudio
        showsTime = Self.sharingNameAndDay(contents.recordings)
        issues = contents.issues
        loaded = true
        if let selectedID, !recordings.contains(where: { $0.id == selectedID }) { self.selectedID = nil }
    }

    /// Imports files chosen or dropped in Library, selects the first, and reports duplicates and
    /// failures. Files that arrive while an import runs join it.
    func importFiles(_ urls: [URL]) async {
        guard !urls.isEmpty else { return }
        queuedImports += urls
        guard !importing else { return }
        importing = true
        notice = nil
        defer { importing = false }
        var failures: [String] = []
        var reused: [String] = []
        var first: UUID?
        var total = 0
        while !queuedImports.isEmpty {
            let batch = queuedImports
            queuedImports.removeAll()
            total += batch.count
            for url in batch {
                do {
                    let result = try await store.importRecording(from: url)
                    if first == nil { first = result.recording.id }
                    if result.reused { reused.append(result.recording.title) }
                } catch {
                    failures.append("\(url.lastPathComponent) — \(error.localizedDescription)")
                }
            }
        }
        await reload()
        if let first { selectedID = first }
        if !reused.isEmpty {
            let message = if total == 1 {
                "\(reused[0]) is already in your library, so Cantis selected it."
            } else if reused.count == 1 {
                "\(reused[0]) was already in your library and wasn’t added again."
            } else {
                "\(reused.count) files were already in your library and weren’t added again."
            }
            notice = message
            AccessibilityNotification.Announcement(message).post()
        }
        if !failures.isEmpty { errorMessage = failures.joined(separator: "\n") }
    }

    /// Saves a clip chosen in Compose and returns the library's copy, so the draft no longer
    /// depends on the original file. Files the library already holds are returned as they are.
    func keep(_ url: URL) async throws -> URL {
        if store.holds(url) { return url }
        let result = try await store.importRecording(from: url)
        await reload()
        return store.audioURL(result.recording)
    }

    /// The folder holding everything for a recording, readable or not.
    func folder(for id: UUID) -> URL { store.folder(id) }

    /// Removes a recording's folder, including one whose record could not be read.
    func delete(_ id: UUID) async {
        cancelWaveform(id)
        do {
            try await store.deleteRecording(id)
            waveforms[id] = nil
        } catch {
            errorMessage = "Couldn’t delete recording. \(error.localizedDescription)"
        }
        await reload()
    }

    /// Reads the sleeve waveform once per recording, off the main actor, a few at a time.
    func loadWaveform(for recording: LibraryRecording) {
        let id = recording.id
        guard waveforms[id] == nil, waveformReads[id] == nil else { return }
        let audio = store.audioURL(recording), cache = store.waveformCacheURL(recording)
        let token = UUID()
        let task = Task { [weak self, slots = waveformSlots] in
            await slots.acquire()
            defer {
                slots.release()
                if self?.waveformReads[id]?.token == token { self?.waveformReads[id] = nil }
            }
            guard !Task.isCancelled else { return }
            let read = Task.detached(priority: .utility) { try RecordingLibraryStore.waveform(of: audio, cache: cache) }
            let peaks = try? await withTaskCancellationHandler { try await read.value } onCancel: { read.cancel() }
            if let peaks, !Task.isCancelled { self?.waveforms[id] = peaks }
        }
        waveformReads[id] = (token, task)
    }

    /// Stops every sleeve read, for example when Library goes off screen. Rows ask again when shown.
    func cancelWaveforms() {
        for id in waveformReads.keys { cancelWaveform(id) }
    }

    private func cancelWaveform(_ id: UUID) {
        waveformReads.removeValue(forKey: id)?.task.cancel()
    }

    /// A fixed number of turns, handed to waiters in order.
    @MainActor private final class Slots {
        private var free: Int
        private var waiting: [CheckedContinuation<Void, Never>] = []

        init(_ count: Int) { free = count }

        func acquire() async {
            if free > 0 {
                free -= 1
            } else {
                await withCheckedContinuation { waiting.append($0) }
            }
        }

        func release() {
            if waiting.isEmpty { free += 1 } else { waiting.removeFirst().resume() }
        }
    }

    /// Recordings whose title and calendar day match another recording's.
    private static func sharingNameAndDay(_ recordings: [LibraryRecording]) -> Set<UUID> {
        let calendar = Calendar.current
        let groups = Dictionary(grouping: recordings) {
            "\($0.title.lowercased())|\(calendar.startOfDay(for: $0.createdAt).timeIntervalSinceReferenceDate)"
        }
        return Set(groups.values.filter { $0.count > 1 }.flatMap { $0.map(\.id) })
    }
}
