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
    private(set) var issues: [String] = []
    private(set) var importing = false
    private(set) var waveforms: [UUID: [Float]] = [:]
    var selectedID: UUID?
    /// A short confirmation, such as a file that was already in the library.
    var notice: String?
    var errorMessage: String?

    private let log = AppLogger.shared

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
        if let selectedID, !recordings.contains(where: { $0.id == selectedID }) { self.selectedID = nil }
    }

    /// Imports files chosen or dropped in Library, selects the first, and reports duplicates and failures.
    func importFiles(_ urls: [URL]) async {
        guard !urls.isEmpty, !importing else { return }
        importing = true
        notice = nil
        defer { importing = false }
        var failures: [String] = []
        var reused: [String] = []
        var first: UUID?
        for url in urls {
            do {
                let result = try await store.importRecording(from: url)
                if first == nil { first = result.recording.id }
                if result.reused { reused.append(result.recording.title) }
            } catch {
                failures.append("\(url.lastPathComponent) — \(error.localizedDescription)")
            }
        }
        await reload()
        if let first { selectedID = first }
        if !reused.isEmpty {
            let message = if urls.count == 1 {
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
    func keep(_ url: URL) async -> URL? {
        if store.holds(url) { return url }
        do {
            let result = try await store.importRecording(from: url)
            await reload()
            return store.audioURL(result.recording)
        } catch {
            log.warning("Couldn’t save \(url.lastPathComponent) to recordings: \(error.localizedDescription)", category: .app)
            return nil
        }
    }

    func delete(_ recording: LibraryRecording) async {
        do {
            try await store.deleteRecording(recording.id)
            waveforms[recording.id] = nil
        } catch {
            errorMessage = "Couldn’t delete recording. \(error.localizedDescription)"
        }
        await reload()
    }

    /// Reads the sleeve waveform once per recording, off the main actor.
    func loadWaveform(for recording: LibraryRecording) async {
        guard waveforms[recording.id] == nil else { return }
        let audio = store.audioURL(recording), cache = store.waveformCacheURL(recording)
        let peaks = await Task.detached(priority: .utility) {
            RecordingLibraryStore.waveform(of: audio, cache: cache)
        }.value
        waveforms[recording.id] = peaks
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
