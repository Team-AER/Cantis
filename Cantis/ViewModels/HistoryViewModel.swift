import Foundation
import Observation
import SwiftData

/// Library's two collections: generated takes and recordings the musician brought in.
enum LibraryCollection: String, CaseIterable, Identifiable {
    case takes = "Takes"
    case recordings = "Recordings"
    var id: Self { self }
}

@MainActor
@Observable
final class HistoryViewModel {
    var collection: LibraryCollection = .takes
    var query = ""
    var tracks: [GeneratedTrack] = []
    @ObservationIgnored private let generatedDirectory = FileUtilities.generatedAudioDirectory
    var selectedTrack: GeneratedTrack?
    var errorMessage: String?

    /// Where a take's audio lives, worked out from its stored path without touching the disk, so
    /// rows can offer it on every redraw. Whoever opens the file finds out whether it is there.
    func audioURL(stored path: String) -> URL {
        path.hasPrefix("/") ? URL(fileURLWithPath: path) : generatedDirectory.appending(path: path)
    }

    func refresh(context: ModelContext) {
        let service = HistoryService(context: context)
        do {
            if query.isEmpty {
                tracks = try service.recent(limit: 100)
            } else {
                tracks = try service.search(query: query)
            }
            // The player can keep a track open while the library shows other search results.
            if let selectedTrack, selectedTrack.modelContext == nil || selectedTrack.isDeleted {
                self.selectedTrack = nil
            }
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func toggleFavorite(_ track: GeneratedTrack, context: ModelContext) {
        let service = HistoryService(context: context)
        do {
            try service.setFavorite(track, isFavorite: !track.isFavorite)
            refresh(context: context)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func delete(_ track: GeneratedTrack, context: ModelContext) {
        let service = HistoryService(context: context)
        if selectedTrack?.id == track.id { selectedTrack = nil }
        do {
            try service.delete(track)
            refresh(context: context)
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func deleteAll(context: ModelContext) {
        let service = HistoryService(context: context)
        selectedTrack = nil
        do {
            try service.deleteAll()
            refresh(context: context)
        } catch {
            errorMessage = error.localizedDescription
        }
    }
}
