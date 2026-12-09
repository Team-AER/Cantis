import CoreGraphics
import Foundation
import SwiftData

@MainActor
final class HistoryService {
    private let context: ModelContext

    init(context: ModelContext) {
        self.context = context
    }

    func insert(_ track: GeneratedTrack) throws {
        context.insert(track)
        try context.save()
    }

    func recent(limit: Int = 25) throws -> [GeneratedTrack] {
        var descriptor = FetchDescriptor<GeneratedTrack>(
            sortBy: [SortDescriptor(\GeneratedTrack.createdAt, order: .reverse)]
        )
        descriptor.fetchLimit = limit
        return try context.fetch(descriptor)
    }

    func search(query: String) throws -> [GeneratedTrack] {
        let descriptor = FetchDescriptor<GeneratedTrack>(
            predicate: #Predicate { track in
                track.title.localizedStandardContains(query)
                || track.prompt.localizedStandardContains(query)
            },
            sortBy: [SortDescriptor(\GeneratedTrack.createdAt, order: .reverse)]
        )
        return try context.fetch(descriptor)
    }

    /// The takes made from library recording `id`, newest first.
    func takes(fromRecording id: UUID) throws -> [GeneratedTrack] {
        let target: UUID? = id
        let descriptor = FetchDescriptor<GeneratedTrack>(
            predicate: #Predicate { $0.sourceRecordingID == target },
            sortBy: [SortDescriptor(\GeneratedTrack.createdAt, order: .reverse)]
        )
        return try context.fetch(descriptor)
    }

    /// How many takes each recording has, for "2 takes" under a recording.
    func takeCounts() throws -> [UUID: Int] {
        let descriptor = FetchDescriptor<GeneratedTrack>(predicate: #Predicate { $0.sourceRecordingID != nil })
        return try context.fetch(descriptor).reduce(into: [:]) { counts, take in
            if let id = take.sourceRecordingID { counts[id, default: 0] += 1 }
        }
    }

    /// The take whose audio lives at `url`, if there is one.
    func track(forAudioAt url: URL) -> GeneratedTrack? {
        let generated = FileUtilities.generatedAudioDirectory.standardizedFileURL.path + "/"
        let absolute = url.standardizedFileURL.path
        // Takes in the generated folder store their name there; older takes and renders kept
        // elsewhere store the full path.
        let relative: String? = absolute.hasPrefix(generated) ? String(absolute.dropFirst(generated.count)) : absolute
        let legacy: String? = absolute
        var descriptor = FetchDescriptor<GeneratedTrack>(predicate: #Predicate {
            $0.audioFilePath == relative || $0.audioFilePath == legacy
        })
        descriptor.fetchLimit = 1
        return try? context.fetch(descriptor).first
    }

    func setFavorite(_ track: GeneratedTrack, isFavorite: Bool) throws {
        track.isFavorite = isFavorite
        try context.save()
    }

    func delete(_ track: GeneratedTrack) throws {
        if let path = track.audioFilePath,
           let url = FileUtilities.resolveAudioPath(path) {
            try? FileManager.default.removeItem(at: url)
        }
        TakeCoverFile.remove(track.coverURL)
        context.delete(track)
        try context.save()
    }

    /// Saves `image` as the take's cover, beside its audio, replacing any earlier cover.
    func setCover(_ image: CGImage, for track: GeneratedTrack) throws {
        guard let data = TakeCoverFile.encoded(image) else { throw CocoaError(.fileWriteUnknown) }
        try setCover(data, for: track)
    }

    /// Saves an encoded cover's bytes as the take's cover, unchanged, replacing any earlier cover.
    func setCover(_ data: Data, for track: GeneratedTrack) throws {
        guard let audioPath = track.audioFilePath, let audio = FileUtilities.resolveAudioPath(audioPath) else {
            throw CocoaError(.fileNoSuchFile)
        }
        let previous = track.coverURL
        let cover = try TakeCoverFile.write(data, in: audio.deletingLastPathComponent(),
                                            besideAudioNamed: audio.lastPathComponent)
        track.coverFilePath = TakeCoverFile.storedPath(forCoverNamed: cover.lastPathComponent, besideStoredAudioPath: audioPath)
        do {
            try context.save()
        } catch {
            track.coverFilePath = previous.map { TakeCoverFile.storedPath(forCoverNamed: $0.lastPathComponent, besideStoredAudioPath: audioPath) }
            TakeCoverFile.remove(cover)
            throw error
        }
        // The old file goes only once the take points at the new one.
        TakeCoverFile.remove(previous)
    }

    /// Returns the take to its procedural print.
    func removeCover(from track: GeneratedTrack) throws {
        let previous = track.coverURL
        track.coverFilePath = nil
        try context.save()
        TakeCoverFile.remove(previous)
    }

    func deleteAll() throws {
        let tracks = try context.fetch(FetchDescriptor<GeneratedTrack>())
        for track in tracks {
            if let path = track.audioFilePath,
               let url = FileUtilities.resolveAudioPath(path) {
                try? FileManager.default.removeItem(at: url)
            }
            TakeCoverFile.remove(track.coverURL)
            context.delete(track)
        }
        try context.save()
    }

    /// Removes audio and cover files in the Generated directory that are not referenced
    /// by any GeneratedTrack row. Safe to call on every launch.
    /// The SwiftData fetch runs on the caller's actor; filesystem I/O is
    /// offloaded to a background task so the main thread is not blocked.
    func reconcileOrphans() async throws {
        try await reconcileOrphans(in: FileUtilities.generatedAudioDirectory)
    }

    /// `reconcileOrphans()` for a given folder, so tests never sweep the musician's Generated folder.
    func reconcileOrphans(in dir: URL) async throws {
        let orphans = try await orphans(in: dir)
        await Task.detached(priority: .background) { StorageMeter.remove(orphans) }.value
    }

    /// Files in `dir` that no take refers to: audio and covers left by a take deleted while its file was open, or by
    /// a write that stopped partway. Files written in the minute before the search began, or since (a take saved but
    /// not yet in the library, a cover saved meanwhile), are never listed. The SwiftData fetch runs on the caller's
    /// actor; the walk runs in the background.
    func orphans(in dir: URL) async throws -> [StorageLeftover] {
        let started = Date.now
        let allTracks = try context.fetch(FetchDescriptor<GeneratedTrack>())
        // Use resolvingSymlinksInPath() so that /var/folders and
        // /private/var/folders resolve to the same canonical path.
        let referencedPaths = Set(allTracks.flatMap { [$0.audioFilePath, $0.coverFilePath].compactMap(\.self) }.map {
            ($0.hasPrefix("/") ? URL(fileURLWithPath: $0) : dir.appendingPathComponent($0))
                .resolvingSymlinksInPath().path
        })

        return await Task.detached(priority: .utility) {
            let keys: [URLResourceKey] = [.isRegularFileKey, .contentModificationDateKey]
            guard let enumerator = FileManager.default.enumerator(at: dir, includingPropertiesForKeys: keys) else { return [] }
            var found: [StorageLeftover] = []
            // Use nextObject() — DirectoryEnumerator.makeIterator() is unavailable
            // in async contexts (Swift 6 concurrency restriction on NSEnumerator).
            while let fileURL = enumerator.nextObject() as? URL {
                let values = try? fileURL.resourceValues(forKeys: Set(keys))
                guard values?.isRegularFile == true else { continue }
                if let modified = values?.contentModificationDate, modified >= started.addingTimeInterval(-60) { continue }
                guard !referencedPaths.contains(fileURL.resolvingSymlinksInPath().path) else { continue }
                let name = fileURL.lastPathComponent
                let reason = name.hasPrefix(".") ? "Unfinished save"
                    : TakeCoverFile.isCover(named: name) ? "Cover of a deleted take" : "Audio of a deleted take"
                found.append(StorageLeftover(url: fileURL, bytes: StorageMeter.allocatedSize(of: fileURL), reason: reason))
            }
            return found
        }.value
    }
}
