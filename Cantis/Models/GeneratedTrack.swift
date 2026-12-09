import Foundation
import SwiftData

@Model
final class GeneratedTrack {
    @Attribute(.unique) var id: UUID
    var title: String
    var prompt: String
    var lyrics: String
    var tags: [String]
    var duration: TimeInterval
    var variance: Double
    var seed: Int?
    // Unique per-job identifier from the inference server; prevents duplicate
    // persists if the poll loop fires more than once on the completed status.
    @Attribute(.unique) var generationID: String
    var audioFilePath: String?
    /// The take's album cover, an image (HEIC, or JPEG where the system can't encode HEIC) beside its audio, stored like `audioFilePath`: relative to the Generated folder,
    /// or absolute for a take kept elsewhere. Nil shows the procedural print. Added after the first release; being
    /// optional, existing stores pick it up with SwiftData's automatic lightweight migration.
    var coverFilePath: String?
    /// The stored audio's file extension: `m4a` for AAC and Apple Lossless, `wav` for uncompressed takes.
    var format: String
    /// The library recording (`LibraryRecording.id`) the take was made from, when its source clip came from one, as a
    /// take reimagined in Record. Optional, so existing stores pick it up with SwiftData's lightweight migration.
    var sourceRecordingID: UUID?
    var soundID: UUID?
    var soundName: String?
    var soundVersionID: UUID?
    var soundVersionName: String?
    var isFavorite: Bool
    var createdAt: Date

    init(
        id: UUID = UUID(),
        title: String,
        prompt: String,
        lyrics: String,
        tags: [String],
        duration: TimeInterval,
        variance: Double,
        seed: Int?,
        generationID: String,
        audioFilePath: String? = nil,
        format: String = "m4a",
        isFavorite: Bool = false,
        createdAt: Date = .now
    ) {
        self.id = id
        self.title = title
        self.prompt = prompt
        self.lyrics = lyrics
        self.tags = tags
        self.duration = duration
        self.variance = variance
        self.seed = seed
        self.generationID = generationID
        self.audioFilePath = audioFilePath
        self.coverFilePath = nil
        self.format = format
        self.isFavorite = isFavorite
        self.createdAt = createdAt
    }
}

extension GeneratedTrack: TakeCoverHolding {
    /// The cover file, if the take has one, it is still on disk and it sits in the take's audio folder. A stored path
    /// that climbs out (`..`) or points anywhere else is ignored, so a damaged store can't show, export or delete
    /// another file.
    var coverURL: URL? {
        guard let coverFilePath, let audioFilePath, !coverFilePath.split(separator: "/").contains(".."),
              let cover = FileUtilities.resolveAudioPath(coverFilePath),
              TakeCoverFile.isCover(named: cover.lastPathComponent) else { return nil }
        let audio = audioFilePath.hasPrefix("/") ? URL(fileURLWithPath: audioFilePath)
            : FileUtilities.generatedAudioDirectory.appendingPathComponent(audioFilePath)
        let folder = audio.deletingLastPathComponent().standardizedFileURL.path
        return cover.deletingLastPathComponent().standardizedFileURL.path == folder ? cover : nil
    }
}
