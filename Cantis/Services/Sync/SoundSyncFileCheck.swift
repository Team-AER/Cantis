import Foundation

/// Checks a file downloaded from iCloud before the library takes it. It is someone else's data: sizes are bounded,
/// the bytes must hash to what the record (or, for a recording, the clip's own checksum) says, a version must be a
/// valid adapter for the model its record names and a recording must decode.
enum SoundSyncFileCheck {
    struct Rejected: LocalizedError, Equatable {
        let errorDescription: String?
        init(_ reason: String) { errorDescription = reason }
    }

    /// What the local manifest expects of the file.
    enum Expectation: Sendable {
        /// A version made for `model`: the version's model name exactly as saved (`SoundVersion.modelName`).
        case version(model: String)
        case clip(checksum: String, duration: TimeInterval)
    }

    /// The checked file, still in its staging folder.
    static func check(_ record: SoundSyncRecord, expecting expectation: Expectation) throws -> URL {
        guard let url = record.asset else { throw Rejected("The file didn’t arrive.") }
        let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
        guard values.isRegularFile == true, values.isSymbolicLink != true, let size = values.fileSize.map(Int64.init) else {
            throw Rejected("The file from iCloud isn’t a plain file.")
        }
        if let declared = SoundSyncPayload.fileSize(of: record), declared != size {
            throw Rejected("The file from iCloud is incomplete.")
        }
        switch expectation {
        case .version(let model):
            guard size <= Int64(SoundVersionArchive.maximumFileSize) else { throw Rejected("The version from iCloud is far larger than a sound version.") }
            guard let expected = record[.sha256]?.string, try SoundLibraryStore.sha256(of: url) == expected.lowercased() else {
                throw Rejected("The version from iCloud didn’t match its checksum.")
            }
            let metadata: [String: String]
            if DiTVariant(rawValue: model).map(SoundAdapter.canTune) == true {
                do { metadata = try SoundVersionArchive.validate(url).metadata }
                catch { throw Rejected(error.localizedDescription) }
                guard SoundAdapter.model(in: metadata)?.rawValue == model else {
                    throw Rejected("The version from iCloud was made for a different model than it says.")
                }
            } else {
                // Made for a model this build doesn't know: it can't be checked as an adapter, only kept as it is for
                // a build that knows it. It must still be a Cantis version that names the same model.
                do { metadata = try SafetensorsReader(url: url).metadata }
                catch { throw Rejected("The version from iCloud isn’t a Cantis sound version.") }
                guard metadata[SoundAdapter.formatKey] == SoundAdapter.format, metadata[SoundAdapter.modelKey] == model else {
                    throw Rejected("The version from iCloud was made for a different model than it says.")
                }
            }
        case .clip(let checksum, let duration):
            guard size <= SoundSyncPayload.maximumClipBytes else { throw Rejected("The recording from iCloud is too large.") }
            guard try SoundLibraryStore.sha256(of: url) == checksum.lowercased() else {
                throw Rejected("The recording from iCloud didn’t match its checksum.")
            }
            let decoded: TimeInterval
            do { decoded = try SoundLibraryStore.audioDuration(of: url) }
            catch { throw Rejected("The recording from iCloud couldn’t be read as audio.") }
            guard abs(decoded - duration) <= max(0.5, duration * 0.02) else {
                throw Rejected("The recording from iCloud isn’t the length its clip says.")
            }
        }
        return url
    }
}
