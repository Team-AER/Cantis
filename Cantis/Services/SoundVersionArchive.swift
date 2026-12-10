import Foundation

/// A version's adapter file describes itself. Training writes its facts into the safetensors metadata,
/// so a version file found without a manifest entry can be put back on the shelf with its name and
/// loss curve, and an exported file carries its name and note to another Mac.
enum SoundVersionArchive {
    enum Key {
        static let format = SoundAdapter.formatKey
        /// The built-in model the version tunes. Fast files written before this have none.
        static let model = SoundAdapter.modelKey
        static let rank = "rank"
        static let alpha = "alpha"
        static let steps = "steps"
        static let learningRate = "learningRate"
        static let trainingJobID = "trainingJobID"
        static let name = "versionName"
        static let note = "versionNote"
        static let parent = "parentVersionID"
        static let clips = "trainingClips"
        static let finalLoss = "finalLoss"
        static let lossCurve = "lossCurve"
        /// The whole version record, written on export.
        static let record = "cantisVersion"
    }

    /// The format new versions are written in. Fast versions in `SoundAdapter.legacyFormat` still load.
    static let adapterFormat = SoundAdapter.format
    /// Adapters are a few megabytes. Anything far larger isn't one.
    static let maximumFileSize = 256 * 1024 * 1024
    static let fileExtension = "safetensors"

    struct InvalidAdapter: LocalizedError {
        let errorDescription: String?
        init(_ reason: String) { errorDescription = reason }
    }

    /// The header checks Cantis can make without the music model. The renderer checks the base model
    /// identity when the version is used.
    @discardableResult
    static func validate(_ url: URL) throws -> SafetensorsReader {
        let reader: SafetensorsReader
        do { reader = try SafetensorsReader(url: url) }
        catch { throw InvalidAdapter("This file isn’t a Cantis sound version.") }
        guard let format = reader.metadata[Key.format], format == SoundAdapter.format || format == SoundAdapter.legacyFormat else {
            throw InvalidAdapter("This file isn’t a Cantis sound version.")
        }
        guard SoundAdapter.model(in: reader.metadata) != nil else {
            throw InvalidAdapter("This sound version was made for a model Cantis can’t tune.")
        }
        guard reader.metadata[Key.rank].flatMap(Int.init) == SoundTrainingRecipe.rank,
              let alpha = reader.metadata[Key.alpha].flatMap(Float.init), SoundAdapter.isValidAlpha(alpha) else {
            throw InvalidAdapter("This sound version was trained with settings Cantis can’t use.")
        }
        guard !reader.keys.isEmpty,
              reader.keys.allSatisfy({ $0.hasPrefix("decoder.") && (try? reader.dtype(of: $0)) == "F32" }) else {
            throw InvalidAdapter("This sound version contains unexpected data.")
        }
        return reader
    }

    /// Training facts as metadata strings, merged into the adapter when a run saves it.
    static func annotations(name: String, parentID: UUID?, clips: [SoundVersion.TrainingClip]) -> [String: String] {
        var values = [Key.name: name]
        if let parentID { values[Key.parent] = parentID.uuidString }
        if let data = try? JSONEncoder().encode(clips), let text = String(data: data, encoding: .utf8) { values[Key.clips] = text }
        return values
    }

    static func lossAnnotations(_ losses: [Float]) -> [String: String] {
        let summary = SoundVersion.summarize(losses)
        var values: [String: String] = [:]
        if let final = summary.final { values[Key.finalLoss] = String(final) }
        if !summary.curve.isEmpty { values[Key.lossCurve] = summary.curve.map { String(Float($0)) }.joined(separator: ",") }
        return values
    }

    /// Rebuild a version record from an adapter's metadata. `id` and `origin` always come from the
    /// caller, the rank and alpha from the header, and everything else is bounded.
    static func version(from metadata: [String: String], id: UUID, fallbackName: String, createdAt: Date,
                        origin: SoundVersion.Origin) -> SoundVersion {
        let rank = metadata[Key.rank].flatMap(Int.init) ?? SoundTrainingRecipe.rank
        let alpha = metadata[Key.alpha].flatMap(Double.init).flatMap { SoundAdapter.isValidAlpha(Float($0)) ? $0 : nil } ?? Double(SoundTrainingRecipe.alpha)
        let note = metadata[Key.note] ?? ""
        // The header's own model wins over any record, so a relabelled file can't claim another model.
        let model = SoundAdapter.model(in: metadata) ?? .turbo
        if let text = metadata[Key.record], text.utf8.count <= 1_000_000, let data = text.data(using: .utf8),
           let record = try? JSONDecoder.versionArchive.decode(SoundVersion.self, from: data) {
            return SoundVersion(id: id, name: record.name.isEmpty ? fallbackName : record.name, note: record.note.isEmpty ? note : record.note,
                                number: 0, createdAt: record.createdAt,
                                steps: record.steps, learningRate: record.learningRate, rank: rank, alpha: alpha,
                                clips: record.clips, finalLoss: record.finalLoss, lossCurve: record.lossCurve,
                                parentID: nil, origin: origin, model: model).bounded(rank: rank, alpha: alpha)
        }
        let name = metadata[Key.name]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let clips = metadata[Key.clips].flatMap { $0.data(using: .utf8) }
            .flatMap { try? JSONDecoder().decode([SoundVersion.TrainingClip].self, from: $0) } ?? []
        let curve = metadata[Key.lossCurve]?.split(separator: ",").compactMap { Double($0) } ?? []
        return SoundVersion(
            id: id, name: name.isEmpty ? fallbackName : name, note: note, createdAt: createdAt,
            steps: metadata[Key.steps].flatMap(Int.init) ?? 0,
            learningRate: metadata[Key.learningRate].flatMap(Double.init) ?? SoundTrainingRecipe.defaultLearningRate,
            rank: rank, alpha: alpha, clips: clips, finalLoss: metadata[Key.finalLoss].flatMap(Double.init),
            lossCurve: curve, parentID: metadata[Key.parent].flatMap(UUID.init), origin: origin, model: model
        ).bounded(rank: rank, alpha: alpha)
    }

    /// Copy an adapter with extra metadata. Tensor offsets are relative to the end of the header,
    /// so only the header is rewritten and the tensor bytes are copied unchanged.
    static func copy(_ source: URL, to destination: URL, adding metadata: [String: String]) throws {
        try relabeled(source, adding: metadata).write(to: destination, options: .atomic)
    }

    /// The adapter's bytes with `metadata` merged into its header.
    static func relabeled(_ source: URL, adding metadata: [String: String]) throws -> Data {
        let data = try Data(contentsOf: source, options: .alwaysMapped)
        guard data.count >= 8 else { throw InvalidAdapter("This sound version is damaged.") }
        let length = data.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard length <= min(100_000_000, UInt64(data.count - 8)) else { throw InvalidAdapter("This sound version is damaged.") }
        let body = 8 + Int(length)
        guard var header = try JSONSerialization.jsonObject(with: data.subdata(in: 8..<body)) as? [String: Any] else {
            throw InvalidAdapter("This sound version is damaged.")
        }
        var existing = header["__metadata__"] as? [String: String] ?? [:]
        existing.merge(metadata) { _, new in new }
        header["__metadata__"] = existing
        var encoded = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        // Keep the tensor data 8-byte aligned, as safetensors writers do.
        let padding = (8 - encoded.count % 8) % 8
        encoded.append(contentsOf: [UInt8](repeating: 0x20, count: padding))
        var output = Data(capacity: 8 + encoded.count + data.count - body)
        withUnsafeBytes(of: UInt64(encoded.count).littleEndian) { output.append(contentsOf: $0) }
        output.append(encoded)
        output.append(data.subdata(in: body..<data.count))
        return output
    }

    /// An exported version keeps its recordings' captions and count but not their file names, which
    /// can say more about the musician than the sound does.
    static func exportMetadata(for version: SoundVersion) throws -> [String: String] {
        var shared = version
        shared.clips = version.clips.map { .init(id: $0.id, name: "", caption: $0.caption) }
        let record = try JSONEncoder.versionArchive.encode(shared)
        var values = annotations(name: version.name, parentID: nil, clips: shared.clips)
        values[Key.parent] = ""
        values[Key.note] = version.note
        values[Key.record] = String(decoding: record, as: UTF8.self)
        return values
    }

    /// The name and note in the file itself, so a version found without its manifest keeps them.
    static func labelMetadata(for version: SoundVersion) -> [String: String] {
        [Key.name: version.name, Key.note: version.note]
    }

    /// A file name for an exported version: the sound and version names, without path separators.
    static func exportName(sound: String, version: String) -> String {
        let raw = "\(sound) – \(version)"
        let cleaned = raw.map { "/:\\".contains($0) ? "-" : $0 }
        return String(cleaned).trimmingCharacters(in: .whitespacesAndNewlines) + "." + fileExtension
    }
}

extension JSONEncoder {
    static var versionArchive: JSONEncoder {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }
}

extension JSONDecoder {
    static var versionArchive: JSONDecoder {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return decoder
    }
}
