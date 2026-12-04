import Foundation

/// A version's adapter file describes itself. Training writes its facts into the safetensors metadata,
/// so a version file found without a manifest entry can be put back on the shelf with its name and
/// loss curve, and an exported file carries its name and note to another Mac.
enum SoundVersionArchive {
    enum Key {
        static let format = "format"
        static let rank = "rank"
        static let alpha = "alpha"
        static let steps = "steps"
        static let learningRate = "learningRate"
        static let trainingJobID = "trainingJobID"
        static let name = "versionName"
        static let parent = "parentVersionID"
        static let clips = "trainingClips"
        static let finalLoss = "finalLoss"
        static let lossCurve = "lossCurve"
        /// The whole version record, written on export.
        static let record = "cantisVersion"
    }

    static let adapterFormat = "cantis-turbo-lora-v1"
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
        guard reader.metadata[Key.format] == adapterFormat else {
            throw InvalidAdapter("This file isn’t a Cantis sound version.")
        }
        guard reader.metadata[Key.rank].flatMap(Int.init) == SoundTrainingRecipe.rank,
              let alpha = reader.metadata[Key.alpha].flatMap(Float.init), alpha.isFinite, alpha > 0 else {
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

    /// Rebuild a version record from an adapter's metadata. `id` and `origin` always come from the caller.
    static func version(from metadata: [String: String], id: UUID, fallbackName: String, createdAt: Date,
                        origin: SoundVersion.Origin) -> SoundVersion {
        if let text = metadata[Key.record], let data = text.data(using: .utf8),
           let record = try? JSONDecoder.versionArchive.decode(SoundVersion.self, from: data) {
            return SoundVersion(id: id, name: record.name, note: record.note, number: 0, createdAt: record.createdAt,
                                  steps: record.steps, learningRate: record.learningRate, rank: record.rank, alpha: record.alpha,
                                  clips: record.clips, finalLoss: record.finalLoss, lossCurve: record.lossCurve,
                                  parentID: nil, origin: origin)
        }
        let name = metadata[Key.name]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let clips = metadata[Key.clips].flatMap { $0.data(using: .utf8) }
            .flatMap { try? JSONDecoder().decode([SoundVersion.TrainingClip].self, from: $0) } ?? []
        let curve = metadata[Key.lossCurve]?.split(separator: ",").compactMap { Double($0) }.filter(\.isFinite) ?? []
        return SoundVersion(
            id: id, name: name.isEmpty ? fallbackName : name, createdAt: createdAt,
            steps: metadata[Key.steps].flatMap(Int.init) ?? 0,
            learningRate: metadata[Key.learningRate].flatMap(Double.init) ?? SoundTrainingRecipe.defaultLearningRate,
            rank: metadata[Key.rank].flatMap(Int.init) ?? SoundTrainingRecipe.rank,
            alpha: metadata[Key.alpha].flatMap(Double.init) ?? Double(SoundTrainingRecipe.alpha),
            clips: clips, finalLoss: metadata[Key.finalLoss].flatMap(Double.init).flatMap { $0.isFinite ? $0 : nil },
            lossCurve: curve, parentID: metadata[Key.parent].flatMap(UUID.init), origin: origin
        )
    }

    /// Copy an adapter with extra metadata. Tensor offsets are relative to the end of the header,
    /// so only the header is rewritten and the tensor bytes are copied unchanged.
    static func copy(_ source: URL, to destination: URL, adding metadata: [String: String]) throws {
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
        try output.write(to: destination, options: .atomic)
    }

    static func exportMetadata(for version: SoundVersion) throws -> [String: String] {
        let record = try JSONEncoder.versionArchive.encode(version)
        return [Key.record: String(decoding: record, as: UTF8.self), Key.name: version.name]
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
