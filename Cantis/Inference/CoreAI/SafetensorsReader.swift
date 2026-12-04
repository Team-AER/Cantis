import Foundation

/// Memory-mapped access to little-endian safetensors files. Decoding one entry
/// keeps the full checkpoint out of transient Swift arrays.
struct SafetensorsReader: Sendable {
    struct InvalidTensor: LocalizedError {
        let reason: String
        var errorDescription: String? { reason }
        init(_ reason: String) { self.reason = reason }
    }

    private struct Entry: Decodable, Sendable {
        let shape: [Int]
        let dtype: String
        let data_offsets: [Int]
    }
    let mappedData: Data
    private let body: Int
    private let entries: [String: Entry]
    let metadata: [String: String]
    var keys: Set<String> { Set(entries.keys) }

    init(url: URL) throws {
        let data = try Data(contentsOf: url, options: .alwaysMapped)
        guard data.count >= 8 else { throw InvalidTensor("Invalid safetensors header.") }
        let length = data.withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) }
        guard length <= min(100_000_000, data.count - 8) else { throw InvalidTensor("Invalid safetensors header length.") }
        let body = 8 + Int(length)
        let header = data.subdata(in: 8..<body)
        guard var objects = try JSONSerialization.jsonObject(with: header) as? [String: Any] else {
            throw InvalidTensor("Expected a safetensors index.")
        }
        let rawMetadata = objects.removeValue(forKey: "__metadata__")
        guard rawMetadata == nil || rawMetadata is [String: String] else { throw InvalidTensor("Invalid safetensors metadata.") }
        metadata = rawMetadata as? [String: String] ?? [:]
        let entries = try JSONDecoder().decode([String: Entry].self, from: JSONSerialization.data(withJSONObject: objects))
        for (name, entry) in entries {
            let offsets = entry.data_offsets
            guard offsets.count == 2, offsets[0] >= 0, offsets[0] <= offsets[1], offsets[1] <= data.count - body,
                  entry.shape.allSatisfy({ $0 >= 0 }) else { throw InvalidTensor("Invalid tensor bounds for \(name).") }
        }
        self.entries = entries
        self.mappedData = data
        self.body = body
    }

    func shape(of name: String) throws -> [Int] { try entry(name).shape }
    func dtype(of name: String) throws -> String { try entry(name).dtype }

    private func entry(_ name: String) throws -> Entry {
        guard let entry = entries[name] else { throw InvalidTensor("Missing tensor \(name).") }
        return entry
    }

    func byteRange(of name: String, elementSize: Int) throws -> Range<Int> {
        let entry = try entry(name)
        let range = (body + entry.data_offsets[0])..<(body + entry.data_offsets[1])
        var count = 1
        for dim in entry.shape {
            let (product, overflow) = count.multipliedReportingOverflow(by: dim)
            guard !overflow else { throw InvalidTensor("Tensor shape overflows for \(name).") }
            count = product
        }
        let size = elementSize
        guard size > 0, range.count % size == 0, range.count / size == count else {
            throw InvalidTensor("Tensor length disagrees with shape for \(name).")
        }
        return range
    }

    func withTensorBytes<R>(_ name: String, elementSize: Int, _ read: (UnsafeRawBufferPointer) throws -> R) throws -> R {
        let range = try byteRange(of: name, elementSize: elementSize)
        return try mappedData.withUnsafeBytes { bytes in
            try read(UnsafeRawBufferPointer(rebasing: bytes[range]))
        }
    }

    private func raw<T>(_ name: String, as type: T.Type) throws -> [T] {
        try withTensorBytes(name, elementSize: MemoryLayout<T>.stride) { bytes in
            let count = bytes.count / MemoryLayout<T>.stride
            return Array(unsafeUninitializedCapacity: count) { result, initialized in
                if count > 0 {
                    UnsafeMutableRawBufferPointer(result).copyMemory(from: bytes)
                }
                initialized = count
            }
        }
    }

    func halves(_ name: String) throws -> [Float16] {
        guard try dtype(of: name) == "F16" else { throw InvalidTensor("Expected FP16 data for \(name).") }
        return try raw(name, as: Float16.self)
    }

    func floats(_ name: String) throws -> [Float] {
        switch try dtype(of: name) {
        case "F32": return try raw(name, as: Float.self)
        case "F16": return try halves(name).map(Float.init)
        case "BF16": return try raw(name, as: UInt16.self).map { Float(bitPattern: UInt32($0) << 16) }
        default: throw InvalidTensor("Unsupported floating point tensor type for \(name).")
        }
    }
}
