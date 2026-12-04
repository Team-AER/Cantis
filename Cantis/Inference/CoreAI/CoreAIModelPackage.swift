#if canImport(CoreAI)
import CoreAI
import CryptoKit
import Foundation

@available(macOS 27.0, *)
enum CoreAIModelPackage {
    static func weightsDigest(at url: URL) async throws -> String {
        try await Task.detached(priority: .utility) {
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            var hash = SHA256()
            while try autoreleasepool(invoking: { () throws -> Bool in
                guard let data = try file.read(upToCount: 4 * 1024 * 1024), !data.isEmpty else { return false }
                hash.update(data: data)
                return true
            }) {}
            return hash.finalize().map { String(format: "%02x", $0) }.joined()
        }.value
    }

    /// Append a time slice of a validated [1, time, channels] output. Core AI
    /// can return strided tensors; only take the linear path for contiguous storage.
    static func append<Scalar: BitwiseCopyable>(_ array: NDArray, time: Range<Int>, channels: Int, to result: inout [Scalar]) {
        let view = array.view(as: Scalar.self)
        if let contiguous = view.contiguousElements {
            contiguous.withUnsafeBufferPointer { result.append(contentsOf: $0[(time.lowerBound * channels)..<(time.upperBound * channels)]) }
        } else {
            for frame in time {
                for channel in 0..<channels { result.append(view[scalarAt: [0, frame, channel]]) }
            }
        }
    }
}
#endif
