import Foundation
import MachO
#if os(macOS)
import Security
#endif

/// Whether this build may use CloudKit, read from its own code signature without touching CloudKit.
///
/// A `swift build` binary, a simulator build made with signing disabled or a build signed without the iCloud
/// capability has no iCloud entitlement, and creating a `CKContainer` there stops the app. Sync asks this first
/// and reports "iCloud isn't available in this build" instead.
enum CloudEntitlement {
    static let servicesKey = "com.apple.developer.icloud-services"
    static let containersKey = "com.apple.developer.icloud-container-identifiers"

    /// True when the running app is entitled to CloudKit in `container`.
    static func hasCloudKit(container: String) -> Bool {
        let entitlements = current()
        let services = entitlements[servicesKey] as? [String] ?? []
        let containers = entitlements[containersKey] as? [String] ?? []
        return services.contains { $0 == "CloudKit" || $0 == "CloudKit-Anonymous" } && containers.contains(container)
    }

    /// The running app's entitlements, or none.
    static func current() -> [String: Any] {
        #if os(macOS)
        guard let task = SecTaskCreateFromSelf(nil) else { return [:] }
        var values: [String: Any] = [:]
        for key in [servicesKey, containersKey] {
            if let value = SecTaskCopyValueForEntitlement(task, key as CFString, nil) { values[key] = value }
        }
        return values
        #elseif targetEnvironment(simulator)
        // Simulator builds carry their entitlements in a section of the main executable, not a code signature.
        guard let header = _dyld_get_image_header(0) else { return [:] }
        var size: UInt = 0
        let data = header.withMemoryRebound(to: mach_header_64.self, capacity: 1) {
            getsectiondata($0, "__TEXT", "__entitlements", &size)
        }
        guard let data, size > 0 else { return [:] }
        return plist(Data(bytes: data, count: Int(size)))
        #else
        guard let executable = Bundle.main.executableURL else { return [:] }
        return (try? signedEntitlements(ofExecutableAt: executable)) ?? [:]
        #endif
    }

    // MARK: Reading a code signature

    private struct Malformed: Error {}

    /// The entitlements in a Mach-O executable's embedded code signature. Reads only the headers and the signature.
    static func signedEntitlements(ofExecutableAt url: URL) throws -> [String: Any] {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        func read(_ offset: UInt64, _ count: Int) throws -> Data {
            try handle.seek(toOffset: offset)
            guard let data = try handle.read(upToCount: count), data.count == count else { throw Malformed() }
            return data
        }
        // A universal binary: pick the slice for this machine's architecture, else the first 64-bit ARM one.
        var slice: UInt64 = 0
        let magic = try read(0, 4).loadBigEndian(UInt32.self, at: 0)
        if magic == 0xCAFE_BABE {
            let count = try read(4, 4).loadBigEndian(UInt32.self, at: 0)
            guard count < 32 else { throw Malformed() }
            let table = try read(8, Int(count) * 20)
            var chosen: UInt64?
            for index in 0..<Int(count) {
                let cpu = table.loadBigEndian(UInt32.self, at: index * 20)
                let offset = UInt64(table.loadBigEndian(UInt32.self, at: index * 20 + 8))
                if cpu == UInt32(bitPattern: CPU_TYPE_ARM64) { chosen = chosen ?? offset }
            }
            guard let chosen else { throw Malformed() }
            slice = chosen
        }
        let header = try read(slice, 32)
        guard header.loadLittleEndian(UInt32.self, at: 0) == MH_MAGIC_64 else { throw Malformed() }
        let commands = header.loadLittleEndian(UInt32.self, at: 16)
        let commandBytes = header.loadLittleEndian(UInt32.self, at: 20)
        guard commands < 4_096, commandBytes < 4 * 1024 * 1024 else { throw Malformed() }
        let table = try read(slice + 32, Int(commandBytes))
        var cursor = 0
        for _ in 0..<commands {
            guard cursor + 8 <= table.count else { throw Malformed() }
            let command = table.loadLittleEndian(UInt32.self, at: cursor)
            let size = Int(table.loadLittleEndian(UInt32.self, at: cursor + 4))
            guard size >= 8 else { throw Malformed() }
            if command == UInt32(LC_CODE_SIGNATURE), cursor + 16 <= table.count {
                let offset = UInt64(table.loadLittleEndian(UInt32.self, at: cursor + 8))
                let length = Int(table.loadLittleEndian(UInt32.self, at: cursor + 12))
                guard length < 64 * 1024 * 1024 else { throw Malformed() }
                return try entitlements(inSignature: read(slice + offset, length))
            }
            cursor += size
        }
        return [:]
    }

    /// The XML entitlements blob of a code signature super-blob.
    static func entitlements(inSignature blob: Data) throws -> [String: Any] {
        guard blob.count >= 12, blob.loadBigEndian(UInt32.self, at: 0) == 0xFADE_0CC0 else { throw Malformed() }
        let count = Int(blob.loadBigEndian(UInt32.self, at: 8))
        guard 12 + count * 8 <= blob.count else { throw Malformed() }
        for index in 0..<count {
            let type = blob.loadBigEndian(UInt32.self, at: 12 + index * 8)
            let offset = Int(blob.loadBigEndian(UInt32.self, at: 16 + index * 8))
            // Slot 5 holds the entitlements as an XML property list.
            guard type == 5, offset + 8 <= blob.count,
                  blob.loadBigEndian(UInt32.self, at: offset) == 0xFADE_7171 else { continue }
            let length = Int(blob.loadBigEndian(UInt32.self, at: offset + 4))
            guard length >= 8, offset + length <= blob.count else { throw Malformed() }
            return plist(blob.subdata(in: (blob.startIndex + offset + 8)..<(blob.startIndex + offset + length)))
        }
        return [:]
    }

    private static func plist(_ data: Data) -> [String: Any] {
        (try? PropertyListSerialization.propertyList(from: data, format: nil)) as? [String: Any] ?? [:]
    }
}

private extension Data {
    func loadBigEndian<T: FixedWidthInteger>(_: T.Type, at offset: Int) -> T {
        T(bigEndian: rawLoad(T.self, at: offset))
    }

    func loadLittleEndian<T: FixedWidthInteger>(_: T.Type, at offset: Int) -> T {
        T(littleEndian: rawLoad(T.self, at: offset))
    }

    func rawLoad<T: FixedWidthInteger>(_: T.Type, at offset: Int) -> T {
        withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: T.self) }
    }
}
