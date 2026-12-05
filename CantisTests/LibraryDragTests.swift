import AppKit
import UniformTypeIdentifiers
import XCTest
@testable import Cantis

/// A drag out of Library must never move or delete the library's own file.
@MainActor
final class LibraryDragTests: XCTestCase {
    private var folder: URL!

    override func setUpWithError() throws {
        folder = FileManager.default.temporaryDirectory.appending(path: "LibraryDragTests-\(UUID())", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: folder)
    }

    private func libraryFile() throws -> URL {
        let library = folder.appending(path: "Generated", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: library, withIntermediateDirectories: true)
        let file = library.appending(path: "generated-\(UUID().uuidString).m4a")
        try Data((0..<4096).map { UInt8($0 % 251) }).write(to: file)
        return file
    }

    func testOutsideTheAppADragCanOnlyCopy() {
        XCTAssertEqual(LibraryDrag.operationMask(for: .outsideApplication), .copy)
        let inside = LibraryDrag.operationMask(for: .withinApplication)
        XCTAssertTrue(inside.contains(.copy))
        for forbidden: NSDragOperation in [.move, .delete, .link, .private] {
            XCTAssertFalse(LibraryDrag.operationMask(for: .outsideApplication).contains(forbidden))
            XCTAssertFalse(inside.contains(forbidden))
        }
    }

    func testThePasteboardNeverCarriesTheLibraryFileInAPublicType() throws {
        let source = try libraryFile()
        let item = LibraryDragItem(source: source, title: "Warm piano", isRecording: false)
        let pasteboard = NSPasteboard(name: .init("LibraryDragTests-\(UUID())"))
        defer { pasteboard.releaseGlobally() }
        let types = item.writableTypes(for: pasteboard).map(\.rawValue)

        XCTAssertTrue(types.contains(UTType.libraryItem.identifier))
        XCTAssertTrue(types.contains("com.apple.NSFilePromiseItemMetaData"), "Other apps receive a file promise: \(types)")
        XCTAssertFalse(types.contains(UTType.libraryRecording.identifier))
        for publicType in [NSPasteboard.PasteboardType.fileURL, .URL, .string, .init("NSFilenamesPboardType")] {
            XCTAssertFalse(types.contains(publicType.rawValue), "\(publicType.rawValue) would hand out the library file")
        }
        XCTAssertEqual(item.fileType, UTType(filenameExtension: "m4a")?.identifier, "A take promises an M4A, as it is stored")

        // Cantis reads the library file back from its private type.
        let data = try XCTUnwrap(item.pasteboardPropertyList(forType: .init(UTType.libraryItem.identifier)) as? Data)
        XCTAssertEqual(LibraryDrag.libraryURL(from: data)?.standardizedFileURL, source.standardizedFileURL)
    }

    func testARecordingCarriesItsListMarker() throws {
        let item = LibraryDragItem(source: try libraryFile(), title: "Kitchen piano", isRecording: true)
        let types = item.writableTypes(for: NSPasteboard(name: .init("LibraryDragTests-\(UUID())"))).map(\.rawValue)
        XCTAssertTrue(types.contains(UTType.libraryRecording.identifier))
        XCTAssertTrue(types.contains(UTType.libraryItem.identifier))
    }

    func testTheCopyIsNamedAfterTheTake() {
        let source = URL(fileURLWithPath: "/tmp/generated-1234.wav")
        XCTAssertEqual(LibraryDrag.fileName(title: "Warm piano/brushed: snare", source: source), "Warm piano brushed snare.wav")
        XCTAssertEqual(LibraryDrag.fileName(title: "  ..  ", source: source), "Cantis take.wav")
        XCTAssertEqual(LibraryDrag.fileName(title: "Night drive", source: URL(fileURLWithPath: "/tmp/a.m4a")), "Night drive.m4a")
    }

    func testFulfillingThePromiseWritesACopyAndLeavesTheLibraryFileIntact() throws {
        let source = try libraryFile()
        let original = try Data(contentsOf: source)
        let item = LibraryDragItem(source: source, title: "Warm piano, rainy Sunday", isRecording: false)
        let destination = folder.appending(path: "Desktop", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: destination, withIntermediateDirectories: true)
        let name = item.filePromiseProvider(item, fileNameForType: item.fileType)
        XCTAssertEqual(name, "Warm piano, rainy Sunday.m4a")

        for expected in [name, "Warm piano, rainy Sunday 2.m4a"] {
            let written = expectation(description: "promise written")
            item.filePromiseProvider(item, writePromiseTo: destination.appending(path: name)) { error in
                XCTAssertNil(error)
                written.fulfill()
            }
            wait(for: [written], timeout: 5)
            XCTAssertEqual(try Data(contentsOf: destination.appending(path: expected)), original)
        }

        XCTAssertTrue(FileManager.default.fileExists(atPath: source.path))
        XCTAssertEqual(try Data(contentsOf: source), original)
    }
}

/// Cantis's own drop targets read a Library drag as the library file itself.
@MainActor
final class LibraryDropTests: XCTestCase {
    private func provider(for url: URL, recording: Bool) -> NSItemProvider {
        let provider = NSItemProvider()
        provider.registerDataRepresentation(for: .libraryItem) { completion in
            completion(url.dataRepresentation, nil)
            return nil
        }
        if recording {
            provider.registerDataRepresentation(for: .libraryRecording) { completion in
                completion(Data(), nil)
                return nil
            }
        }
        return provider
    }

    func testADroppedLibraryItemResolvesToTheLibraryFile() async {
        let url = URL(fileURLWithPath: "/tmp/Generated/generated-1.wav")
        let delegate = AudioDropDelegate { _, _ in }
        let provider = provider(for: url, recording: false)
        XCTAssertTrue(delegate.accepts(provider))
        let resolved = await AudioDropDelegate.fileURL(from: provider)
        XCTAssertEqual(resolved, url)
    }

    func testDeliveringALibraryItemHandsTheLibraryFileToTheDropTarget() async {
        let url = URL(fileURLWithPath: "/tmp/Generated/generated-2.wav")
        let delivered = expectation(description: "delivered")
        var received: [URL] = []
        let delegate = AudioDropDelegate { urls, _ in
            received = urls
            delivered.fulfill()
        }
        XCTAssertTrue(delegate.deliver([provider(for: url, recording: false)], at: .zero))
        await fulfillment(of: [delivered], timeout: 5)
        XCTAssertEqual(received, [url])
        XCTAssertFalse(AudioDropDelegate(refusesLibraryRecordings: true) { _, _ in }
            .deliver([provider(for: url, recording: true)], at: .zero))
    }

    /// SwiftUI hands a drop target the Library item, which also carries a file promise, as a provider it cannot read,
    /// so drop targets read a Library drag from the pasteboard the drag wrote.
    func testALibraryDragIsReadFromItsPasteboard() async throws {
        let url = URL(fileURLWithPath: "/tmp/Generated/generated-3.wav")
        let pasteboard = NSPasteboard(name: .init("LibraryDropTests-\(UUID())"))
        defer { pasteboard.releaseGlobally() }
        pasteboard.clearContents()
        XCTAssertTrue(pasteboard.writeObjects([LibraryDragItem(source: url, title: "Warm piano", isRecording: true)]))
        let items = LibraryDrag.items(on: pasteboard)
        XCTAssertEqual(items.map(\.url), [url])
        XCTAssertEqual(items.map(\.isRecording), [true])

        XCTAssertEqual(AudioDropDelegate { _, _ in }.libraryFiles(on: pasteboard), [url])
        XCTAssertEqual(AudioDropDelegate(refusesLibraryRecordings: true) { _, _ in }.libraryFiles(on: pasteboard), [])

        let delivered = expectation(description: "delivered")
        var received: [URL] = []
        let delegate = AudioDropDelegate { urls, _ in
            received = urls
            delivered.fulfill()
        }
        XCTAssertTrue(delegate.deliverLibraryDrag(on: pasteboard, at: .zero))
        await fulfillment(of: [delivered], timeout: 5)
        XCTAssertEqual(received, [url])
    }

    func testTheRecordingsListRefusesItsOwnRecordings() {
        let url = URL(fileURLWithPath: "/tmp/Recordings/a/take.wav")
        let list = AudioDropDelegate(refusesLibraryRecordings: true) { _, _ in }
        XCTAssertFalse(list.accepts(provider(for: url, recording: true)))
        XCTAssertTrue(list.accepts(provider(for: url, recording: false)))
    }
}
