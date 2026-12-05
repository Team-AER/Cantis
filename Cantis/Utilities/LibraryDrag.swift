import AppKit
import SwiftUI
import UniformTypeIdentifiers

extension UTType {
    /// A take or recording dragged out of Library, as the app's own drop targets read it: the library file's URL.
    /// Only Cantis reads this type, so no other app is ever handed the library's file.
    static let libraryItem = UTType(exportedAs: "app.aer.cantis.library-item")
}

/// A take or recording on its way out of Library.
///
/// Library's files must never be moved or deleted by a drag, so the drag is built to make that impossible twice
/// over. Outside Cantis the only operation it allows is copy, which Finder honours even for a ⌘-drag, and which the
/// Trash refuses, since the Trash only accepts move or delete. And the pasteboard never carries the library file's
/// URL in a public type: other apps receive a file promise, which writes a fresh copy named after the take, while
/// Cantis's own drop targets read the library file's URL from a private type, so nothing is duplicated inside the
/// app.
enum LibraryDrag {
    /// What the drag allows: copy outside Cantis, copy or generic within it. Never move or delete.
    static func operationMask(for context: NSDraggingContext) -> NSDragOperation {
        switch context {
        case .withinApplication: [.copy, .generic]
        case .outsideApplication: .copy
        @unknown default: .copy
        }
    }

    /// The name the copy takes in Finder: the take's title and the file's own extension.
    static func fileName(title: String, source: URL) -> String {
        let forbidden = CharacterSet.controlCharacters.union(CharacterSet(charactersIn: "/:"))
        let words = title.components(separatedBy: forbidden).joined(separator: " ")
            .split(whereSeparator: \.isWhitespace).joined(separator: " ")
        var name = ""
        for character in words {
            guard name.utf8.count + String(character).utf8.count <= 120 else { break }
            name.append(character)
        }
        name = name.trimmingCharacters(in: CharacterSet(charactersIn: ". "))
        if name.isEmpty { name = "Cantis take" }
        let ext = source.pathExtension
        return ext.isEmpty ? name : name + "." + ext
    }

    /// Reads the library file's URL from a dragged item, if it came from Library.
    static func libraryURL(from data: Data) -> URL? {
        guard let url = URL(dataRepresentation: data, relativeTo: nil), url.isFileURL else { return nil }
        return url
    }

    /// The takes and recordings a pasteboard holds from Library, one per pasteboard item that carries the private type.
    static func items(on pasteboard: NSPasteboard) -> [(url: URL, isRecording: Bool)] {
        let library = NSPasteboard.PasteboardType(UTType.libraryItem.identifier)
        let recording = NSPasteboard.PasteboardType(UTType.libraryRecording.identifier)
        return (pasteboard.pasteboardItems ?? []).compactMap { item in
            guard let url = item.data(forType: library).flatMap(libraryURL(from:)) else { return nil }
            return (url, item.types.contains(recording))
        }
    }
}

/// The pasteboard item for one Library drag: a file promise for other apps, plus private types for Cantis.
/// Its own properties never change after it is made, and AppKit writes the promise on `writer`, so it is safe to
/// hand between threads.
final class LibraryDragItem: NSFilePromiseProvider, NSFilePromiseProviderDelegate, @unchecked Sendable {
    let source: URL
    let title: String
    /// Recordings carry the marker their own list recognises, so dropping one back on the list does nothing.
    let isRecording: Bool

    private static let writer: OperationQueue = {
        let queue = OperationQueue()
        queue.qualityOfService = .userInitiated
        queue.name = "Library drag copies"
        return queue
    }()

    init(source: URL, title: String, isRecording: Bool) {
        self.source = source
        self.title = title
        self.isRecording = isRecording
        super.init()
        fileType = (UTType(filenameExtension: source.pathExtension) ?? .audio).identifier
        // The provider holds its delegate weakly; as its own delegate it lives exactly as long as the drag.
        delegate = self
    }

    /// The private types Cantis's drop targets read.
    var privateTypes: [NSPasteboard.PasteboardType] {
        var types = [NSPasteboard.PasteboardType(UTType.libraryItem.identifier)]
        if isRecording { types.append(NSPasteboard.PasteboardType(UTType.libraryRecording.identifier)) }
        return types
    }

    override func writableTypes(for pasteboard: NSPasteboard) -> [NSPasteboard.PasteboardType] {
        super.writableTypes(for: pasteboard) + privateTypes
    }

    override func writingOptions(forType type: NSPasteboard.PasteboardType, pasteboard: NSPasteboard) -> NSPasteboard.WritingOptions {
        privateTypes.contains(type) ? [] : super.writingOptions(forType: type, pasteboard: pasteboard)
    }

    override func pasteboardPropertyList(forType type: NSPasteboard.PasteboardType) -> Any? {
        switch type.rawValue {
        case UTType.libraryItem.identifier: source.dataRepresentation
        case UTType.libraryRecording.identifier: Data()
        default: super.pasteboardPropertyList(forType: type)
        }
    }

    // MARK: NSFilePromiseProviderDelegate

    func filePromiseProvider(_ provider: NSFilePromiseProvider, fileNameForType fileType: String) -> String {
        LibraryDrag.fileName(title: title, source: source)
    }

    func operationQueue(for provider: NSFilePromiseProvider) -> OperationQueue { Self.writer }

    /// Writes a copy of the library file. The library's own file is only ever read.
    func filePromiseProvider(_ provider: NSFilePromiseProvider, writePromiseTo url: URL,
                             completionHandler: @escaping (Error?) -> Void) {
        do {
            try Self.writeCopy(of: source, to: url)
            completionHandler(nil)
        } catch {
            completionHandler(error)
        }
    }

    /// Copies `source` to `destination`, or beside it with a number if a file of that name is already there.
    @discardableResult
    static func writeCopy(of source: URL, to destination: URL) throws -> URL {
        let manager = FileManager.default
        let folder = destination.deletingLastPathComponent()
        let stem = destination.deletingPathExtension().lastPathComponent
        let ext = destination.pathExtension
        var target = destination
        var number = 2
        while manager.fileExists(atPath: target.path) {
            let name = "\(stem) \(number)"
            target = folder.appending(path: ext.isEmpty ? name : name + "." + ext)
            number += 1
        }
        try manager.copyItem(at: source, to: target)
        return target
    }
}

/// Starts an AppKit drag of a Library item once the pointer moves past the drag threshold, leaving clicks, double
/// clicks, hover and the context menu to SwiftUI.
@MainActor private final class LibraryDragSource: NSObject, NSDraggingSource {
    weak var view: NSView?
    var dragging = false

    func begin(_ item: LibraryDragItem, preview: NSImage) {
        guard !dragging, let view, let event = NSApp.currentEvent,
              event.type == .leftMouseDragged || event.type == .leftMouseDown else { return }
        dragging = true
        let draggingItem = NSDraggingItem(pasteboardWriter: item)
        let point = view.convert(event.locationInWindow, from: nil)
        let size = preview.size
        draggingItem.setDraggingFrame(NSRect(x: point.x - size.width / 2, y: point.y - size.height / 2,
                                             width: size.width, height: size.height), contents: preview)
        let session = view.beginDraggingSession(with: [draggingItem], event: event, source: self)
        session.animatesToStartingPositionsOnCancelOrFail = true
    }

    func draggingSession(_ session: NSDraggingSession, sourceOperationMaskFor context: NSDraggingContext) -> NSDragOperation {
        LibraryDrag.operationMask(for: context)
    }

    func draggingSession(_ session: NSDraggingSession, endedAt screenPoint: NSPoint, operation: NSDragOperation) {
        dragging = false
        #if DEBUG
        DemoMouse.dragEnded(at: screenPoint, operation: operation)
        #endif
    }

    #if DEBUG
    // The mouse driver's evidence that a real gesture opened a real session.
    func draggingSession(_ session: NSDraggingSession, willBeginAt screenPoint: NSPoint) {
        DemoMouse.dragBegan(at: screenPoint, types: session.draggingPasteboard.types ?? [],
                            outsideMask: draggingSession(session, sourceOperationMaskFor: .outsideApplication))
    }

    func draggingSession(_ session: NSDraggingSession, movedTo screenPoint: NSPoint) {
        DemoMouse.dragMoved()
    }
    #endif
}

/// An empty view the drag starts from. It takes no clicks, so the cell above it keeps all of its own behaviour.
private struct LibraryDragAnchor: NSViewRepresentable {
    let source: LibraryDragSource

    func makeNSView(context: Context) -> NSView {
        let view = PassthroughView()
        source.view = view
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        source.view = view
    }

    private final class PassthroughView: NSView {
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }
}

private struct LibraryDragModifier<Preview: View>: ViewModifier {
    let source: URL
    let title: String
    let isRecording: Bool
    let preview: Preview

    @State private var dragSource = LibraryDragSource()
    @Environment(\.displayScale) private var displayScale

    func body(content: Content) -> some View {
        content
            .background(LibraryDragAnchor(source: dragSource))
            .simultaneousGesture(
                DragGesture(minimumDistance: 4)
                    .onChanged { _ in startDrag() }
                    .onEnded { _ in dragSource.dragging = false }
            )
    }

    @MainActor private func startDrag() {
        guard !dragSource.dragging else { return }
        let renderer = ImageRenderer(content: preview)
        renderer.scale = displayScale
        let image = renderer.nsImage ?? NSImage(size: NSSize(width: 64, height: 64))
        dragSource.begin(LibraryDragItem(source: source, title: title, isRecording: isRecording), preview: image)
    }
}

extension View {
    /// Lets a Library take or recording be dragged to Mix, Compose or Finder. Outside Cantis it can only be copied.
    @ViewBuilder func libraryDraggable<Preview: View>(
        _ source: URL, title: String, isRecording: Bool = false, enabled: Bool, @ViewBuilder preview: () -> Preview
    ) -> some View {
        if enabled {
            modifier(LibraryDragModifier(source: source, title: title, isRecording: isRecording, preview: preview()))
        } else {
            self
        }
    }
}
