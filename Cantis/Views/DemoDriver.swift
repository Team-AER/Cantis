#if DEBUG
import AppKit
import SwiftData
import SwiftUI
import UniformTypeIdentifiers

/// Debug-only launch arguments that put the studio into a state to look at or capture, without touching the window.
/// Always pair them with `--ui-layout-audit`, which keeps every store in temporary folders.
///
/// - `--ui-demo-render`: renders come from `DemoRender`, about eight seconds each, instead of the music model.
/// - `--ui-demo-autorender`: writes a brief and starts a demo render two seconds after launch.
/// - `--ui-demo-renders <n>`: presses n takes one after another (with `--ui-demo-autorender`).
/// - `--ui-demo-autocancel`: cancels the first render partway through.
/// - `--ui-demo-library`: opens Library before the renders, so takes land on its shelf.
/// - `--ui-demo-page <compose|sounds|library|recordings|mix>`: opens a page after any renders.
/// - `--ui-demo-recordings`: imports three demo recordings into Library.
/// - `--ui-demo-settings <general|models|advanced>`: opens the Settings window on that pane.
/// - `--ui-demo-window-width <points>`: resizes the studio window, for narrow layouts.
/// - `--ui-demo-sounds`: a seeded Sounds page (see `DemoSounds`).
/// - `--ui-demo-drag-check`: builds a Library drag for a demo take, checks it can only copy outside the app and never
///   carries the library file in a public type, fulfils its file promise and checks the library file is untouched.
///   Prints one `LIBRARY DRAG CHECK: PASS` or `FAIL` line to standard output.
enum DemoDriver {
    private static let arguments = ProcessInfo.processInfo.arguments

    private static func value(after flag: String) -> String? {
        guard let index = arguments.firstIndex(of: flag), index + 1 < arguments.count else { return nil }
        return arguments[index + 1]
    }

    private static func has(_ flag: String) -> Bool { arguments.contains(flag) }

    private static let briefs = [
        ("synthwave track with pulsing bass arpeggios and gated snare", ["electronic", "synth", "driving"]),
        ("warm piano, brushed snare, rainy Sunday", ["lofi", "jazz"]),
        ("slow strings rising over a low choir", ["cinematic", "orchestral"]),
        ("dusty breakbeat with a muted trumpet", ["jazz", "intimate"]),
        ("glassy arpeggios over a slow tape-warped pad", ["ambient"]),
    ]

    private static let recordingNames = ["Rehearsal room, take 2", "Kitchen piano sketch", "Late room hum"]

    @MainActor
    static func drive(draft: GenerationViewModel, sidebar: SidebarViewModel, history: HistoryViewModel,
                      recordings: RecordingLibraryViewModel, context: ModelContext, openSettings: OpenSettingsAction) async {
        guard CantisApp.isLayoutAudit || CantisApp.usesTemporaryStorage else { return }
        if has("--ui-demo-drag-check") { checkLibraryDrag() }
        if let width = value(after: "--ui-demo-window-width").flatMap(Double.init) { resizeStudio(to: width) }
        if has("--ui-demo-recordings") { await importRecordings(into: recordings) }
        if let pane = value(after: "--ui-demo-settings") {
            // The argument domain is never saved, so the musician's chosen pane is left alone.
            var domain = UserDefaults.standard.volatileDomain(forName: UserDefaults.argumentDomain)
            domain[SettingsPane.storageKey] = pane
            UserDefaults.standard.setVolatileDomain(domain, forName: UserDefaults.argumentDomain)
            try? await Task.sleep(for: .milliseconds(500))
            openSettings()
        }
        if DemoRender.isEnabled, has("--ui-demo-autorender") {
            if has("--ui-demo-library") { sidebar.selectedSection = .history }
            let count = max(1, value(after: "--ui-demo-renders").flatMap(Int.init) ?? 1)
            for index in 0..<count {
                try? await Task.sleep(for: .seconds(2))
                let brief = briefs[index % briefs.count]
                draft.prompt = brief.0
                draft.tags = brief.1
                draft.generate(in: context)
                if has("--ui-demo-autocancel") {
                    try? await Task.sleep(for: .seconds(4.5))
                    draft.cancel()
                    return
                }
                while draft.state.isBusy { try? await Task.sleep(for: .milliseconds(100)) }
            }
            try? await Task.sleep(for: .seconds(2.5))
        }
        switch value(after: "--ui-demo-page") {
        case "compose": sidebar.selectedSection = .generate
        case "sounds": sidebar.selectedSection = .soundLibrary
        case "library":
            history.collection = .takes
            sidebar.selectedSection = .history
        case "recordings":
            history.collection = .recordings
            sidebar.selectedSection = .history
        case "mix": sidebar.selectedSection = .musicEditor
        default: break
        }
    }

    /// The self-check behind `--ui-demo-drag-check`.
    @MainActor private static func checkLibraryDrag() {
        var failures: [String] = []
        let manager = FileManager.default
        let root = manager.temporaryDirectory.appending(path: "Cantis-Audit-Drag-Check-\(UUID())", directoryHint: .isDirectory)
        defer { try? manager.removeItem(at: root) }
        let library = root.appending(path: "Generated", directoryHint: .isDirectory)
        let desktop = root.appending(path: "Desktop", directoryHint: .isDirectory)
        do {
            try manager.createDirectory(at: library, withIntermediateDirectories: true)
            try manager.createDirectory(at: desktop, withIntermediateDirectories: true)
            let source = try DemoRender.writeTones(seed: 11, in: library)
            let before = try manager.attributesOfItem(atPath: source.path)
            let item = LibraryDragItem(source: source, title: "synthwave track with pulsing bass arpeggios", isRecording: false)

            let outside = LibraryDrag.operationMask(for: .outsideApplication)
            let inside = LibraryDrag.operationMask(for: .withinApplication)
            if outside != .copy { failures.append("outside mask is \(outside.rawValue), not copy") }
            if !inside.isDisjoint(with: [.move, .delete]) { failures.append("inside mask allows move or delete") }

            let pasteboard = NSPasteboard(name: .init("Cantis-Drag-Check-\(UUID())"))
            defer { pasteboard.releaseGlobally() }
            pasteboard.clearContents()
            if !pasteboard.writeObjects([item]) { failures.append("could not write the drag item") }
            let types = (pasteboard.types ?? []).map(\.rawValue)
            let leaks = types.filter { [NSPasteboard.PasteboardType.fileURL.rawValue, NSPasteboard.PasteboardType.URL.rawValue,
                                        "NSFilenamesPboardType", NSPasteboard.PasteboardType.string.rawValue].contains($0) }
            if !leaks.isEmpty { failures.append("public file types on the pasteboard: \(leaks)") }
            if !types.contains("com.apple.NSFilePromiseItemMetaData") { failures.append("no file promise on the pasteboard") }
            let inApp = pasteboard.data(forType: .init(UTType.libraryItem.identifier)).flatMap(LibraryDrag.libraryURL(from:))
            if inApp?.standardizedFileURL != source.standardizedFileURL { failures.append("in-app type does not resolve to the library file") }

            let name = item.filePromiseProvider(item, fileNameForType: item.fileType)
            var promiseError: Error?
            item.filePromiseProvider(item, writePromiseTo: desktop.appending(path: name)) { promiseError = $0 }
            if let promiseError { failures.append("promise failed: \(promiseError.localizedDescription)") }
            let copy = desktop.appending(path: name)
            let after = try manager.attributesOfItem(atPath: source.path)
            let copySize = (try? manager.attributesOfItem(atPath: copy.path))?[.size] as? Int
            if !manager.fileExists(atPath: source.path) { failures.append("library file is gone") }
            if (after[.size] as? Int) != (before[.size] as? Int) { failures.append("library file size changed") }
            if (after[.modificationDate] as? Date) != (before[.modificationDate] as? Date) { failures.append("library file was modified") }
            if copySize != (before[.size] as? Int) { failures.append("copy is missing or a different size") }
            let summary = "outside mask=copy(\(outside.rawValue)) types=\(types.joined(separator: ",")) copy=\"\(name)\" \(copySize ?? -1) bytes, "
                + "library file \(source.lastPathComponent) intact \(after[.size] as? Int ?? -1) bytes"
            let line = failures.isEmpty ? "LIBRARY DRAG CHECK: PASS \(summary)\n" : "LIBRARY DRAG CHECK: FAIL \(failures.joined(separator: "; "))\n"
            FileHandle.standardOutput.write(Data(line.utf8))
        } catch {
            FileHandle.standardOutput.write(Data("LIBRARY DRAG CHECK: FAIL \(error.localizedDescription)\n".utf8))
        }
    }

    @MainActor private static func importRecordings(into recordings: RecordingLibraryViewModel) async {
        let folder = FileManager.default.temporaryDirectory
            .appending(path: "Cantis-Audit-Demo-Recordings-\(UUID())", directoryHint: .isDirectory)
        var files: [URL] = []
        for (index, name) in recordingNames.enumerated() {
            guard let tones = try? DemoRender.writeTones(seed: UInt64(index * 7 + 3), in: folder) else { continue }
            let named = folder.appending(path: name + ".wav")
            if (try? FileManager.default.moveItem(at: tones, to: named)) != nil { files.append(named) }
        }
        await recordings.importFiles(files)
    }

    @MainActor private static func resizeStudio(to width: Double) {
        guard let window = NSApplication.shared.windows.first(where: { $0.isVisible && $0.contentView != nil && $0.title != "" })
                ?? NSApplication.shared.windows.first else { return }
        var frame = window.frame
        frame.size.width = max(width, window.minSize.width)
        window.setFrame(frame, display: true)
    }
}
#endif
