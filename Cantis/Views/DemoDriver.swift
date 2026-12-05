import AppKit
import SwiftData
import SwiftUI
import UniformTypeIdentifiers

#if DEBUG

/// Debug-only launch arguments that put the studio into a state to look at or capture, without touching the window.
/// Always pair them with `--ui-layout-audit`, which keeps every store in temporary folders.
///
/// - `--ui-demo-render`: renders come from `DemoRender`, about eight seconds each, instead of the music model.
/// - `--ui-demo-autorender`: writes a brief and starts a demo render two seconds after launch. With
///   `--ui-render-check` (see `RenderCheck`) it presses one 15-second take with the real model instead.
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
/// - `--ui-demo-drag-drop`: hands a pasteboard holding what a Library drag writes to the real drop handlers of the
///   Recordings list, the Mix tab, the Mix lanes and Compose's source slot, and prints a `DROP CHECK` line for each.
///   It calls the handlers directly, so it does not show that a drag reaches them: `--ui-demo-mouse dragover:` does.
///   Needs a take and recordings: pair it with `--ui-demo-autorender` and `--ui-demo-recordings`.
/// - `--ui-demo-reduce-motion`: the whole app behaves as if the system's Reduce Motion setting were on.
/// - `--ui-demo-hover <take|version|preset>:<n>`: the nth cell of that kind takes the hovered state its pointer
///   handler sets.
/// - `--ui-demo-activate take:<n>`: when Library shows its takes, calls the handler double-click and Return call on
///   the nth take (muted, so the demo makes no sound).
/// - `--ui-demo-page-sequence <step>,<step>,…`: after everything else, takes one step every 1.5 s. A step is a page
///   (compose, sounds, library, recordings, mix) or `easy` / `advanced` for Compose's studio controls.
/// - `--ui-demo-delete take:<n>`: after the renders, deletes the nth take as its confirmation's Delete does.
/// - `--ui-demo-train`: with `--ui-demo-sounds`, presses Train on the demo sound once.
/// - `--ui-demo-mouse <step>`: delivers real mouse events to the window: `hover:`, `click:`, `doubleclick:` and
///   `drag:` steps on takes, recordings, versions, presets and toolbar tabs. See `DemoMouse`.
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
                      recordings: RecordingLibraryViewModel, editor: MusicEditorViewModel, settings: SettingsViewModel,
                      context: ModelContext, openSettings: OpenSettingsAction) async {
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
        // The render check presses with the real model; everything else uses the stand-in renderer.
        if DemoRender.isEnabled || CantisApp.isRenderCheck, has("--ui-demo-autorender") {
            if has("--ui-demo-library") { sidebar.selectedSection = .history }
            let count = max(1, value(after: "--ui-demo-renders").flatMap(Int.init) ?? 1)
            for index in 0..<count {
                try? await Task.sleep(for: .seconds(2))
                let brief = briefs[index % briefs.count]
                draft.prompt = brief.0
                draft.tags = brief.1
                if CantisApp.isRenderCheck { draft.duration = 15 }
                draft.generate(in: context)
                if CantisApp.isRenderCheck { await RenderCheck.followPhases(of: draft) }
                if has("--ui-demo-autocancel") {
                    try? await Task.sleep(for: .seconds(4.5))
                    draft.cancel()
                    return
                }
                while draft.state.isBusy { try? await Task.sleep(for: .milliseconds(100)) }
            }
            try? await Task.sleep(for: .seconds(2.5))
        }
        open(value(after: "--ui-demo-page"), sidebar: sidebar, history: history)
        if let index = target("--ui-demo-delete", kind: "take"), history.tracks.indices.contains(index) {
            try? await Task.sleep(for: .seconds(1.5))
            history.delete(history.tracks[index], context: context)
        }
        if has("--ui-demo-drag-drop") {
            await checkDrops(history: history, recordings: recordings, editor: editor, draft: draft, sidebar: sidebar)
        }
        for step in value(after: "--ui-demo-page-sequence")?.split(separator: ",") ?? [] {
            try? await Task.sleep(for: .seconds(1.5))
            switch step {
            case "easy": settings.advancedStudio = false
            case "advanced": settings.advancedStudio = true
            default: open(String(step), sidebar: sidebar, history: history)
            }
        }
    }

    @MainActor static func open(_ page: String?, sidebar: SidebarViewModel, history: HistoryViewModel) {
        switch page {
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

    // MARK: Hover and activation

    private static func target(_ flag: String, kind: String) -> Int? {
        guard let value = value(after: flag), value.hasPrefix(kind + ":") else { return nil }
        return Int(value.dropFirst(kind.count + 1))
    }

    static func hovers(_ kind: String, _ index: Int?) -> Bool {
        index != nil && target("--ui-demo-hover", kind: kind) == index
    }

    @MainActor private static var activated = false
    @MainActor private static var trained = false

    /// Whether to press Train on the demo sound; true once.
    @MainActor static func claimTraining() -> Bool {
        guard !trained, has("--ui-demo-train") else { return false }
        trained = true
        return true
    }

    /// The take to activate, once, as soon as Library shows that many takes.
    @MainActor static func takeToActivate(among count: Int) -> Int? {
        guard !activated, let index = target("--ui-demo-activate", kind: "take"), index < count else { return nil }
        activated = true
        return index
    }

    // MARK: Drops

    /// The drop handlers views register, keyed by name, as they build them for `onDrop`.
    @MainActor static var dropTargets: [String: AudioDropDelegate] = [:]

    /// Lets go of a Library drag on `target`: the item goes on a pasteboard as the drag writes it, and the target reads
    /// it from there. Drop targets read a Library drag from the pasteboard itself, because SwiftUI hands them the
    /// item, which also carries a file promise, as a provider they cannot read.
    @MainActor private static func drop(_ item: LibraryDragItem, on target: AudioDropDelegate, at location: CGPoint = .zero) -> Bool {
        let pasteboard = NSPasteboard(name: .init("Cantis-Drop-Check-\(UUID())"))
        defer { pasteboard.releaseGlobally() }
        pasteboard.clearContents()
        pasteboard.writeObjects([item])
        return target.deliverLibraryDrag(on: pasteboard, at: location)
    }

    private static func report(_ name: String, _ passed: Bool, _ detail: String) {
        FileHandle.standardOutput.write(Data("DROP CHECK \(name): \(passed ? "PASS" : "FAIL") \(detail)\n".utf8))
    }

    @MainActor private static func waitFor(_ seconds: Double = 5, _ condition: () -> Bool) async -> Bool {
        let end = Date.now.addingTimeInterval(seconds)
        while !condition(), Date.now < end { try? await Task.sleep(for: .milliseconds(100)) }
        return condition()
    }

    /// The self-check behind `--ui-demo-drag-drop`.
    @MainActor private static func checkDrops(history: HistoryViewModel, recordings: RecordingLibraryViewModel,
                                              editor: MusicEditorViewModel, draft: GenerationViewModel,
                                              sidebar: SidebarViewModel) async {
        guard let take = history.tracks.first, let path = take.audioFilePath else {
            return report("setup", false, "no take to drag; add --ui-demo-autorender")
        }
        let takeURL = history.audioURL(stored: path)
        let takeItem = { LibraryDragItem(source: takeURL, title: take.title, isRecording: false) }

        // The Recordings list refuses its own recordings.
        open("recordings", sidebar: sidebar, history: history)
        try? await Task.sleep(for: .seconds(1.5))
        if let recording = recordings.recordings.first, let list = dropTargets["recordings-list"] {
            let before = recordings.recordings.count
            let item = LibraryDragItem(source: recordings.url(for: recording), title: recording.title, isRecording: true)
            let accepted = drop(item, on: list)
            try? await Task.sleep(for: .seconds(1))
            report("recordings-list", !accepted && recordings.recordings.count == before,
                   "own recording \"\(recording.title)\" \(accepted ? "accepted" : "refused"), recordings \(before) → \(recordings.recordings.count)")
        } else {
            report("recordings-list", false, "no recording or no registered drop target; add --ui-demo-recordings")
        }
        try? await Task.sleep(for: .seconds(1.5))

        // The Mix tab opens Mix and adds the take as a lane named after it.
        if let tab = dropTargets["mix-tab"] {
            let before = editor.session.tracks.count
            let accepted = drop(takeItem(), on: tab)
            let added = await waitFor { editor.session.tracks.count == before + 1 }
            let name = editor.session.tracks.last?.name ?? "none"
            report("mix-tab", accepted && added && sidebar.selectedSection == .musicEditor && name == take.title,
                   "page \(sidebar.selectedSection?.rawValue ?? "none"), lanes \(before) → \(editor.session.tracks.count), last lane \"\(name)\"")
        } else {
            report("mix-tab", false, "no registered drop target")
        }
        try? await Task.sleep(for: .seconds(1.5))

        // A drop on the lanes adds another.
        if let lanes = dropTargets["mix-lanes"] {
            let before = editor.session.tracks.count
            let accepted = drop(takeItem(), on: lanes, at: CGPoint(x: 40, y: 10_000))
            let added = await waitFor { editor.session.tracks.count == before + 1 }
            report("mix-lane", accepted && added && editor.session.tracks.last?.name == take.title,
                   "lanes \(before) → \(editor.session.tracks.count), last lane \"\(editor.session.tracks.last?.name ?? "none")\"")
        } else {
            report("mix-lane", false, "no registered drop target")
        }
        try? await Task.sleep(for: .seconds(1.5))

        // Compose's source slot takes the library file itself.
        draft.mode = .cover
        draft.sourceAudioURL = nil
        sidebar.open(.audioToAudio, in: draft)
        // A clip slot, not the Compose tab.
        let isSlot = { (name: String) in name.hasPrefix("compose-") && name != "compose-tab" }
        let slotReady = await waitFor { dropTargets.keys.contains(where: isSlot) }
        if slotReady, let slot = dropTargets.first(where: { isSlot($0.key) }) {
            let size = (try? FileManager.default.attributesOfItem(atPath: takeURL.path))?[.size] as? Int
            let accepted = drop(takeItem(), on: slot.value)
            let filled = await waitFor { draft.sourceAudioURL != nil }
            // The slot keeps chosen clips in Library's recordings and points the draft at that copy.
            _ = await waitFor(2) { draft.sourceAudioURL.map(recordings.store.holds) ?? false }
            let held = draft.sourceAudioURL
            let fromTake = held?.standardizedFileURL == takeURL.standardizedFileURL
                || (held.map(recordings.store.holds) == true && held?.lastPathComponent == takeURL.lastPathComponent)
            let intact = FileManager.default.fileExists(atPath: takeURL.path)
                && (try? FileManager.default.attributesOfItem(atPath: takeURL.path))?[.size] as? Int == size
            let place = held.map { recordings.store.holds($0) ? "its kept copy in Recordings" : $0.deletingLastPathComponent().lastPathComponent } ?? "-"
            report("compose-slot", accepted && filled && fromTake && intact,
                   "\(slot.key) holds \(held?.lastPathComponent ?? "nothing") (\(place)); the take's library file is \(intact ? "intact" : "CHANGED")")
        } else {
            report("compose-slot", false, "no registered drop target")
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

#if DEBUG
extension DemoDriver {
    /// `--ui-demo-reduce-motion`: the app behaves as if the system's Reduce Motion setting were on.
    static var reducesMotion: Bool { has("--ui-demo-reduce-motion") }
}
#endif

extension EnvironmentValues {
    /// A Debug launch argument asks this cell to show its hovered state. Always false in Release.
    @Entry var studioDemoHovered = false
}

extension View {
    /// Debug only: registers the drop handler a view builds, so `--ui-demo-drag-drop` can hand it a Library drag.
    @ViewBuilder func studioDemoDropTarget(_ name: String, _ delegate: AudioDropDelegate) -> some View {
        #if DEBUG
        onAppear { DemoDriver.dropTargets[name] = delegate }
            .studioDemoCell("drop", name: name)
        #else
        self
        #endif
    }

    /// Applies the Debug-only environment overrides the demo launch arguments ask for. Release builds pass through.
    @ViewBuilder func studioDemoEnvironment() -> some View {
        #if DEBUG
        if DemoDriver.reducesMotion {
            environment(\._accessibilityReduceMotion, true)
        } else {
            self
        }
        #else
        self
        #endif
    }
}
