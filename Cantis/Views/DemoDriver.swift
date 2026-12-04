#if DEBUG
import AppKit
import SwiftData
import SwiftUI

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
