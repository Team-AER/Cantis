import AppKit
import Foundation
import SwiftUI

#if DEBUG

/// Debug only: `--ui-render-check` runs the real music model in an isolated home, so a render can be watched end to
/// end without touching the musician's library, models or preferences.
///
/// Launch the unsandboxed binary `swift build` makes (`.build/debug/Cantis`) with `CFFIXED_USER_HOME` set to a
/// scratch folder that holds the model under `Library/Application Support/Cantis/Models`. The app refuses to start
/// unless that home is in effect and Application Support resolves inside it. The track library is in memory; mixes,
/// sounds and recordings get folders under `<home>/RenderCheck`; settings live in a suite stored at
/// `<home>/Library/Preferences/cantis-render-check.plist` and select SFT unless a model is already set there. Window frames are not autosaved. Pair it
/// with `--ui-demo-autorender` to press one 15-second take with the real renderer. Every path is printed as a
/// `RENDER CHECK` line, and each change of the render's phase as a `RENDER PHASE` line with the wall-clock time.
enum RenderCheck {
    static var isEnabled: Bool { ProcessInfo.processInfo.arguments.contains("--ui-render-check") }

    /// The isolated home, as Foundation resolves it under `CFFIXED_USER_HOME`.
    static var home: URL { URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true) }

    /// Stops the launch, before anything is created, unless the isolated home is in effect.
    static func refuseUnlessIsolated() {
        guard isEnabled else { return }
        // Compare real paths: /tmp is a link to /private/tmp.
        func resolved(_ path: String) -> String { URL(fileURLWithPath: path).resolvingSymlinksInPath().path }
        let fixed = ProcessInfo.processInfo.environment["CFFIXED_USER_HOME"].map(resolved) ?? ""
        let homePath = resolved(NSHomeDirectory())
        let realHome = getpwuid(getuid()).map { resolved(String(cString: $0.pointee.pw_dir)) } ?? ""
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first.map { resolved($0.path) } ?? ""
        var problems: [String] = []
        if fixed.isEmpty { problems.append("CFFIXED_USER_HOME is not set") }
        if homePath != fixed { problems.append("the home resolves to \(homePath), not CFFIXED_USER_HOME") }
        if realHome.isEmpty || homePath == realHome || homePath.hasPrefix(realHome + "/") {
            problems.append("the home is the real home \(realHome) or inside it")
        }
        if !support.hasPrefix(homePath + "/") { problems.append("Application Support resolves to \(support)") }
        if ProcessInfo.processInfo.environment["APP_SANDBOX_CONTAINER_ID"] != nil { problems.append("the app is sandboxed") }
        if !problems.isEmpty {
            say("REFUSED: " + problems.joined(separator: "; "))
            exit(2)
        }
        let models = URL(fileURLWithPath: support).appending(path: "\(AppConstants.appName)/\(AppConstants.modelDirectoryName)")
        say("home \(NSHomeDirectory())")
        say("application support \(support)/\(AppConstants.appName)")
        say("models \(models.path)")
        say("generated \(URL(fileURLWithPath: support).appending(path: "\(AppConstants.appName)/\(AppConstants.generatedDirectoryName)").path)")
        say("preferences \(preferences.path).plist")
        say("other stores under \(home.appending(path: "RenderCheck").path)")
        say("temporary directory \(FileManager.default.temporaryDirectory.path)")
    }

    /// A fresh folder for one of the session's stores, inside the isolated home.
    static func folder(_ name: String) -> URL {
        home.appending(path: "RenderCheck/\(name)-\(UUID())", directoryHint: .isDirectory)
    }

    private static var preferences: URL { home.appending(path: "Library/Preferences/cantis-render-check") }

    /// Settings for the session, stored by absolute path in the isolated home, with SFT selected unless one is set.
    @MainActor static let defaults: UserDefaults = {
        try? FileManager.default.createDirectory(at: preferences.deletingLastPathComponent(), withIntermediateDirectories: true)
        let defaults = UserDefaults(suiteName: preferences.path) ?? .standard
        // A model already chosen in the isolated home (with `defaults write`, or in the session) is kept.
        if defaults.string(forKey: SettingsViewModel.Keys.ditVariant) == nil {
            defaults.set(DiTVariant.sft.rawValue, forKey: SettingsViewModel.Keys.ditVariant)
        }
        return defaults
    }()

    /// Prints each change of the render's phase with the time since the render began, until it ends.
    @MainActor static func followPhases(of draft: GenerationViewModel) async {
        let start = Date()
        var last = ""
        while true {
            let phase = "\(draft.state) · \(draft.progressMessage) · \(Int((draft.progress * 100).rounded(.down))) %"
            if phase != last {
                last = phase
                say(String(format: "PHASE %7.2f s  ", Date().timeIntervalSince(start)) + phase)
            }
            if !draft.state.isBusy && Date().timeIntervalSince(start) > 1 { break }
            try? await Task.sleep(for: .milliseconds(50))
        }
    }

    static func say(_ line: String) {
        FileHandle.standardOutput.write(Data("RENDER CHECK \(line)\n".utf8))
    }
}

/// Keeps a debug session's windows from autosaving their frames into the app's real preferences.
private struct WindowAutosaveGuard: NSViewRepresentable {
    func makeNSView(context: Context) -> NSView { GuardView() }
    func updateNSView(_ view: NSView, context: Context) {}

    private final class GuardView: NSView {
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            guard let window else { return }
            window.setFrameAutosaveName("")
            window.isRestorable = false
        }
    }
}

#endif

extension View {
    /// Debug only: in a session with temporary storage, the window neither autosaves its frame nor restores.
    @ViewBuilder func studioDemoWindowGuard() -> some View {
        #if DEBUG
        if CantisApp.usesTemporaryStorage { background(WindowAutosaveGuard()) } else { self }
        #else
        self
        #endif
    }
}
