import AVFoundation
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
/// - `--ui-demo-starter <n>`: the renders write the nth bundled starter, as the Compose shelf shows them (1 is Piano
///   Sonata), at its own length, instead of the demo briefs. With `--ui-render-check` it hears a starter for real.
/// - `--ui-demo-autocancel`: cancels the first render partway through.
/// - `--ui-demo-library`: opens Library before the renders, so takes land on its shelf.
/// - `--ui-demo-page <compose|record|sounds|library|recordings|mix>`: opens a page after any renders.
/// - `--ui-demo-recordings`: imports three demo recordings into Library.
/// - `--ui-demo-record <audio path>`: opens Record with a copy of that file kept as a reviewed recording, trimmed a
///   little at each end, and a brief typed, so the page can be captured without a microphone (the input stays
///   closed). Add `--ui-demo-record-reimagine` to press Reimagine (pair it with `--ui-demo-render`).
/// - `--ui-demo-record-live`: opens Record and starts recording from the microphone.
/// - `--ui-demo-record-phase <ready|denied|short>`: Record with the input closed, as it first opens, as if the
///   microphone were refused, or as if the last recording were too short to keep.
///   With any of these, `--ui-demo-snapshot <path>` draws the window into a PNG after `--ui-demo-snapshot-after`
///   seconds (3 by default).
/// - `--ui-demo-settings <general|models|storage|advanced>`: opens the Settings window on that pane (after any
///   renders, so Storage measures them).
/// - `--ui-demo-window-width <points>`: resizes the studio window, for narrow layouts. `--ui-demo-window-height
///   <points>` sets its height, for tall captures such as Image Playground in the cover stage.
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
/// - `--ui-demo-sounds-shelf`: with `--ui-demo-sounds`, stays on the shelf of sounds; `--ui-demo-compare` opens the
///   first sound's listening comparison, and `--ui-demo-open-sound <n>` opens the nth sound instead of the first.
///   `--ui-demo-sync <state>` shows an iCloud state (see `DemoSync`).
///   `--ui-demo-paused <model>` seeds a run paused for that model, `--ui-demo-missing-model <model>` shows that
///   model's set-up state in the training panel, and `--ui-demo-replace <model>` asks to replace the paused run with
///   one for that model.
/// - `--ui-demo-mouse <step>`: delivers real mouse events to the window: `hover:`, `click:`, `doubleclick:` and
///   `drag:` steps on takes, recordings, versions, presets and toolbar tabs. See `DemoMouse`.
///
/// Apple Intelligence (add `--ui-demo-intelligence` for the stand-ins, or leave it out for the real models; see
/// `IntelligenceDemo`). Each prints `INTELLIGENCE CHECK` lines to standard output as it goes.
/// - `--ui-demo-write-lyrics`: on Compose, writes a brief if there is none and writes lyrics for it.
///   `--ui-demo-lyrics-length <seconds>` sets the take's length first (30 by default).
/// - `--ui-demo-refine <tighterRhymes|simpler|moreVivid|fitToLength>`: once the written lyrics have landed, refines them.
/// - `--ui-demo-lyrics-stop`: stops the writing partway.
/// - `--ui-demo-lyrics-undo`: once the lyrics have landed, puts back what was there before.
/// - `--ui-demo-instrumental`: on Compose, a brief tagged instrumental with its lyric sheet open.
/// - `--ui-demo-lyrics-open`: opens Compose's lyric sheet, for example to see an unavailable state.
/// - `--ui-demo-cover-new-takes`: turns on "Make a cover for each new take" before any renders.
/// - `--ui-demo-cover <n>[,<m>…]`: after any renders, opens the nth take in the player and makes a cover for it, then
///   the next.
///   `--ui-demo-cover-steer mood:golden,palette:emberGlow,motif:sea,texture:riso,nudge:<words>` then steers the crate,
///   `--ui-demo-cover-use <m>` chooses the mth candidate (default 1), and `--ui-demo-cover-hold` leaves the crate
///   open instead of using the cover. On the Image Playground route the desk
///   holds Image Playground seeded (steering gives it a new revision; `print:on` turns on the studio print finish);
///   `--ui-demo-cover-playground-done <image path>` hands it an image as its Done would; without it, the driver
///   reports whether Image Playground's Done is in view, and `--ui-demo-snapshot <path>` draws the window into a PNG
///   (`--ui-demo-snapshot-after <seconds>` waits longer first, 3 by default); `--ui-demo-cover-press-done` then
///   presses Image Playground's own Done through accessibility. Add
///   `--ui-cover-capability <automatic|playground>` to choose the route, and `--ui-demo-intelligence-issue
///   appleIntelligenceOff` to see covers and lyrics as they are with Apple Intelligence off (see `IntelligenceDemo`).
/// - `--ui-demo-cover-gallery`: lays out the four source-sleeve compositions for each of nine briefs (with the real art
///   direction unless `--ui-demo-intelligence`) into a temporary folder and prints its path.
/// - `--ui-demo-remove-cover <n>`: after everything above, removes the nth take's cover.
///
/// Sheets, for captures (ignored without `--ui-layout-audit`, so they never open over the real settings and models):
/// - `--ui-demo-welcome`: opens the welcome tour.
/// - `--ui-demo-model-sheet <turbo|sft|base|xl-turbo|xl-sft|xl-base>`: opens the model sheet for that model, as the
///   studio's model button does.
enum DemoDriver {
    private static let arguments = ProcessInfo.processInfo.arguments

    private static func value(after flag: String) -> String? {
        guard let index = arguments.firstIndex(of: flag), index + 1 < arguments.count else { return nil }
        return arguments[index + 1]
    }

    private static func has(_ flag: String) -> Bool { arguments.contains(flag) }

    /// `--ui-demo-welcome`.
    static var opensWelcome: Bool { CantisApp.isLayoutAudit && has("--ui-demo-welcome") }

    /// `--ui-demo-model-sheet <variant>`.
    static var modelSheet: DiTVariant? {
        guard CantisApp.isLayoutAudit else { return nil }
        return value(after: "--ui-demo-model-sheet").flatMap(DiTVariant.init(rawValue:))
    }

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
                      recordings: RecordingLibraryViewModel, record: RecordRoomViewModel, editor: MusicEditorViewModel,
                      settings: SettingsViewModel, intelligence: StudioIntelligence, context: ModelContext,
                      openSettings: OpenSettingsAction) async {
        guard CantisApp.isLayoutAudit || CantisApp.usesTemporaryStorage else { return }
        // A demo launch stays in the background, often with the screen locked, where App Nap would hold the
        // driver's timers back for minutes; its steps are timed, so it keeps the app awake while it runs.
        let awake = ProcessInfo.processInfo.beginActivity(options: [.userInitiated, .latencyCritical],
                                                          reason: "Driving a Debug demo")
        defer { ProcessInfo.processInfo.endActivity(awake) }
        if has("--ui-demo-drag-check") { checkLibraryDrag() }
        if let width = value(after: "--ui-demo-window-width").flatMap(Double.init) { resizeStudio(to: width) }
        if let height = value(after: "--ui-demo-window-height").flatMap(Double.init) { resizeStudio(height: height) }
        if has("--ui-demo-recordings") { await importRecordings(into: recordings) }
        await driveRecord(record, sidebar: sidebar, context: context)
        // With renders, Settings opens once they are pressed, so Storage measures the new takes.
        let settingsAfterRenders = has("--ui-demo-autorender")
        if !settingsAfterRenders { await openSettingsPane(openSettings) }
        if has("--ui-demo-cover-new-takes") { settings.coverEachTake = true }
        // The render check presses with the real model; everything else uses the stand-in renderer.
        if DemoRender.isEnabled || CantisApp.isRenderCheck, has("--ui-demo-autorender") {
            if has("--ui-demo-library") { sidebar.selectedSection = .history }
            let count = max(1, value(after: "--ui-demo-renders").flatMap(Int.init) ?? 1)
            for index in 0..<count {
                try? await Task.sleep(for: .seconds(2))
                let starters = StudioStarterPreset.bundled
                if let n = value(after: "--ui-demo-starter").flatMap(Int.init), starters.indices.contains(n - 1) {
                    // A starter keeps its own length, so the check hears it as the shelf would press it.
                    starters[n - 1].apply(to: draft)
                } else {
                    let brief = briefs[index % briefs.count]
                    draft.prompt = brief.0
                    draft.tags = brief.1
                    if CantisApp.isRenderCheck { draft.duration = 15 }
                }
                draft.generate(in: context)
                if CantisApp.isRenderCheck { await RenderCheck.followPhases(of: draft) }
                if has("--ui-demo-autocancel") {
                    try? await Task.sleep(for: .seconds(4.5))
                    draft.cancel()
                    return
                }
                while draft.state.isBusy { try? await Task.sleep(for: .milliseconds(100)) }
                if has("--ui-demo-cover-new-takes") {
                    reportIntelligence("take pressed", "render \(index + 1) of \(count), cover \(intelligence.autoCover?.imageReady == true ? "ready" : "not ready yet")")
                }
            }
            try? await Task.sleep(for: .seconds(2.5))
        }
        if settingsAfterRenders { await openSettingsPane(openSettings) }
        open(value(after: "--ui-demo-page"), sidebar: sidebar, history: history)
        if let index = target("--ui-demo-delete", kind: "take"), history.tracks.indices.contains(index) {
            try? await Task.sleep(for: .seconds(1.5))
            history.delete(history.tracks[index], context: context)
        }
        if has("--ui-demo-drag-drop") {
            await checkDrops(history: history, recordings: recordings, editor: editor, draft: draft, sidebar: sidebar)
        }
        await driveIntelligence(intelligence, draft: draft, sidebar: sidebar, history: history, context: context)
        for step in value(after: "--ui-demo-page-sequence")?.split(separator: ",") ?? [] {
            try? await Task.sleep(for: .seconds(1.5))
            switch step {
            case "easy": settings.advancedStudio = false
            case "advanced": settings.advancedStudio = true
            default: open(String(step), sidebar: sidebar, history: history)
            }
        }
    }

    /// `--ui-demo-record`, `--ui-demo-record-live` and `--ui-demo-record-phase`: Record in a state to capture.
    @MainActor
    private static func driveRecord(_ room: RecordRoomViewModel, sidebar: SidebarViewModel, context: ModelContext) async {
        let path = value(after: "--ui-demo-record")
        let phase = value(after: "--ui-demo-record-phase")
        let live = has("--ui-demo-record-live")
        guard path != nil || phase != nil || live else { return }
        room.context = context
        if path != nil || phase != nil { room.monitors = false }
        switch phase {
        case "denied": room.phaseOverride = .denied(ClipRecorder.deniedMessage)
        case "short": room.phaseOverride = .failed(ClipRecorder.shortMessage(minimum: room.recorder.minimum))
        default: break  // "ready": the page as it first opens, with the input closed.
        }
        if let path {
            let url = URL(filePath: path)
            let duration = (try? AVAudioFile(forReading: url)).map { Double($0.length) / $0.fileFormat.sampleRate } ?? 0
            await room.keep(ClipRecorder.Take(url: url, duration: duration))
            if let recording = room.recording {
                room.setTrim(start: recording.duration * 0.04, end: recording.duration * 0.9)
            }
            room.draft.tags = ["lofi"]
        }
        sidebar.selectedSection = .record
        if path != nil {
            try? await Task.sleep(for: .milliseconds(600))
            room.draft.typeBrief("a warm lo-fi band with brushed drums and upright bass")
            if has("--ui-demo-record-reimagine") {
                try? await Task.sleep(for: .seconds(1))
                await room.reimagine()
            }
        }
        if live {
            try? await Task.sleep(for: .seconds(1))
            await room.record()
        }
        if let snapshot = value(after: "--ui-demo-snapshot"), !has("--ui-demo-cover-hold") {
            try? await Task.sleep(for: .seconds(value(after: "--ui-demo-snapshot-after").flatMap(Double.init) ?? 3))
            snapshotStudio(to: snapshot)
        }
    }

    /// `--ui-demo-settings <pane>`: opens the Settings window on that pane.
    @MainActor
    private static func openSettingsPane(_ openSettings: OpenSettingsAction) async {
        guard let pane = value(after: "--ui-demo-settings") else { return }
        // The argument domain is never saved, so the musician's chosen pane is left alone.
        var domain = UserDefaults.standard.volatileDomain(forName: UserDefaults.argumentDomain)
        domain[SettingsPane.storageKey] = pane
        UserDefaults.standard.setVolatileDomain(domain, forName: UserDefaults.argumentDomain)
        try? await Task.sleep(for: .milliseconds(500))
        openSettings()
    }

    // MARK: Apple Intelligence

    private static let lyricBrief = ("A late-night drive through a rainy city, neon on wet streets, missing someone",
                                     ["electronic", "synth", "driving"])

    private static func reportIntelligence(_ name: String, _ detail: String) {
        FileHandle.standardOutput.write(Data("INTELLIGENCE CHECK \(name): \(detail)\n".utf8))
    }

    @MainActor private static func driveIntelligence(_ intelligence: StudioIntelligence, draft: GenerationViewModel,
                                                     sidebar: SidebarViewModel, history: HistoryViewModel,
                                                     context: ModelContext) async {
        let lyricFlags = ["--ui-demo-write-lyrics", "--ui-demo-instrumental", "--ui-demo-lyrics-open", "--ui-demo-clip-lyrics"]
        let coverFlags = ["--ui-demo-cover", "--ui-demo-remove-cover", "--ui-demo-cover-new-takes", "--ui-demo-cover-gallery"]
        guard (lyricFlags + coverFlags).contains(where: has) else { return }
        _ = await waitFor(8) { intelligence.coverCapability != .unknown }
        reportIntelligence("lyrics availability", describe(intelligence.lyricAvailability))
        reportIntelligence("covers capability", describe(intelligence.coverCapability) + " stand-ins=\(IntelligenceDemo.isEnabled)")
        if has("--ui-demo-cover-new-takes") {
            reportIntelligence("new take covers", history.tracks.enumerated()
                .map { "take \($0.offset): \($0.element.coverURL == nil ? "print" : "cover")" }.joined(separator: ", "))
        }
        if has("--ui-demo-instrumental") {
            sidebar.selectedSection = .generate
            draft.prompt = "Glassy arpeggios over a slow tape-warped pad, no vocals"
            draft.tags = ["ambient", "instrumental"]
            draft.lyrics = ""
            intelligence.lyricDesk.requestOpen()
        } else if let path = value(after: "--ui-demo-clip-lyrics") {
            // `--ui-demo-clip-lyrics <audio file>`: reimagine that clip with an empty lyric sheet.
            sidebar.selectedSection = .generate
            draft.mode = .cover
            draft.sourceAudioURL = URL(filePath: path)
            draft.prompt = "Warm acoustic folk, brushed drums"
            draft.lyrics = ""
            intelligence.lyricDesk.requestOpen()
        } else if has("--ui-demo-lyrics-open") {
            sidebar.selectedSection = .generate
            if draft.prompt.isEmpty {
                draft.prompt = lyricBrief.0
                draft.tags = lyricBrief.1
            }
            intelligence.lyricDesk.requestOpen()
        }
        if has("--ui-demo-cover-gallery") { await pressGallery() }
        if has("--ui-demo-write-lyrics") { await writeLyrics(intelligence.lyricDesk, draft: draft, sidebar: sidebar) }
        // One take, or several in turn ("0,2").
        for index in (value(after: "--ui-demo-cover") ?? "").split(separator: ",").compactMap({ Int($0) }) {
            await makeCover(intelligence, take: index, sidebar: sidebar, history: history, context: context)
        }
        if let index = value(after: "--ui-demo-remove-cover").flatMap(Int.init), history.tracks.indices.contains(index) {
            let take = history.tracks[index]
            history.selectedTrack = take
            sidebar.showPlayer = true
            try? await Task.sleep(for: .seconds(2))
            reportIntelligence("remove cover", "take \(index) had \(take.coverURL == nil ? "no cover" : "a cover")")
            intelligence.removeCover(from: take, in: context)
        }
    }

    @MainActor private static func writeLyrics(_ desk: LyricDesk, draft: GenerationViewModel, sidebar: SidebarViewModel) async {
        sidebar.selectedSection = .generate
        if draft.prompt.isEmpty {
            draft.prompt = lyricBrief.0
            draft.tags = lyricBrief.1
        }
        draft.duration = value(after: "--ui-demo-lyrics-length").flatMap(Double.init) ?? 30
        try? await Task.sleep(for: .seconds(1.2))
        let started = Date.now
        reportIntelligence("lyrics started", "\(Int(draft.duration)) s brief \"\(draft.prompt)\"")
        desk.write(for: draft)
        if has("--ui-demo-lyrics-stop") {
            try? await Task.sleep(for: .seconds(3.2))
            desk.stop()
            reportIntelligence("lyrics stopped", "kept \(desk.writer.sheet.lineCount) lines")
            return
        }
        _ = await waitFor(120) { !desk.isWriting }
        let sheet = desk.writer.sheet
        reportIntelligence("lyrics \(desk.writer.state == .finished ? "finished" : "ended")",
                           "after \(String(format: "%.1f", Date.now.timeIntervalSince(started))) s, sections=\(sheet.sections.map(\.kind.rawValue)) lines=\(sheet.lineCount) first=\"\(sheet.sections.first?.lines.first ?? "")\" issue=\(desk.issue?.kind.rawValue ?? "none")")
        _ = await waitFor(6) { desk.inkPhase == nil }
        if let raw = value(after: "--ui-demo-refine"), let refinement = LyricRefinement(rawValue: raw) {
            try? await Task.sleep(for: .seconds(1.5))
            desk.refine(refinement, for: draft)
            _ = await waitFor(120) { !desk.isWriting }
            reportIntelligence("lyrics refined", "\(raw): lines=\(desk.writer.sheet.lineCount) first=\"\(desk.writer.sheet.sections.first?.lines.first ?? "")\"")
            _ = await waitFor(6) { desk.inkPhase == nil }
        }
        if has("--ui-demo-lyrics-undo") {
            try? await Task.sleep(for: .seconds(1.5))
            desk.revert()
            reportIntelligence("lyrics undone", "draft lyrics now \(draft.lyrics.isEmpty ? "empty" : "\(draft.lyrics.count) characters")")
        }
    }

    @MainActor private static func makeCover(_ intelligence: StudioIntelligence, take index: Int, sidebar: SidebarViewModel,
                                             history: HistoryViewModel, context: ModelContext) async {
        guard history.tracks.indices.contains(index) else {
            return reportIntelligence("cover", "no take \(index); add --ui-demo-render --ui-demo-autorender")
        }
        let take = history.tracks[index]
        history.selectedTrack = take
        sidebar.showPlayer = true
        try? await Task.sleep(for: .seconds(1.2))
        reportIntelligence("cover started", "take \(index) \"\(take.title)\" \(take.coverURL == nil ? "printed" : "with a cover")")
        intelligence.makeCover(for: take, in: context)
        guard let session = intelligence.session else { return reportIntelligence("cover", "no session") }
        _ = await waitFor(90) { !intelligence.artist.isWorking }
        let artist = intelligence.artist
        reportIntelligence("cover direction", describeSpec(artist.spec) + " route=\(artist.route) state=\(artist.state) candidates=\(artist.candidates.count) issue=\(artist.issue?.kind.rawValue ?? "none")")
        if let plan = artist.plan {
            reportIntelligence("cover plan", "genre=\(plan.genre.rawValue) style=\(plan.style.rawValue) caption=\"\(plan.caption)\" source=\(artist.source.map { "\($0.width)px" } ?? "none") concepts=\(plan.concepts)")
        }
        if artist.route == .playground {
            await playground(intelligence, session: session, take: take, index: index)
            return
        }
        guard artist.candidates.count > 0 else {
            if has("--ui-demo-cover-hold"), let snapshot = value(after: "--ui-demo-snapshot") {
                try? await Task.sleep(for: .seconds(value(after: "--ui-demo-snapshot-after").flatMap(Double.init) ?? 3))
                snapshotStudio(to: snapshot)
            }
            return
        }
        // --ui-demo-cover-steer mood:golden,palette:emberGlow,motif:sea,texture:riso,nudge:a postcard from the seaside
        if let steering = value(after: "--ui-demo-cover-steer") {
            try? await Task.sleep(for: .seconds(1.6))
            var guidance = artist.steering
            for item in steering.split(separator: ",") {
                let parts = item.split(separator: ":", maxSplits: 1).map(String.init)
                guard parts.count == 2 else { continue }
                switch parts[0] {
                case "mood": guidance.mood = CoverSpec.Mood(rawValue: parts[1])
                case "palette": guidance.palette = CoverPalette(rawValue: parts[1])
                case "motif": guidance.motif = CoverSpec.Motif(rawValue: parts[1])
                case "texture": guidance.texture = CoverSpec.Texture(rawValue: parts[1])
                case "nudge": guidance.nudge = parts[1]
                default: break
                }
            }
            reportIntelligence("cover steer", steering)
            artist.steer(guidance)
            _ = await waitFor(90) { !artist.isWorking }
            reportIntelligence("cover steered", describeSpec(artist.spec) + " candidates=\(artist.candidates.count)")
        }
        let pick = min(artist.candidates.count - 1, value(after: "--ui-demo-cover-use").flatMap(Int.init) ?? 1)
        try? await Task.sleep(for: .seconds(1.4))
        session.selection = artist.candidates[pick].id
        if has("--ui-demo-cover-hold") { return }
        try? await Task.sleep(for: .seconds(2.2))
        guard let chosen = artist.candidates.first(where: { $0.id == session.selection }) else { return }
        intelligence.use(chosen)
        reportIntelligence("cover used", "on take \(index): \(take.coverURL?.lastPathComponent ?? "not saved")")
        _ = await waitFor(8) { intelligence.session == nil }
        try? await Task.sleep(for: .seconds(1))
    }

    /// The Image Playground route: steers once if asked (which gives the embedded controller a new revision), then
    /// either holds the seeded desk for a capture, or, with `--ui-demo-cover-playground-done <image path>`, hands that
    /// image to the desk the way Image Playground's Done does, so the develop and save can be seen without a click.
    @MainActor private static func playground(_ intelligence: StudioIntelligence, session: TakeCoverSession, take: GeneratedTrack,
                                              index: Int) async {
        let artist = intelligence.artist
        if let steering = value(after: "--ui-demo-cover-steer") {
            try? await Task.sleep(for: .seconds(1.6))
            var steered = artist.steering
            for item in steering.split(separator: ",") {
                let parts = item.split(separator: ":", maxSplits: 1).map(String.init)
                guard parts.count == 2 else { continue }
                switch parts[0] {
                case "mood": steered.mood = CoverSpec.Mood(rawValue: parts[1])
                case "palette": steered.palette = CoverPalette(rawValue: parts[1])
                case "motif": steered.motif = CoverSpec.Motif(rawValue: parts[1])
                case "texture": steered.texture = CoverSpec.Texture(rawValue: parts[1])
                case "print": steered.studioPrint = parts[1] == "on"
                case "nudge": steered.nudge = parts[1]
                default: break
                }
            }
            let before = artist.revision
            artist.steer(steered)
            _ = await waitFor(60) { artist.state == .inPlayground && artist.revision != before }
            reportIntelligence("cover playground steered", "revision \(before) → \(artist.revision) concepts=\(artist.plan?.concepts ?? [])")
        }
        guard let path = value(after: "--ui-demo-cover-playground-done") else {
            reportIntelligence("cover playground", "seeded, revision \(artist.revision); waiting for Done in Image Playground")
            try? await Task.sleep(for: .seconds(value(after: "--ui-demo-snapshot-after").flatMap(Double.init) ?? 3))
            reportPlaygroundReach()
            if let snapshot = value(after: "--ui-demo-snapshot") { snapshotStudio(to: snapshot) }
            guard has("--ui-demo-cover-press-done") else { return }
            for attempt in 1...3 where intelligence.session != nil {
                reportIntelligence("cover playground done", pressPlaygroundDone() ? "pressed Image Playground's Done (\(attempt))" : "no Image Playground")
                _ = await waitFor(8) { intelligence.session == nil }
            }
            reportIntelligence("cover used", "on take \(index) from Image Playground: \(take.coverURL?.path ?? "not saved")")
            try? await Task.sleep(for: .seconds(2))
            if let snapshot = value(after: "--ui-demo-snapshot") {
                snapshotStudio(to: snapshot.replacingOccurrences(of: ".png", with: "-after.png"))
            }
            return
        }
        try? await Task.sleep(for: .seconds(6))
        guard let image = TakeCoverFile.load(URL(filePath: path), maxPixelSize: TakeCoverFile.maximumSide),
              let candidate = await artist.adopt(playgroundImage: image) else {
            return reportIntelligence("cover playground", "couldn't read \(path)")
        }
        session.selection = candidate.id
        intelligence.use(candidate)
        reportIntelligence("cover used", "on take \(index) from Image Playground: \(take.coverURL?.lastPathComponent ?? "not saved")")
        _ = await waitFor(8) { intelligence.session == nil }
    }

    /// Briefs across styles for `--ui-demo-cover-gallery`.
    private static let galleryBriefs: [(String, String, [String])] = [
        ("synthwave", "synthwave track with pulsing bass arpeggios and gated snare", ["synth", "electronic", "driving"]),
        ("lofi-jazz", "warm piano, brushed snare, a rainy Sunday afternoon", ["lofi", "jazz"]),
        ("cinematic", "slow strings rising over a low choir, a hero's homecoming", ["cinematic", "orchestral"]),
        ("ambient", "glassy pads drifting over a slow tape-warped drone", ["ambient"]),
        ("rock", "distorted guitars and pounding drums, a storm on the highway", ["rock"]),
        ("folk", "fingerpicked acoustic guitar and harmonica on a summer porch", ["folk", "acoustic"]),
        ("hip-hop", "dusty boom bap beat with a muted trumpet sample at midnight", ["hip-hop"]),
        ("pop", "bright synth pop about falling in love at a summer festival", ["pop"]),
        ("space", "cosmic techno pulse, drifting between planets", ["techno", "space"]),
    ]

    /// Lays out the four source-sleeve compositions for each gallery brief into a temporary folder, with the real art
    /// direction.
    @MainActor private static func pressGallery() async {
        let folder = FileManager.default.temporaryDirectory.appending(path: "Cantis-Audit-Cover-Gallery-\(UUID())", directoryHint: .isDirectory)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let engine = CoverEngine.automatic
        for (index, item) in galleryBriefs.enumerated() {
            let brief = CoverBrief(description: item.1, tags: item.2, title: item.1)
            let started = Date.now
            let spec: CoverSpec
            do { spec = try await engine.direct(brief, .none) } catch {
                reportIntelligence("gallery \(item.0)", "direction failed: \(error.localizedDescription)")
                continue
            }
            let seconds = Date.now.timeIntervalSince(started)
            let base = CoverArtist.seed(for: brief, round: 0)
            for variant in 0..<CoverArtist.candidateCount {
                let seed = base &+ UInt64(variant) &* 0x9E37_79B9_7F4A_7C15
                guard let image = await Task.detached(priority: .userInitiated) { CoverPress.render(spec, seed: seed, variant: variant) }.value
                else { continue }
                let url = folder.appending(path: String(format: "%02d-%@-%d.jpg", index, item.0, variant))
                if let written = try? TakeCoverFile.write(image, in: folder) { try? FileManager.default.moveItem(at: written, to: url) }
            }
            reportIntelligence("gallery \(item.0)", describeSpec(spec) + String(format: " directed in %.1f s", seconds))
        }
        reportIntelligence("gallery folder", folder.path)
    }

    private static func describeSpec(_ spec: CoverSpec?) -> String {
        guard let spec else { return "none" }
        return "\(spec.motif.rawValue)/\(spec.composition.rawValue)/\(spec.palette.rawValue)/\(spec.texture.rawValue)/\(spec.mood.rawValue) \"\(spec.caption)\""
    }

    private static func describe(_ availability: IntelligenceAvailability) -> String {
        switch availability {
        case .available: "available"
        case .unavailable(let issue): "unavailable (\(issue.kind.rawValue))"
        }
    }

    private static func describe(_ capability: CoverArtist.Capability) -> String {
        switch capability {
        case .unknown: "unknown"
        case .automatic: "automatic"
        case .playground: "playground"
        case .unavailable(let issue): "unavailable (\(issue.kind.rawValue))"
        }
    }

    @MainActor static func open(_ page: String?, sidebar: SidebarViewModel, history: HistoryViewModel) {
        switch page {
        case "compose": sidebar.selectedSection = .generate
        case "record": sidebar.selectedSection = .record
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

    /// `--ui-demo-sounds-shelf`: the seeded Sounds page stays on its shelf of sounds instead of opening the first.
    static var keepsSoundShelf: Bool { has("--ui-demo-sounds-shelf") }

    /// `--ui-demo-open-sound <n>`: the seeded Sounds page opens its nth sound (1 by default).
    static var openedSound: Int { value(after: "--ui-demo-open-sound").flatMap(Int.init).map { max($0 - 1, 0) } ?? 0 }

    /// `--ui-demo-compare`: the seeded Sounds page opens its listening comparison.
    static var opensComparison: Bool { has("--ui-demo-compare") }

    /// `--ui-demo-missing-model <turbo|sft|base>`: the training panel treats that model as not set up.
    static var missingModel: DiTVariant? { value(after: "--ui-demo-missing-model").flatMap(DiTVariant.init(rawValue:)) }

    /// `--ui-demo-replace <turbo|sft|base>`: with a paused run, chooses that model and asks to replace the run.
    static var replacementModel: DiTVariant? { value(after: "--ui-demo-replace").flatMap(DiTVariant.init(rawValue:)) }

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

    /// `--ui-demo-window-height <points>`: a taller (or shorter) studio window, kept on screen.
    /// The view of the embedded Image Playground host, searched depth first, each view once.
    @MainActor private static func playgroundHost(in view: NSView) -> NSView? {
        if view.nextResponder is ImagePlaygroundSurface.Host { return view }
        for subview in view.subviews {
            if let found = playgroundHost(in: subview) { return found }
        }
        return nil
    }

    /// Where Image Playground's Done is: whether the embedded controller's bottom-trailing corner, where its Done
    /// sits, is inside what the window shows without scrolling.
    @MainActor private static func reportPlaygroundReach() {
        guard let window = NSApplication.shared.windows.first(where: { $0.isVisible && $0.title != "" }),
              let content = window.contentView else { return }
        guard let view = playgroundHost(in: content) else { return reportIntelligence("cover playground reach", "no Image Playground") }
        let size = ImagePlaygroundSurface.macSize
        // Done is about 60 × 28 pt, 20 pt in from the trailing and bottom edges (measured on macOS 27.2).
        let done = CGRect(x: size.width - 80, y: view.isFlipped ? size.height - 48 : 20, width: 60, height: 28)
        let visible = view.visibleRect
        let frame = view.convert(view.bounds, to: nil)
        reportIntelligence("cover playground reach", "window \(Int(content.bounds.width))×\(Int(content.bounds.height)) generator at x=\(Int(frame.minX)) y=\(Int(content.bounds.height - frame.maxY)) shows \(Int(visible.width))×\(Int(visible.height)) of \(Int(size.width))×\(Int(size.height)); Done \(visible.contains(done) ? "in view" : "out of view")")
    }

    /// `--ui-demo-cover-press-done`: presses Image Playground's own Done through accessibility, as a click would, so
    /// a real drawing comes back through its delegate without a pointer.
    @MainActor private static func pressPlaygroundDone() -> Bool {
        guard let window = NSApplication.shared.windows.first(where: { $0.isVisible && $0.title != "" }),
              let content = window.contentView else { return false }
        guard let root = playgroundHost(in: content) else { return false }
        var labels: [String] = []
        func press(_ node: Any, depth: Int) -> Bool {
            guard depth < 60, let element = node as? NSAccessibilityProtocol else { return false }
            let label = element.accessibilityLabel() ?? element.accessibilityTitle() ?? ""
            if !label.isEmpty { labels.append(label) }
            if label == "Done", element.accessibilityPerformPress() { return true }
            for child in element.accessibilityChildren() ?? [] where press(child, depth: depth + 1) { return true }
            if let view = node as? NSView {
                for subview in view.subviews where press(subview, depth: depth + 1) { return true }
            }
            return false
        }
        if press(root, depth: 0) { return true }
        // No accessibility tree in process: click where Done sits instead, posting the press and release to the
        // application's queue like hardware events.
        let size = ImagePlaygroundSurface.macSize
        let point = root.convert(NSPoint(x: size.width - 50, y: root.isFlipped ? size.height - 34 : 34), to: nil)
        let hit = window.contentView?.superview?.hitTest(point)
        reportIntelligence("cover playground click", "at \(Int(point.x)),\(Int(point.y)) on \(hit.map { String(describing: type(of: $0)) } ?? "nothing")")
        for (type, pressure) in [(NSEvent.EventType.leftMouseDown, Float(1)), (.leftMouseUp, 0)] {
            if let event = NSEvent.mouseEvent(with: type, location: point, modifierFlags: [],
                                              timestamp: ProcessInfo.processInfo.systemUptime,
                                              windowNumber: window.windowNumber, context: nil, eventNumber: 0,
                                              clickCount: 1, pressure: pressure) {
                NSApp.postEvent(event, atStart: false)
            }
        }
        return true
    }

    /// `--ui-demo-snapshot <path>`: draws the studio window's content into a PNG, for checking a layout when the screen
    /// can't be captured (it is locked, or the window is behind others). Image Playground draws in another process,
    /// so its area comes out blank.
    @MainActor private static func snapshotStudio(to path: String) {
        guard let window = NSApplication.shared.windows.first(where: { $0.isVisible && $0.title != "" }),
              let content = window.contentView?.superview ?? window.contentView,
              let rep = content.bitmapImageRepForCachingDisplay(in: content.bounds) else { return }
        content.cacheDisplay(in: content.bounds, to: rep)
        guard let data = rep.representation(using: .png, properties: [:]) else { return }
        try? data.write(to: URL(filePath: path))
        reportIntelligence("snapshot", path)
    }

    @MainActor private static func resizeStudio(height: Double) {
        guard let window = NSApplication.shared.windows.first(where: { $0.isVisible && $0.contentView != nil && $0.title != "" })
                ?? NSApplication.shared.windows.first else { return }
        var frame = window.frame
        let limit = window.screen.map { Double($0.visibleFrame.height) } ?? height
        frame.origin.y += frame.size.height - min(max(height, window.minSize.height), limit)
        frame.size.height = min(max(height, window.minSize.height), limit)
        if let screen = window.screen?.visibleFrame { frame.origin.y = max(screen.minY, frame.origin.y) }
        window.setFrame(frame, display: true)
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
