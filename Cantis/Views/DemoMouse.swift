import AppKit
import SwiftUI
import UniformTypeIdentifiers

#if DEBUG

/// Debug only: `--ui-demo-mouse <step>` delivers genuine mouse events to the studio's own window, so hover tracking,
/// the cells' click and double-click gestures and the Library drag gesture all receive real `NSEvent`s. Nothing
/// outside the process posts anything, so no Accessibility permission is needed. The flag can be repeated; steps
/// run in order, 1.5 s apart, after every other demo step. Each prints a `MOUSE CHECK <step>: PASS|FAIL` line.
///
/// - `hover:<take|recording|version|preset|tab>:<n>`: the pointer moves onto the cell, rests, then moves off.
/// - `click:<take|recording|tab>:<n>`: one click. For a take or recording it must select without playing.
/// - `click:button:create-first-track`: presses empty Library's Create first track, which opens Compose.
/// - `click:toolbar:<activity|player|settings>`: presses the Activity pill, Show player or Settings.
/// - `dragwindow:<dx>,<dy>`: drags the window by its empty title bar, checks it moved, then puts it back.
/// - `doubleclick:<take|recording>:<n>`: two clicks inside the double-click interval. The cell must play.
/// - `drag:<take|recording>:<n>:<dx>,<dy>`: presses on the cell and drags by (dx, dy) points (y grows down) in
///   small steps 16 ms apart, then releases. The drag must open an AppKit dragging session.
/// - `drag:<take|recording>:<n>:<kind>:<m>`: drags the cell onto another named cell, such as `tab:mix` or
///   `recording:2`, and releases there. The check lists what the drop targets under the drag were asked.
/// - `dragover:<kind>:<name>` and `dropon:<kind>:<name>`: a Library drag (the first take, else the first recording)
///   arrives on a cell the way a drag session delivers it, rests past the spring-load dwell, then leaves or is let
///   go. The cell is a tab or a drop target: `drop:mix-page`, `drop:mix-lanes`, `drop:compose-source audio` or
///   `drop:compose-reference clip`. The check names the view AppKit picks as the destination and what the drop did.
///   See `dragOnto`.
/// - `page:<compose|sounds|library|recordings|mix|cover>`: opens a page between steps.
///
/// Tabs are named `compose`, `sounds`, `library` and `mix`, or numbered from 0 in toolbar order. A `click` or
/// `doubleclick` step ending in `:caption` aims at the cell's title instead of its centre: a recording's whole
/// sleeve is its Play button. Every press is preceded by the pointer moving onto the spot.
///
/// What is synthesized and how it travels:
/// - Clicks and drags are posted to the application's event queue with `NSApp.postEvent`, so they arrive through
///   `NSApplication.sendEvent` and `NSWindow.sendEvent` like hardware events, and become `NSApp.currentEvent`.
/// - A demo launch never activates the app, so the window is never key, and AppKit treats every press in an
///   inactive window as the click that activates it, which views do not receive. In mouse mode the studio's views
///   accept that click (`allowsWindowActivationEvents`), which is what a press in an active window gets anyway.
///   That allowance covers the page content only, not the toolbar, so toolbar checks show the toolbar's own
///   handling of an inactive window's first click. Each check line says whether the view under the press takes it.
/// - A drag session follows the posted drag events: AppKit reports its movement and its end at the posted points.
///   The drop targets under those points are mostly not consulted, so a synthesized drag does not land a drop.
/// - SwiftUI tracks hover through an `NSTrackingArea` on its hosting view. AppKit only generates a tracking area's
///   entered, moved and exited events for pointer movement the window server reports, and sends them to the area's
///   owner. So a hover step builds those events, bound to the areas under the pointer, and sends them to the owners
///   as AppKit would.
@MainActor enum DemoMouse {
    static var isEnabled: Bool { ProcessInfo.processInfo.arguments.contains("--ui-demo-mouse") }

    /// Steps, one per `--ui-demo-mouse` flag.
    static var steps: [String] {
        let arguments = ProcessInfo.processInfo.arguments
        return arguments.indices.dropLast().filter { arguments[$0] == "--ui-demo-mouse" }.map { arguments[$0 + 1] }
    }

    // MARK: Cells

    private final class WeakView { weak var view: NSView?; init(_ view: NSView) { self.view = view } }
    private static var anchors: [String: WeakView] = [:]
    /// Every hovered state each cell has reported, in order.
    private static var hoverHistory: [String: [Bool]] = [:]

    static func register(_ view: NSView, for key: String) { anchors[key] = WeakView(view) }

    /// A cell reports its own hovered state, as its pointer handler set it.
    static func noteHover(_ key: String?, _ hovered: Bool) {
        guard let key else { return }
        hoverHistory[key, default: []].append(hovered)
    }

    /// Each toolbar tab's name in steps (`tab:mix`) and its place in the toolbar.
    private static let tabNames: [String: Int] = {
        let names: [SidebarSection: String] = [.generate: "compose", .record: "record", .soundLibrary: "sounds",
                                               .history: "library", .musicEditor: "mix"]
        return Dictionary(uniqueKeysWithValues: SidebarSection.destinations.enumerated().compactMap { index, section in
            names[section].map { ($0, index) }
        })
    }()

    /// The cell key the toolbar tab for `section` registers under.
    private static func tabKey(_ section: SidebarSection) -> String {
        "tab:\(SidebarSection.destinations.firstIndex(of: section) ?? -1)"
    }

    /// `take:1`, `tab:mix` → the key the cell registered under.
    private static func key(_ kind: Substring, _ name: Substring) -> String {
        if kind == "tab", let index = tabNames[String(name)] { return "tab:\(index)" }
        return "\(kind):\(name)"
    }

    /// The cell's view and a point on it in window coordinates: its centre, or with `caption`, 12 pt above its
    /// bottom edge, where a take's or recording's title sits.
    private static func locate(_ key: String, caption: Bool = false) -> (view: NSView, window: NSWindow, point: NSPoint)? {
        guard let view = anchors[key]?.view, let window = view.window else { return nil }
        let bounds = view.bounds
        let y = caption ? (view.isFlipped ? bounds.maxY - 12 : bounds.minY + 12) : bounds.midY
        return (view, window, view.convert(NSPoint(x: bounds.midX, y: y), to: nil))
    }

    // MARK: Events

    private static var eventNumber = 0

    private static func event(_ type: NSEvent.EventType, at point: NSPoint, in window: NSWindow,
                              clicks: Int = 0, pressure: Float = 0) -> NSEvent? {
        eventNumber += 1
        return NSEvent.mouseEvent(with: type, location: point, modifierFlags: [],
                                  timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                                  context: nil, eventNumber: eventNumber, clickCount: clicks, pressure: pressure)
    }

    private static func post(_ type: NSEvent.EventType, at point: NSPoint, in window: NSWindow,
                             clicks: Int = 0, pressure: Float = 0) {
        guard let event = event(type, at: point, in: window, clicks: clicks, pressure: pressure) else { return }
        NSApp.postEvent(event, atStart: false)
    }

    /// The pointer moves to `point`. As AppKit does for movement the window server reports, every tracking area the
    /// pointer leaves gets `mouseExited`, every one it enters gets `mouseEntered`, and every one it is inside that
    /// asks for movement gets `mouseMoved`, each sent to the area's owner. SwiftUI's hosting views only treat the
    /// pointer as inside after `mouseEntered`, so movement alone would not hover anything.
    private static var insideAreas: [(area: NSTrackingArea, owner: NSResponder)] = []
    private static func move(to point: NSPoint, in window: NSWindow) {
        guard let frame = window.contentView?.superview else { return }
        var inside: [(area: NSTrackingArea, owner: NSResponder)] = []
        var view = frame.hitTest(point)
        while let current = view {
            let local = current.convert(point, from: nil)
            for area in current.trackingAreas
            where (area.options.contains(.inVisibleRect) ? current.visibleRect : area.rect).contains(local)
                && !area.options.isDisjoint(with: [.mouseMoved, .mouseEnteredAndExited]) {
                if let owner = area.owner as? NSResponder { inside.append((area, owner)) }
            }
            view = current.superview
        }
        func enterExit(_ type: NSEvent.EventType, _ area: NSTrackingArea) -> NSEvent? {
            eventNumber += 1
            return NSEvent.enterExitEvent(with: type, location: point, modifierFlags: [],
                                          timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                                          context: nil, eventNumber: eventNumber,
                                          trackingNumber: Int(bitPattern: Unmanaged.passUnretained(area).toOpaque()),
                                          userData: nil)
        }
        for old in insideAreas where !inside.contains(where: { $0.area === old.area })
            && old.area.options.contains(.mouseEnteredAndExited) {
            if let event = enterExit(.mouseExited, old.area) { old.owner.mouseExited(with: event) }
        }
        for new in inside where !insideAreas.contains(where: { $0.area === new.area })
            && new.area.options.contains(.mouseEnteredAndExited) {
            if let event = enterExit(.mouseEntered, new.area) { new.owner.mouseEntered(with: event) }
        }
        for new in inside where new.area.options.contains(.mouseMoved) {
            if let event = event(.mouseMoved, at: point, in: window) { new.owner.mouseMoved(with: event) }
        }
        insideAreas = inside
    }

    private static func pause(_ milliseconds: Int) async { try? await Task.sleep(for: .milliseconds(milliseconds)) }

    /// The pointer arrives, rests briefly as a hand does, then presses `count` times inside the double-click interval.
    /// Returns how the presses travelled.
    @discardableResult
    private static func click(at point: NSPoint, in window: NSWindow, count: Int) async -> String {
        move(to: point, in: window)
        await pause(250)
        // NSWindow hands a press in a window that is not key to the view under it only if that view accepts the
        // window's first click; otherwise the press only activates the window. Record which happened.
        let hit = window.contentView?.superview?.hitTest(point)
        let accepts = hit?.acceptsFirstMouse(for: event(.leftMouseDown, at: point, in: window, clicks: 1, pressure: 1)) ?? false
        for clicks in 1...count {
            post(.leftMouseDown, at: point, in: window, clicks: clicks, pressure: 1)
            await pause(55)
            post(.leftMouseUp, at: point, in: window, clicks: clicks)
            if clicks < count { await pause(90) }
        }
        let view = hit.map { String(describing: type(of: $0)).components(separatedBy: "<").first ?? "" } ?? "nothing"
        return "posted to the app's event queue, landing on \(view), which \(accepts ? "takes" : "declines") an inactive window's first click"
    }

    // MARK: Drag sessions

    struct DragRecord {
        var began: NSPoint?
        var types: [String] = []
        var outsideMask: NSDragOperation = []
        var moves = 0
        var ended: (point: NSPoint, operation: NSDragOperation)?
    }

    private(set) static var drag = DragRecord()

    static func dragBegan(at point: NSPoint, types: [NSPasteboard.PasteboardType], outsideMask: NSDragOperation) {
        drag.began = point
        drag.types = types.map(\.rawValue)
        drag.outsideMask = outsideMask
        say("drag session began at \(describe(point)), outside-app mask \(describe(outsideMask))")
    }

    static func dragMoved() { drag.moves += 1 }

    /// What the drop targets under the drag did, in order, without repeats.
    private static var dropCalls: [String] = []
    static func noteDrop(_ call: String) {
        if dropCalls.last != call { dropCalls.append(call) }
    }

    static func dragEnded(at point: NSPoint, operation: NSDragOperation) {
        drag.ended = (point, operation)
        say("drag session ended at \(describe(point)) with operation \(describe(operation)) after \(drag.moves) moves")
    }

    // MARK: Running steps

    struct Models {
        let sidebar: SidebarViewModel
        let history: HistoryViewModel
        let recordings: RecordingLibraryViewModel
        let editor: MusicEditorViewModel
        let player: PlayerViewModel
        let draft: GenerationViewModel
    }

    static func run(_ models: Models) async {
        guard isEnabled else { return }
        models.player.volume = 0
        for step in steps {
            await pause(1500)
            await run(step, models)
        }
        await pause(1500)
        say("steps finished")
    }

    private static func run(_ step: String, _ models: Models) async {
        let parts = step.split(separator: ":")
        if parts.first == "dragwindow", parts.count == 2 { return await dragWindow(step, offset: parts[1]) }
        if parts.first == "page", parts.count == 2 { return open(String(parts[1]), models) }
        guard parts.count >= 3 else { return report(step, false, "unreadable step") }
        let action = parts[0], kind = parts[1], cellKey = key(kind, parts[2])
        guard let cell = locate(cellKey, caption: parts.last == "caption") else {
            return report(step, false, "\(cellKey) is not on screen")
        }
        say("\(step) at \(describe(cell.point))")
        switch action {
        case "hover":
            let before = hoverHistory[cellKey]?.count ?? 0
            move(to: cell.point, in: cell.window)
            await pause(1400)
            let on = hoverHistory[cellKey]?.dropFirst(before).contains(true) == true
            say("\(step) resting")
            move(to: NSPoint(x: 4, y: 4), in: cell.window)
            await pause(500)
            let off = hoverHistory[cellKey]?.last == false
            report(step, on && off, "hovered \(on ? "turned on" : "never turned on") from mouseMoved in, \(off ? "turned off" : "still on") after mouseMoved out")
        case "click", "doubleclick":
            let count = action == "click" ? 1 : 2
            let wasPlaying = models.player.isPlaying
            toolbarBefore = (models.sidebar.showPlayer, NSApp.windows.filter(\.isVisible).count)
            toolbarControl = String(parts[2])
            // Every change of the player's playing state during the presses, so a play that a second click
            // undoes shows up even when the end state looks right.
            let start = Date()
            var timeline: [String] = []
            let sampler = Task { @MainActor in
                var last = models.player.isPlaying
                while !Task.isCancelled {
                    if models.player.isPlaying != last {
                        last = models.player.isPlaying
                        timeline.append("\(last ? "playing" : "stopped") at \(Int(Date().timeIntervalSince(start) * 1000)) ms")
                    }
                    try? await Task.sleep(for: .milliseconds(5))
                }
            }
            let route = await click(at: cell.point, in: cell.window, count: count)
            await pause(700)
            sampler.cancel()
            let changes = timeline.isEmpty ? "player unchanged" : "player " + timeline.joined(separator: ", ")
            let index = Int(parts[2]) ?? Int(cellKey.split(separator: ":").last ?? "")
            let result = clickResult(kind: kind, index: index, count: count, wasPlaying: wasPlaying, models)
            let interrupted = timeline.count > 1 && timeline.last?.hasPrefix("playing") == true
            report(step, result.0 && !interrupted, result.1 + "; " + changes + "; " + route)
        case "drag":
            await drag(step, cell: cell, rest: parts.dropFirst(3), models)
        case "dragover", "dropon":
            await dragOnto(step, cell: cell, drop: action == "dropon", models)
        default:
            report(step, false, "unknown action")
        }
    }

    /// `page:<name>`: opens a page between steps, as its tab does. `cover` opens Compose on a cover, whose source slot
    /// takes a dropped clip.
    private static func open(_ page: String, _ models: Models) {
        switch page {
        case "cover":
            models.draft.mode = .cover
            models.draft.sourceAudioURL = nil
            models.sidebar.open(.audioToAudio, in: models.draft)
        default:
            DemoDriver.open(page, sidebar: models.sidebar, history: models.history)
        }
        say("opened \(page)")
    }

    private static func clickResult(kind: Substring, index: Int?, count: Int, wasPlaying: Bool,
                                    _ models: Models) -> (Bool, String) {
        let player = models.player
        switch kind {
        case "take":
            guard let index, models.history.tracks.indices.contains(index) else { return (false, "no such take") }
            let track = models.history.tracks[index]
            let selected = models.history.selectedTrack?.id == track.id
            let playing = player.isPlaying && player.loadedTrack?.id == track.id
            let state = "selected \(selected), player \(playing ? "playing it" : player.isPlaying ? "playing another" : "not playing")"
            return count == 1 ? (selected && !playing && !wasPlaying, state) : (selected && playing, state)
        case "recording":
            guard let index, models.recordings.recordings.indices.contains(index) else { return (false, "no such recording") }
            let recording = models.recordings.recordings[index]
            let selected = models.recordings.selectedID == recording.id
            let playing = player.isPlaying && player.loadedPath == models.recordings.url(for: recording).path
            let state = "selected \(selected), player \(playing ? "playing it" : "not playing it")"
            return count == 1 ? (selected && !playing, state) : (selected && playing, state)
        case "toolbar":
            return toolbarResult(models)
        case "button":
            return (models.sidebar.selectedSection?.destination == .generate, "page \(models.sidebar.selectedSection?.rawValue ?? "none") after the press")
        case "tab":
            let page = models.sidebar.selectedSection?.destination
            let expected = index.flatMap { SidebarSection.destinations.indices.contains($0) ? SidebarSection.destinations[$0] : nil }
            return (page != nil && page == expected, "page \(page?.rawValue ?? "none")")
        default:
            return (false, "clicks are not checked for \(kind)")
        }
    }

    /// What a toolbar control's press should have done, checked against the state it changes.
    private static var toolbarBefore: (showPlayer: Bool, windows: Int) = (false, 0)
    private static var toolbarControl = ""

    private static func toolbarResult(_ models: Models) -> (Bool, String) {
        let visible = NSApp.windows.filter(\.isVisible)
        switch toolbarControl {
        case "activity":
            let popover = visible.contains { String(describing: type(of: $0)).contains("Popover") }
            return (popover, popover ? "Activity popover open" : "no Activity popover")
        case "player":
            let toggled = models.sidebar.showPlayer != toolbarBefore.showPlayer
            return (toggled, "player panel \(toolbarBefore.showPlayer ? "shown" : "hidden") → \(models.sidebar.showPlayer ? "shown" : "hidden")")
        case "settings":
            let settings = visible.contains { $0.identifier?.rawValue.localizedCaseInsensitiveContains("settings") == true }
            return (settings, settings ? "Settings window open" : "no Settings window; \(visible.count) windows visible")
        default:
            return (false, "unknown toolbar control")
        }
    }

    /// `dragwindow:<dx>,<dy>`: presses on empty title bar between the window controls and the tabs and drags.
    private static func dragWindow(_ step: String, offset: Substring) async {
        guard let window = NSApp.windows.first(where: { $0.isVisible && $0.identifier?.rawValue.hasPrefix(CantisApp.studioWindowID) == true }),
              let parts = Optional(offset.split(separator: ",")), parts.count == 2,
              let dx = Double(parts[0]), let dy = Double(parts[1]) else { return report(step, false, "no studio window or unreadable offset") }
        let start = NSPoint(x: 300, y: window.frame.height - 26)
        let hitView = window.contentView?.superview?.hitTest(start)
        let hit = hitView.map { String(describing: type(of: $0)).components(separatedBy: "<").first ?? "" } ?? "nothing"
        // AppKit starts a window drag only where the view under the press allows it, then hands the drag to the
        // window server, which follows the hardware pointer. Posted drag events cannot move the window, so the
        // check also reports that precondition.
        let canMove = hitView?.mouseDownCanMoveWindow ?? false
        let before = window.frame.origin
        move(to: start, in: window)
        await pause(250)
        post(.leftMouseDown, at: start, in: window, clicks: 1, pressure: 1)
        await pause(90)
        for index in 1...16 {
            let t = CGFloat(index) / 16
            post(.leftMouseDragged, at: NSPoint(x: start.x + dx * t, y: start.y - dy * t), in: window, clicks: 1, pressure: 1)
            await pause(16)
        }
        post(.leftMouseUp, at: NSPoint(x: start.x + dx, y: start.y - dy), in: window, clicks: 1)
        await pause(800)
        let after = window.frame.origin
        let moved = (after.x - before.x, before.y - after.y)
        report(step, abs(moved.0 - dx) < 2 && abs(moved.1 - dy) < 2,
               "pressed on \(hit) at \(describe(start)), which \(canMove ? "lets" : "does not let") a press move the window; window moved by (\(Int(moved.0)), \(Int(moved.1)))")
        if moved.0 != 0 || moved.1 != 0 { window.setFrameOrigin(before) }
    }

    private static func drag(_ step: String, cell: (view: NSView, window: NSWindow, point: NSPoint),
                             rest: ArraySlice<Substring>, _ models: Models) async {
        let window = cell.window
        var target = cell.point
        var targetTab: Int?
        if rest.count == 2, let first = rest.first, Double(first.split(separator: ",").first ?? "") == nil {
            let targetKey = key(first, rest.last!)
            guard let found = locate(targetKey) else { return report(step, false, "\(targetKey) is not on screen") }
            target = found.point
            if first == "tab" { targetTab = Int(targetKey.dropFirst(4)) }
        } else if let offset = rest.first?.split(separator: ","), offset.count == 2,
                  let dx = Double(offset[0]), let dy = Double(offset[1]) {
            target = NSPoint(x: cell.point.x + dx, y: cell.point.y - dy)
        } else {
            return report(step, false, "unreadable drag")
        }
        drag = DragRecord()
        dropCalls = []
        let selection = models.history.selectedTrack?.id
        let recordingSelection = models.recordings.selectedID
        let lanes = models.editor.session.tracks.count

        move(to: cell.point, in: window)
        await pause(250)
        post(.leftMouseDown, at: cell.point, in: window, clicks: 1, pressure: 1)
        await pause(90)
        let distance = hypot(target.x - cell.point.x, target.y - cell.point.y)
        let count = max(8, Int(distance / 7))
        for index in 1...count {
            let t = CGFloat(index) / CGFloat(count)
            post(.leftMouseDragged, at: NSPoint(x: cell.point.x + (target.x - cell.point.x) * t,
                                                y: cell.point.y + (target.y - cell.point.y) * t),
                 in: window, clicks: 1, pressure: 1)
            await pause(16)
        }
        // Rest on the target, as a hand does before letting go.
        for _ in 0..<12 {
            post(.leftMouseDragged, at: target, in: window, clicks: 1, pressure: 1)
            await pause(50)
        }
        say("\(step) releasing at \(describe(target))")
        post(.leftMouseUp, at: target, in: window, clicks: 1)
        await pause(600)
        // The pointer is where the drag was let go, which the window server would report with the next movement.
        let sourceKey = anchors.first { $0.value.view === cell.view }?.key
        move(to: target, in: window)
        await pause(600)

        var notes: [String] = []
        var passed = true
        if let began = drag.began {
            notes.append("session began at \(describe(began))")
        } else {
            passed = false
            notes.append("no dragging session began")
        }
        let promise = drag.types.contains { $0.contains("promise") || $0.contains("NSFilePromise") }
        let library = drag.types.contains("app.aer.cantis.library-item")
        passed = passed && promise && library && drag.outsideMask == .copy
        notes.append("pasteboard \(promise ? "has" : "lacks") the file promise and \(library ? "has" : "lacks") the private library type")
        notes.append("outside-app mask \(describe(drag.outsideMask))")
        if let ended = drag.ended {
            notes.append("ended with \(describe(ended.operation)) after \(drag.moves) moves")
        } else {
            passed = false
            notes.append("session never ended")
        }
        notes.append(dropCalls.isEmpty ? "no drop target saw the drag" : "drop targets: " + dropCalls.joined(separator: ", "))
        if let sourceKey {
            let cleared = hoverHistory[sourceKey]?.last != true
            passed = passed && cleared
            notes.append(cleared ? "source hover cleared" : "source still hovered")
        }
        let unchanged = models.history.selectedTrack?.id == selection && models.recordings.selectedID == recordingSelection
        passed = passed && unchanged
        notes.append(unchanged ? "selection unchanged" : "selection changed")
        if targetTab == 3 {
            let added = models.editor.session.tracks.count == lanes + 1
            let onMix = models.sidebar.selectedSection == .musicEditor
            passed = passed && added && onMix
            notes.append("lanes \(lanes) → \(models.editor.session.tracks.count), page \(models.sidebar.selectedSection?.rawValue ?? "none")")
        }
        report(step, passed, notes.joined(separator: "; "))
    }

    // MARK: Drop targets

    /// `dragover:` and `dropon:` steps. A posted drag does not reach drop targets: once AppKit's drag session starts,
    /// the window server follows the hardware pointer, not posted events. So this check takes the session's part.
    /// It writes the item a Library drag writes to the drag pasteboard, asks the window which view AppKit's drag
    /// tracking makes the destination at the cell's centre, using AppKit's own lookup, and sends that view the
    /// entered, updated and (for `dropon`) perform calls a session sends, resting 0.9 s in between, longer than the
    /// spring-load dwell. Only the dragging info is synthetic; hit testing, SwiftUI's drop handling and the delegate
    /// are the real ones. This is the path the Mix tab failed on: SwiftUI refused the real pasteboard item.
    private static func dragOnto(_ step: String, cell: (view: NSView, window: NSWindow, point: NSPoint),
                                 drop: Bool, _ models: Models) async {
        let window = cell.window
        guard let item = libraryItem(models) else { return report(step, false, "no take or recording to drag") }
        let pasteboard = NSPasteboard(name: .drag)
        pasteboard.clearContents()
        pasteboard.writeObjects([item])
        sequence += 1
        let info = DemoDraggingInfo(window: window, location: cell.point, pasteboard: pasteboard, sequence: sequence)
        guard let destination = dragDestination(in: window, for: info) else {
            return report(step, false, "AppKit's drag tracking finds no destination at \(describe(cell.point))")
        }
        var notes: [String] = []
        let frame = destination.convert(destination.bounds, to: nil)
        let cellFrame = cell.view.convert(cell.view.bounds, to: nil)
        // The destination must be the cell's own, not the window or a neighbour.
        let own = cellFrame.insetBy(dx: -2, dy: -2).contains(frame)
        let registered = destination.registeredDraggedTypes.compactMap { UTType($0.rawValue) }
        let matching = (pasteboard.types ?? []).filter { type in
            UTType(type.rawValue).map { pasted in registered.contains { pasted.conforms(to: $0) } } ?? false
        }
        notes.append("AppKit's destination is \(name(destination)) at \(describe(frame)), \(own ? "the cell's own" : "NOT the cell's")")
        notes.append("registered for \(registered.map(\.identifier).joined(separator: ", ")), which \(item.source.lastPathComponent)'s drag matches with \(matching.contains(.init(UTType.libraryItem.identifier)) ? "the private library type" : matching.isEmpty ? "nothing" : "only \(matching.map(\.rawValue))")")
        guard let target = destination as? NSDraggingDestination else {
            return report(step, false, notes.joined(separator: "; ") + "; it is not a dragging destination")
        }
        dropCalls = []
        let lanes = models.editor.session.tracks.count
        let slots = (models.draft.sourceAudioURL, models.draft.referAudioURL)
        let entered = target.draggingEntered?(info) ?? []
        // AppKit keeps updating a destination while the pointer rests on it.
        for _ in 0..<18 {
            _ = target.draggingUpdated?(info)
            await pause(50)
        }
        let operation = target.draggingUpdated?(info) ?? []
        let page = models.sidebar.selectedSection
        var performed = false
        if drop {
            if target.prepareForDragOperation?(info) ?? true {
                performed = target.performDragOperation?(info) ?? false
                target.concludeDragOperation?(info)
            }
        } else {
            target.draggingExited?(info)
        }
        target.draggingEnded?(info)
        pasteboard.clearContents()
        await pause(600)
        notes.append("entered with \(describe(entered)), resting on \(describe(operation))")
        notes.append("delegate: " + (dropCalls.isEmpty ? "never asked" : dropCalls.joined(separator: ", ")))
        notes.append("page after resting \(page?.rawValue ?? "none")")
        var passed = own && !matching.isEmpty && dropCalls.contains("validated") && dropCalls.contains("entered")
        let cellKey = anchors.first { $0.value.view === cell.view }?.key ?? ""
        if cellKey == tabKey(.musicEditor) {
            passed = passed && operation == .copy && page == .musicEditor && dropCalls.contains("marked Mix")
        } else if cellKey == tabKey(.generate) {
            // Compose only opens; it offers no operation, so letting go there returns the sleeve.
            passed = passed && operation.isEmpty && page?.destination == .generate && dropCalls.contains("marked Compose")
        } else {
            passed = passed && operation == .copy
        }
        if drop {
            notes.append("drop \(performed ? "taken" : "refused")")
            if cellKey == tabKey(.musicEditor) || cellKey.hasPrefix("drop:mix-") {
                let added = await waitFor { models.editor.session.tracks.count == lanes + 1 }
                passed = passed && performed && added && models.sidebar.selectedSection == .musicEditor
                notes.append("lanes \(lanes) → \(models.editor.session.tracks.count), last \"\(models.editor.session.tracks.last?.name ?? "none")\", page \(models.sidebar.selectedSection?.rawValue ?? "none")")
            } else if cellKey.hasPrefix("drop:compose-") {
                let filled = await waitFor { (models.draft.sourceAudioURL, models.draft.referAudioURL) != slots }
                passed = passed && performed && filled
                notes.append("slot holds \((cellKey.contains("source") ? models.draft.sourceAudioURL : models.draft.referAudioURL)?.lastPathComponent ?? "nothing")")
            } else {
                passed = passed && performed
            }
        }
        report(step, passed, notes.joined(separator: "; "))
    }

    private static var sequence = 9000

    /// What a Library drag carries: the first take, or with none the first recording.
    private static func libraryItem(_ models: Models) -> LibraryDragItem? {
        if let take = models.history.tracks.first, let path = take.audioFilePath {
            return LibraryDragItem(source: models.history.audioURL(stored: path), title: take.title, isRecording: false)
        }
        if let recording = models.recordings.recordings.first {
            return LibraryDragItem(source: models.recordings.url(for: recording), title: recording.title, isRecording: true)
        }
        return nil
    }

    /// The view AppKit's drag tracking makes the destination for `info`: NSWindow's own lookup, which hit-tests for
    /// the views registered for the pasteboard's types. It is private, so a Debug build calls it only if it exists.
    private static func dragDestination(in window: NSWindow, for info: NSDraggingInfo) -> NSView? {
        let selector = NSSelectorFromString("_findDragTargetFrom:")
        guard let method = class_getInstanceMethod(type(of: window), selector) else { return nil }
        typealias Lookup = @convention(c) (AnyObject, Selector, AnyObject) -> AnyObject?
        return unsafeBitCast(method_getImplementation(method), to: Lookup.self)(window, selector, info) as? NSView
    }

    private static func waitFor(_ seconds: Double = 3, _ condition: () -> Bool) async -> Bool {
        let end = Date.now.addingTimeInterval(seconds)
        while !condition(), Date.now < end { await pause(100) }
        return condition()
    }

    private static func name(_ view: NSView) -> String {
        String(describing: type(of: view)).components(separatedBy: "<").first ?? ""
    }

    private static func describe(_ rect: NSRect) -> String {
        "(\(Int(rect.minX)), \(Int(rect.minY)), \(Int(rect.width))×\(Int(rect.height)))"
    }

    // MARK: Output

    private static func describe(_ point: NSPoint) -> String { "(\(Int(point.x)), \(Int(point.y)))" }

    private static func describe(_ operation: NSDragOperation) -> String {
        if operation.isEmpty { return "none" }
        var names: [String] = []
        if operation.contains(.copy) { names.append("copy") }
        if operation.contains(.link) { names.append("link") }
        if operation.contains(.generic) { names.append("generic") }
        if operation.contains(.move) { names.append("move") }
        if operation.contains(.delete) { names.append("delete") }
        if operation.contains(.private) { names.append("private") }
        return names.joined(separator: "+")
    }

    private static func say(_ line: String) {
        let stamp = String(format: "%.3f", Date().timeIntervalSince1970)
        FileHandle.standardOutput.write(Data("MOUSE \(stamp) \(line)\n".utf8))
    }

    private static func report(_ step: String, _ result: (Bool, String)) { report(step, result.0, result.1) }

    private static func report(_ step: String, _ passed: Bool, _ detail: String) {
        FileHandle.standardOutput.write(Data("MOUSE CHECK \(step): \(passed ? "PASS" : "FAIL") \(detail)\n".utf8))
    }
}

/// The dragging info a drag session hands its destinations, for the `dragover:` and `dropon:` checks: a location in
/// the window and the session's pasteboard. A Library drag offers copy inside the app, as `LibraryDrag` allows.
private final class DemoDraggingInfo: NSObject, NSDraggingInfo {
    let window: NSWindow
    let location: NSPoint
    let pasteboard: NSPasteboard
    let sequence: Int

    init(window: NSWindow, location: NSPoint, pasteboard: NSPasteboard, sequence: Int) {
        self.window = window
        self.location = location
        self.pasteboard = pasteboard
        self.sequence = sequence
    }

    var draggingDestinationWindow: NSWindow? { window }
    var draggingSourceOperationMask: NSDragOperation { LibraryDrag.operationMask(for: .withinApplication) }
    var draggingLocation: NSPoint { location }
    var draggedImageLocation: NSPoint { location }
    var draggedImage: NSImage? { nil }
    var draggingPasteboard: NSPasteboard { pasteboard }
    var draggingSource: Any? { nil }
    var draggingSequenceNumber: Int { sequence }
    var draggingFormation: NSDraggingFormation = .default
    var animatesToDestination = false
    var numberOfValidItemsForDrop = 1
    var springLoadingHighlight: NSSpringLoadingHighlight { .none }

    func slideDraggedImage(to screenPoint: NSPoint) {}
    func resetSpringLoading() {}
    func enumerateDraggingItems(options enumOpts: NSDraggingItemEnumerationOptions = [], for view: NSView?,
                                classes classArray: [AnyClass], searchOptions: [NSPasteboard.ReadingOptionKey: Any] = [:],
                                using block: (NSDraggingItem, Int, UnsafeMutablePointer<ObjCBool>) -> Void) {
        var stop = ObjCBool(false)
        for (index, object) in (pasteboard.readObjects(forClasses: classArray, options: searchOptions) ?? []).enumerated() {
            guard let writer = object as? NSPasteboardWriting else { continue }
            block(NSDraggingItem(pasteboardWriter: writer), index, &stop)
            if stop.boolValue { break }
        }
    }
}

/// An empty view behind a cell that tells the mouse driver where the cell is. It takes no clicks.
private struct DemoMouseAnchor: NSViewRepresentable {
    let key: String

    func makeNSView(context: Context) -> NSView {
        let view = Passthrough()
        DemoMouse.register(view, for: key)
        return view
    }

    func updateNSView(_ view: NSView, context: Context) { DemoMouse.register(view, for: key) }

    private final class Passthrough: NSView {
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
        // SwiftUI asks the platform views under a press whether they take a window's first click. This one takes
        // no clicks at all, so it must not refuse on behalf of the control it sits behind.
        override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    }
}

extension EnvironmentValues {
    /// The mouse driver's name for the cell a view belongs to, such as `take:1`.
    @Entry var studioDemoKey: String?
}

#endif

extension View {
    /// Debug only: names a cell for the demo drivers. `--ui-demo-hover` can start it hovered, and with
    /// `--ui-demo-mouse` it reports where it is and its hovered state. Release builds pass through.
    @ViewBuilder func studioDemoCell(_ kind: String, _ index: Int?) -> some View {
        #if DEBUG
        studioDemoCell(kind, key: index.map { "\(kind):\($0)" }, hovered: DemoDriver.hovers(kind, index))
        #else
        self
        #endif
    }

    /// Debug only: names a single control, such as `button:create-first-track`, for `--ui-demo-mouse`.
    @ViewBuilder func studioDemoCell(_ kind: String, name: String) -> some View {
        studioDemoCell(kind, key: "\(kind):\(name)", hovered: false)
    }

    @ViewBuilder private func studioDemoCell(_ kind: String, key: String?, hovered: Bool) -> some View {
        #if DEBUG
        if let key, DemoMouse.isEnabled {
            environment(\.studioDemoHovered, hovered)
                .environment(\.studioDemoKey, key)
                .background(DemoMouseAnchor(key: key))
        } else {
            environment(\.studioDemoHovered, hovered)
        }
        #else
        self
        #endif
    }

    /// Debug only: in mouse mode the window's views accept the click that would otherwise only activate the window,
    /// because a demo launch never activates the app.
    @ViewBuilder func studioDemoMouseWindow() -> some View {
        #if DEBUG
        if DemoMouse.isEnabled { allowsWindowActivationEvents(true) } else { self }
        #else
        self
        #endif
    }
}
