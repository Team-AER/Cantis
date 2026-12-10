import XCTest

/// Flows that need a finished take. `--ui-demo-render` (Debug only) stands in for the music model, so Generate runs
/// the real render state machine and writes a playable take.
@MainActor
final class DemoRenderTests: XCTestCase {
    private var isPad: Bool { UIDevice.current.userInterfaceIdiom == .pad }

    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    // MARK: Render flow

    func testDemoRenderFromBriefToPlayedAndDeletedTake() {
        let app = launchDemo(seconds: 8)
        let title = writeBrief(in: app)
        let generate = app.buttons["Generate music"]
        reveal(generate, in: app)
        XCTAssertTrue(generate.isEnabled, "With the demo renderer, Generate should be available instead of Set up model.")
        generate.tap()

        let cancel = app.buttons["Cancel render"]
        XCTAssertTrue(cancel.waitForExistence(timeout: 5), "The render screen should open.")
        XCTAssertTrue(cancel.isHittable, "Cancel render should be reachable while rendering.")
        let window = app.windows.firstMatch.frame
        XCTAssertTrue(window.contains(cancel.frame), "Cancel render \(cancel.frame) should sit inside the window \(window).")
        let progress = app.progressIndicators["Render progress"]
        XCTAssertTrue(progress.waitForExistence(timeout: 5), "Step progress should show while composing.")
        let early = percent(progress)
        snapshot("Rendering", in: app)
        XCTAssertTrue(wait(timeout: 4) { (self.percent(progress) ?? 101) > (early ?? 0) || !progress.exists },
                      "Render progress should advance from \(early.map(String.init) ?? "nil").")

        let pill = app.buttons["render-result"]
        XCTAssertTrue(pill.waitForExistence(timeout: 30), "The take-ready pill should appear when the render finishes.")
        XCTAssertTrue(pill.label.contains("Take ready"), pill.label)
        XCTAssertFalse(cancel.exists)
        snapshot("Take ready", in: app)
        pill.tap()

        let playerTitle = app.staticTexts["take-player-title"]
        XCTAssertTrue(playerTitle.waitForExistence(timeout: 5), "The pill should open the take in Library.")
        XCTAssertEqual(playerTitle.label, title)
        if isPad {
            XCTAssertTrue(app.buttons["workspace-nav-Library"].isSelected)
            XCTAssertTrue(takeRow(title, in: app).exists, "The new take's sleeve should be in the Library grid.")
        }
        snapshot("Take in Library", in: app)

        let play = app.buttons["preview-play-pause"]
        XCTAssertTrue(play.waitForExistence(timeout: 5))
        XCTAssertEqual(play.label, "Play")
        play.tap()
        XCTAssertTrue(waitForLabel(play, "Pause"), "The take should start playing.")
        play.tap()
        XCTAssertTrue(waitForLabel(play, "Play"), "The take should pause.")

        if !isPad {
            let back = app.navigationBars.buttons.firstMatch
            XCTAssertTrue(back.waitForExistence(timeout: 5))
            back.tap()
        }
        XCTAssertTrue(takeRow(title, in: app).waitForExistence(timeout: 5), "The new take's sleeve should be in Library.")
        deleteTake(title, in: app)
    }

    func testCancellingADemoRenderFilesACancelledTake() {
        let app = launchDemo(seconds: 30)
        let title = writeBrief(in: app)
        let generate = app.buttons["Generate music"]
        reveal(generate, in: app)
        generate.tap()
        let cancel = app.buttons["Cancel render"]
        XCTAssertTrue(cancel.waitForExistence(timeout: 5))
        cancel.tap()
        let pill = app.buttons["render-result"]
        XCTAssertTrue(pill.waitForExistence(timeout: 5), "Cancelling should end the render at once.")
        XCTAssertTrue(pill.label.contains("Take cancelled"), pill.label)
        pill.tap()
        XCTAssertTrue(app.staticTexts["take-player-title"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons["preview-play-pause"].exists, "A cancelled take has no audio to play.")
        if !isPad { app.navigationBars.buttons.firstMatch.tap() }
        deleteTake(title, in: app)
    }

    // MARK: Library context menu

    /// A finished take has a context menu and can also be dragged to Mix and Compose. The menu must open, close
    /// cleanly and leave the app settled. While the menu is open the app does not go idle in XCUITest's sense when
    /// the take is draggable (UIKit keeps the drag interaction busy until the menu closes), so each step taken with
    /// the menu open waits out XCUITest's 60 s idle timeout. That costs time, not correctness, and the interaction
    /// stays as designed. What must hold is that the app settles promptly once the menu has closed.
    func testLongPressingATakeOpensItsMenuAndLetsGo() {
        let app = launchDemo(seconds: 3)
        let title = writeBrief(in: app)
        let generate = app.buttons["Generate music"]
        reveal(generate, in: app)
        generate.tap()
        let pill = app.buttons["render-result"]
        XCTAssertTrue(pill.waitForExistence(timeout: 30))
        pill.tap()
        XCTAssertTrue(app.staticTexts["take-player-title"].waitForExistence(timeout: 5))
        if !isPad { app.navigationBars.buttons.firstMatch.tap() }
        let row = takeRow(title, in: app)
        XCTAssertTrue(row.waitForExistence(timeout: 5))
        reveal(row, in: app)

        // On iPad the take's page stands beside the grid with its own favourites star, so the menu is told apart by
        // the one extra favourites button it brings.
        let favorites = app.buttons.matching(NSPredicate(
            format: "label == 'Add to favorites' OR label == 'Remove from favorites'"))
        let beforeMenu = favorites.count
        row.press(forDuration: 1.2)
        XCTAssertTrue(wait(timeout: 5) { favorites.count == beforeMenu + 1 }, "Long-pressing a take should open its menu.")
        XCTAssertTrue(app.buttons["Add to Mix"].firstMatch.exists)
        snapshot("Take menu", in: app)
        dismissMenu(in: app, clearOf: app.buttons["Delete take"].firstMatch)
        XCTAssertTrue(wait(timeout: 5) { favorites.count == beforeMenu }, "Tapping outside should close the menu.")
        snapshot("Menu closed", in: app)

        // Once the menu is gone nothing may keep the app busy: the next taps are answered at once.
        let showFavorites = app.buttons["Show favorites"]
        assertSettles("closing the menu", in: app) { showFavorites.tap() }
        let showAll = app.buttons["Show all takes"]
        XCTAssertTrue(showAll.waitForExistence(timeout: 3), "The favorites filter should respond.")
        assertSettles("filtering", in: app) { showAll.tap() }
        XCTAssertTrue(row.waitForExistence(timeout: 3))
        deleteTake(title, in: app)
    }

    // MARK: Drag and drop

    /// Mix is on another page from Library, so a drag of a take that rests on the Mix destination opens Mix, and
    /// letting go on the destination adds the take as a lane, as on the Mac. This is one unbroken drag: lift the take,
    /// travel to the Mix tab or sidebar item, hold there past the spring-loading dwell, let go. A drag that goes on
    /// from the destination to a lane or a Compose slot needs a second segment, which XCUITest cannot draw in one
    /// touch, so those were checked by hand on the simulators.
    func testDraggingATakeOntoMixOpensMixAndAddsALane() {
        let app = launchDemo(seconds: 3)
        let title = writeBrief(in: app)
        let generate = app.buttons["Generate music"]
        reveal(generate, in: app)
        generate.tap()
        let pill = app.buttons["render-result"]
        XCTAssertTrue(pill.waitForExistence(timeout: 30))
        pill.tap()
        XCTAssertTrue(app.staticTexts["take-player-title"].waitForExistence(timeout: 5))
        if !isPad { app.navigationBars.buttons.firstMatch.tap() }
        let row = takeRow(title, in: app)
        XCTAssertTrue(row.waitForExistence(timeout: 5))
        reveal(row, in: app)

        let mix = isPad ? app.buttons["workspace-nav-Mix"] : app.tabBars.buttons["Mix"]
        XCTAssertTrue(mix.exists)
        // The take is moved as it lifts, as a person does. Waiting for its menu first would make a move towards the
        // menu, which on a phone opens below the take, choose from the menu instead: UIKit's rule, not the app's.
        row.press(forDuration: 0.55, thenDragTo: mix, withVelocity: .slow, thenHoldForDuration: 1.6)

        let lane = app.descendants(matching: .any)["mix-selected-track"].firstMatch
        XCTAssertTrue(lane.waitForExistence(timeout: 10), "Resting on Mix should open it and the drop should add a lane.")
        XCTAssertEqual(lane.label, title, "The new lane should carry the take's title.")
        XCTAssertTrue(mix.isSelected, "Mix should be the open destination.")
        snapshot("Take dropped on Mix", in: app)

        // Leave the mix as it was, then the take. A phone keeps Undo in the mix's menu.
        let undo = app.buttons["Undo"].firstMatch
        if !undo.isHittable { app.buttons["Mix options"].tap() }
        XCTAssertTrue(undo.waitForExistence(timeout: 3))
        undo.tap()
        XCTAssertTrue(wait(timeout: 5) { !lane.exists || lane.label != title }, "Undo should take the lane away again.")
        if isPad { app.buttons["workspace-nav-Library"].tap() } else { app.tabBars.buttons["Library"].tap() }
        deleteTake(title, in: app)
    }

    // MARK: iPad keyboard

    func testIPadKeyboardShortcuts() throws {
        try XCTSkipUnless(isPad, "Keyboard destinations and the sidebar are iPad features.")
        let app = launchDemo(seconds: 3)
        let compose = app.buttons["workspace-nav-Compose"]
        let library = app.buttons["workspace-nav-Library"]
        let mixNav = app.buttons["workspace-nav-Mix"]
        let models = app.buttons["workspace-nav-Models"]
        XCTAssertTrue(compose.waitForExistence(timeout: 10))

        // ⌘2 is Record, which opens the microphone (and its permission prompt), so the walk skips it.
        let sounds = app.buttons["workspace-nav-Sounds"]
        app.typeKey("3", modifierFlags: .command)
        XCTAssertTrue(waitForSelection(sounds), "⌘3 should open Sounds.")
        app.typeKey("4", modifierFlags: .command)
        XCTAssertTrue(waitForSelection(library), "⌘4 should open Library.")
        app.typeKey("5", modifierFlags: .command)
        XCTAssertTrue(waitForSelection(mixNav), "⌘5 should open Mix.")
        XCTAssertTrue(app.buttons["Mix options"].waitForExistence(timeout: 5))
        app.typeKey("1", modifierFlags: .command)
        XCTAssertTrue(waitForSelection(compose), "⌘1 should open Compose.")

        let modelsPage = app.descendants(matching: .any)["models-workspace"].firstMatch
        app.typeKey(",", modifierFlags: .command)
        XCTAssertTrue(modelsPage.waitForExistence(timeout: 5), "⌘, should open Models.")
        XCTAssertTrue(waitForSelection(models))
        app.typeKey("1", modifierFlags: .command)
        XCTAssertTrue(modelsPage.waitForNonExistence(timeout: 5), "Choosing Compose should close Models.")
        XCTAssertTrue(waitForSelection(compose))

        // ⌘\ folds the rail to icons and back.
        let toggle = app.buttons["workspace-sidebar-toggle"]
        XCTAssertTrue(toggle.exists)
        let startLabel = toggle.label
        let startWidth = compose.frame.width
        app.typeKey("\\", modifierFlags: .command)
        XCTAssertTrue(wait(timeout: 3) { toggle.label != startLabel }, "⌘\\ should toggle the sidebar.")
        XCTAssertTrue(wait(timeout: 3) { abs(compose.frame.width - startWidth) > 40 },
                      "The rail's buttons should change width, from \(startWidth) to \(compose.frame.width).")
        let collapsedWidth = toggle.label == "Expand sidebar" ? compose.frame.width : startWidth
        XCTAssertEqual(collapsedWidth, 48, accuracy: 1, "Folded, the rail shows 48 pt icon buttons.")
        app.typeKey("\\", modifierFlags: .command)
        XCTAssertTrue(wait(timeout: 3) { toggle.label == startLabel })
        XCTAssertTrue(wait(timeout: 3) { abs(compose.frame.width - startWidth) < 1 })

        // ⌘↩ generates from Compose.
        let title = writeBrief(in: app)
        // XCUIKeyboardKey.return ("\r") with ⌘ never reaches the app from XCUITest, on iPhone or iPad; "\n" types Return.
        app.typeKey("\n", modifierFlags: .command)
        XCTAssertTrue(app.buttons["Cancel render"].waitForExistence(timeout: 5), "⌘↩ should start Generate.")
        let pill = app.buttons["render-result"]
        XCTAssertTrue(pill.waitForExistence(timeout: 30))
        pill.tap()
        XCTAssertTrue(waitForSelection(library))

        // Space plays and pauses the loaded take.
        let play = app.buttons["preview-play-pause"]
        XCTAssertTrue(play.waitForExistence(timeout: 5))
        play.tap()
        XCTAssertTrue(waitForLabel(play, "Pause"))
        app.typeKey(XCUIKeyboardKey.space.rawValue, modifierFlags: [])
        XCTAssertTrue(waitForLabel(play, "Play"), "Space should pause the take.")
        app.typeKey(XCUIKeyboardKey.space.rawValue, modifierFlags: [])
        XCTAssertTrue(waitForLabel(play, "Pause"), "Space should resume the take.")
        // Space keeps working from another destination.
        app.typeKey("5", modifierFlags: .command)
        XCTAssertTrue(waitForSelection(mixNav))
        app.typeKey("4", modifierFlags: .command)
        XCTAssertTrue(waitForSelection(library))
        app.typeKey(XCUIKeyboardKey.space.rawValue, modifierFlags: [])
        XCTAssertTrue(waitForLabel(play, "Play"))
        deleteTake(title, in: app)
    }

    // MARK: iPad listening pane

    func testIPadListeningPaneFollowsTheLoadedTake() throws {
        try XCTSkipUnless(isPad, "The listening pane sits beside the writing desk on iPad.")
        let orientation = XCUIDevice.shared.orientation
        XCUIDevice.shared.orientation = .landscapeLeft
        defer { XCUIDevice.shared.orientation = orientation }
        let app = launchDemo(seconds: 3)
        let listening = app.buttons["compose-listening-toggle"]
        XCTAssertTrue(app.buttons["workspace-nav-Compose"].waitForExistence(timeout: 10))
        XCTAssertTrue(app.staticTexts["Start with a preset"].waitForExistence(timeout: 5))
        XCTAssertFalse(listening.exists, "Nothing is loaded, so there is no take on the turntable.")

        let title = writeBrief(in: app)
        let generate = app.buttons["Generate music"]
        reveal(generate, in: app)
        generate.tap()
        let pill = app.buttons["render-result"]
        XCTAssertTrue(pill.waitForExistence(timeout: 30))
        pill.tap()
        let play = app.buttons["preview-play-pause"]
        XCTAssertTrue(play.waitForExistence(timeout: 5))
        play.tap()
        XCTAssertTrue(waitForLabel(play, "Pause"))

        app.buttons["workspace-nav-Compose"].tap()
        XCTAssertTrue(listening.waitForExistence(timeout: 5), "A playing take should show on the turntable in Compose.")
        XCTAssertEqual(listening.label, "Pause \(title)")
        XCTAssertTrue(app.buttons[title].exists, "The finished take should be among the recent takes.")
        snapshot("Listening pane", in: app)
        listening.tap()
        XCTAssertTrue(waitForLabel(listening, "Play \(title)"), "The turntable button should pause the take.")
        listening.tap()
        XCTAssertTrue(waitForLabel(listening, "Pause \(title)"), "The turntable button should resume the take.")

        // Deleting the loaded take unloads it, so the turntable empties.
        app.buttons["workspace-nav-Library"].tap()
        deleteTake(title, in: app)
        app.buttons["workspace-nav-Compose"].tap()
        XCTAssertTrue(app.staticTexts["Start with a preset"].waitForExistence(timeout: 5))
        XCTAssertFalse(listening.exists, "Nothing is loaded after the take is deleted.")
    }

    // MARK: Helpers

    private func launchDemo(seconds: Int) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = ["--ui-demo-render", "--ui-demo-render-seconds", String(seconds)]
        app.launch()
        return app
    }

    /// Switches the draft to words and types a brief no other take shares, which becomes the take's title.
    private func writeBrief(in app: XCUIApplication) -> String {
        let title = "Demo chords \(UUID().uuidString.prefix(6))"
        if isPad {
            let compose = app.buttons["workspace-nav-Compose"]
            if compose.exists && !compose.isSelected { compose.tap() }
        } else {
            let tab = app.tabBars.buttons["Compose"]
            if tab.exists && !tab.isSelected { tab.tap() }
        }
        let task = app.buttons["Music task"].firstMatch
        XCTAssertTrue(task.waitForExistence(timeout: 10))
        if task.value as? String != "Start with words" {
            task.tap()
            app.buttons["Start with words"].firstMatch.tap()
        }
        let brief = app.descendants(matching: .any)["composeBrief"].firstMatch
        XCTAssertTrue(brief.waitForExistence(timeout: 5))
        // A tap in the card below the text puts the caret at the end, so the whole brief can be deleted.
        brief.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 1)).withOffset(CGVector(dx: 0, dy: 7)).tap()
        // Editing has begun once Done shows. Give the caret a moment to settle before typing.
        XCTAssertTrue(app.buttons["Done"].firstMatch.waitForExistence(timeout: 3))
        RunLoop.current.run(until: Date().addingTimeInterval(0.5))
        let existing = (brief.value as? String)?.count ?? 0
        if existing > 0 { brief.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: existing + 2)) }
        brief.typeText(title)
        XCTAssertTrue(wait(timeout: 3) { brief.value as? String == title }, "The brief reads \(brief.value ?? "nil").")
        endEditing(in: app)
        return title
    }

    private func endEditing(in app: XCUIApplication) {
        let done = app.buttons["Done"].firstMatch
        if done.waitForExistence(timeout: 2) { done.tap() }
        XCTAssertTrue(done.waitForNonExistence(timeout: 3), "Editing should end before rendering.")
    }

    private func takeRow(_ title: String, in app: XCUIApplication) -> XCUIElement {
        app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'take-row-' AND label CONTAINS %@", title)).firstMatch
    }

    /// Deletes a take from its Library context menu, confirming the dialog.
    private func deleteTake(_ title: String, in app: XCUIApplication) {
        let row = takeRow(title, in: app)
        showLibraryList(in: app, finding: row)
        XCTAssertTrue(row.waitForExistence(timeout: 5))
        reveal(row, in: app)
        row.press(forDuration: 1.2)
        let menuItem = app.buttons["Delete take"].firstMatch
        XCTAssertTrue(menuItem.waitForExistence(timeout: 5), "The take's context menu should offer Delete take.")
        menuItem.tap()
        XCTAssertTrue(app.staticTexts["Delete this take?"].waitForExistence(timeout: 5), "Deleting should ask first.")
        let confirm = app.buttons["Delete take"].firstMatch
        XCTAssertTrue(confirm.waitForExistence(timeout: 5))
        confirm.tap()
        XCTAssertTrue(row.waitForNonExistence(timeout: 5), "The deleted take should leave Library.")
    }

    /// Brings Library back to its list. Where the Library pane is too narrow for the list and a take's page side by side
    /// (a phone, or iPad portrait beside the sidebar), opening a take pushes its page over the list, hiding the rows.
    private func showLibraryList(in app: XCUIApplication, finding row: XCUIElement) {
        guard !row.waitForExistence(timeout: 2) else { return }
        let bar = app.navigationBars.firstMatch
        let back = bar.buttons["BackButton"].exists ? bar.buttons["BackButton"] : bar.buttons.element(boundBy: 0)
        XCTAssertTrue(back.waitForExistence(timeout: 3), "A take's page should lead back to the list.\n\(app.debugDescription)")
        back.tap()
    }

    /// Closes a context menu by tapping beside it, as a person would. Taps a quiet spot outside an open context menu: the page's leading margin, or on iPad the empty stretch of the
    /// sidebar rail, both of which lie outside the menu and the lifted take. If the menu, found by `item`, reaches
    /// that spot, the tap goes to the same height on the trailing edge instead.
    private func dismissMenu(in app: XCUIApplication, clearOf item: XCUIElement) {
        let window = app.windows.firstMatch
        var spot = CGVector(dx: 0.03, dy: 0.6)
        if item.exists {
            let frame = window.frame
            let point = CGPoint(x: frame.minX + frame.width * spot.dx, y: frame.minY + frame.height * spot.dy)
            if item.frame.insetBy(dx: -24, dy: -240).contains(point) { spot.dx = 0.97 }
        }
        window.coordinate(withNormalizedOffset: spot).tap()
    }

    /// Runs `action`, which waits for the app to go idle first, and fails when that takes more than a few seconds.
    private func assertSettles(_ step: String, in app: XCUIApplication, _ action: () -> Void) {
        let start = Date()
        action()
        let elapsed = Date().timeIntervalSince(start)
        XCTAssertLessThan(elapsed, 4, "After \(step) the app took \(Int(elapsed)) s to settle.")
    }

    private func percent(_ element: XCUIElement) -> Int? {
        guard element.exists, let value = element.value as? String else { return nil }
        return Int(value.prefix { $0.isNumber })
    }

    private func waitForLabel(_ element: XCUIElement, _ label: String, timeout: TimeInterval = 5) -> Bool {
        wait(timeout: timeout) { element.exists && element.label == label }
    }

    private func waitForSelection(_ element: XCUIElement) -> Bool {
        wait(timeout: 5) { element.exists && element.isSelected }
    }

    private func wait(timeout: TimeInterval, until condition: @escaping () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        repeat {
            if condition() { return true }
            RunLoop.current.run(until: Date().addingTimeInterval(0.1))
        } while Date() < deadline
        return condition()
    }

    private func reveal(_ element: XCUIElement, in app: XCUIApplication) {
        for _ in 0..<8 {
            if element.exists && element.isHittable { return }
            app.swipeUp()
        }
        XCTAssertTrue(element.isHittable, "\(element) is not reachable.")
    }

    private func snapshot(_ name: String, in app: XCUIApplication) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
