import XCTest

@MainActor
final class WorkspaceTests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    func testComposeAndModelSetupAreReachable() {
        let app = XCUIApplication()
        app.launch()
        XCTAssertTrue(app.buttons["Choose a preset"].waitForExistence(timeout: 10))
        navigate("Models", in: app)
        let importSFT = app.buttons["models-import-SFT"]
        XCTAssertTrue(importSFT.exists || app.staticTexts["Installed"].exists)
        if importSFT.exists { XCTAssertEqual(importSFT.label, "Add the Detailed model") }
        XCTAssertFalse(app.staticTexts.matching(NSPredicate(format: "label CONTAINS[c] %@", "memory limit")).firstMatch.exists)
        let check = app.buttons["Check installed files"]
        reveal(check, in: app)
        check.tap()
        let done = app.buttons["models-done"]
        if done.exists {
            done.tap()
            XCTAssertTrue(done.waitForNonExistence(timeout: 5), "The Models sheet should close before the tab bar is used.")
        }
        navigate("Library", in: app)
        XCTAssertTrue(app.buttons["Recordings"].waitForExistence(timeout: 5))
        navigate("Mix", in: app)
        XCTAssertTrue(app.buttons["Mix options"].waitForExistence(timeout: 5))
    }

    func testComposeKeyboardLeavesTheBriefAndDismissButtonReachable() {
        let app = XCUIApplication()
        app.launch()
        let brief = app.descendants(matching: .any)["composeBrief"].firstMatch
        XCTAssertTrue(brief.waitForExistence(timeout: 6))
        brief.tap()
        let done = app.buttons["Done"].firstMatch
        XCTAssertTrue(done.waitForExistence(timeout: 4))
        XCTAssertTrue(done.isHittable)
        XCTAssertLessThan(brief.frame.maxY, done.frame.maxY)
        done.tap()
        XCTAssertFalse(app.keyboards.firstMatch.exists)
    }

    func testCompactTabBarHasThreeDestinations() {
        let app = XCUIApplication()
        app.launch()
        XCTAssertTrue(app.buttons["Choose a preset"].waitForExistence(timeout: 10))
        guard !app.buttons["workspace-nav-Models"].exists else { return }
        XCTAssertFalse(app.tabBars.buttons["Models"].exists)
        // The model status stands in for Models only when it does not repeat the Set up model button.
        let status = app.buttons["compose-model-status"]
        let setup = app.buttons["Set up model"]
        XCTAssertTrue(status.exists || setup.exists)
        if setup.exists { XCTAssertFalse(status.exists) }
    }

    func testOpenAdvancedKeepsTheNextStepOnScreen() {
        let app = XCUIApplication()
        app.launch()
        let advanced = app.buttons["Advanced"]
        reveal(advanced, in: app)
        advanced.tap()
        let style = app.buttons["Style & lyrics"]
        reveal(style, in: app)
        style.tap()
        let primary = app.buttons.matching(NSPredicate(format: "label IN %@", ["Generate music", "Set up model", "Redraw", "Reimagine", "Match sound"]))
        let dock = app.descendants(matching: .any)["compose-dock"]
        func assertOnePrimary(_ context: String) {
            // The rule: the dock shows unless the inline button is fully visible; while it shows the inline one is inert.
            let hittable = (0..<primary.count).map { primary.element(boundBy: $0) }.filter(\.isHittable)
            XCTAssertEqual(hittable.count, 1, "Exactly one primary action should be reachable \(context).")
            if dock.exists { XCTAssertEqual(primary.count, 1, "The inline action should be inert while the dock shows \(context).") }
        }
        let guidance = app.sliders["Guidance"]
        reveal(guidance, in: app)
        assertOnePrimary("with Advanced open")
        for _ in 0..<3 {
            app.swipeDown()
            assertOnePrimary("while scrolling back")
        }
        for _ in 0..<5 { app.swipeDown() }
        assertOnePrimary("at the top of the page")
        XCTAssertFalse(dock.exists, "The dock should leave once the inline action is fully visible.")
    }

    func testTappingStarterArtworkAppliesItsBrief() {
        let app = XCUIApplication()
        app.launch()
        let browser = app.buttons["Choose a preset"]
        reveal(browser, in: app)
        browser.tap()
        app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Late Night Lofi'")).firstMatch.tap()
        let short = app.buttons["15 seconds"]
        reveal(short, in: app)
        short.tap()
        let jacket = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Neon Drive'")).firstMatch
        XCTAssertTrue(jacket.isHittable)
        jacket.coordinate(withNormalizedOffset: CGVector(dx: 0.16, dy: 0.35)).tap()
        XCTAssertTrue(app.buttons["30 seconds"].isSelected)
        let brief = app.descendants(matching: .any)["composeBrief"].firstMatch
        XCTAssertTrue((brief.value as? String)?.contains("synthwave") == true)
    }

    func testPresetAndMixHandoffSurviveRelaunch() {
        let isPad = UIDevice.current.userInterfaceIdiom == .pad
        let originalOrientation = XCUIDevice.shared.orientation
        defer { if isPad { XCUIDevice.shared.orientation = originalOrientation } }
        let app = XCUIApplication()
        app.launch()
        let presets = app.buttons["Choose a preset"]
        reveal(presets, in: app)
        presets.tap()
        let starter = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Late Night Lofi")).firstMatch
        XCTAssertTrue(starter.waitForExistence(timeout: 5))
        starter.tap()
        XCTAssertTrue(app.buttons["Choose a preset"].waitForExistence(timeout: 5))
        app.swipeDown()
        snapshot("Compose", in: app)
        navigate("Mix", in: app)
        let demo = app.buttons["Try the piano recording"]
        if !demo.exists {
            app.buttons["Mix options"].tap()
            app.buttons["New mix"].tap()
            let alert = app.alerts.firstMatch
            alert.textFields.firstMatch.tap()
            alert.textFields.firstMatch.typeText("Piano sketch")
            alert.buttons["Create"].tap()
        }
        XCTAssertTrue(demo.waitForExistence(timeout: 5))
        demo.tap()
        let play = app.buttons["Play mix"]
        XCTAssertTrue(play.waitForExistence(timeout: 30))
        snapshot("Mix", in: app)
        let expand = app.buttons["Expand track controls"]
        if !app.buttons["Reimagine in Compose"].isHittable {
            let selected = app.buttons["mix-selected-track"]
            reveal(selected, in: app)
            selected.tap()
            if expand.exists && expand.isHittable { expand.tap() }
        }
        let reimagine = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Reimagine'")).firstMatch
        reveal(reimagine, in: app)
        reimagine.tap()
        XCTAssertTrue(app.buttons["Choose a preset"].waitForExistence(timeout: 30))
        reveal(app.buttons["Replace source"], in: app)
        app.terminate()
        app.launch()
        reveal(app.buttons["Replace source"], in: app)
        navigate("Library", in: app)
        app.buttons["Recordings"].tap()
        XCTAssertTrue(app.descendants(matching: .any).matching(NSPredicate(format: "label CONTAINS[c] 'piano'")).firstMatch.waitForExistence(timeout: 5))
        if isPad {
            XCUIDevice.shared.orientation = .landscapeLeft
            let recording = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'recording-row-'")).firstMatch
            XCTAssertTrue(recording.waitForExistence(timeout: 5))
            recording.tap()
            let player = app.descendants(matching: .any)["recording-detail"].firstMatch
            XCTAssertTrue(player.exists)
            XCUIDevice.shared.orientation = .portrait
            XCTAssertTrue(app.navigationBars.buttons.firstMatch.waitForExistence(timeout: 5))
            XCUIDevice.shared.orientation = .landscapeLeft
            XCTAssertTrue(app.buttons["Recordings"].waitForExistence(timeout: 5))
            XCTAssertTrue(player.exists)
        }
        let clearSearch = app.buttons["Clear search"]
        if clearSearch.isHittable { clearSearch.tap() }
        let search = app.textFields["library-search"]
        search.tap()
        search.typeText("Piano")
        let recording = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'recording-row-'")).firstMatch
        XCTAssertTrue(recording.waitForExistence(timeout: 5))
        // A phone row toggles its actions, and Library restores the last selection after a relaunch.
        if !recording.isSelected { recording.tap() }
        let reference = app.buttons["Use as reference"].firstMatch
        XCTAssertTrue(reference.waitForExistence(timeout: 5))
        reveal(reference, in: app)
        reference.tap()
        let waveform = app.descendants(matching: .any).matching(NSPredicate(
            format: "label == 'Recording waveform' AND value CONTAINS 'seconds of audio'"
        )).firstMatch
        XCTAssertTrue(waveform.waitForExistence(timeout: 10))
    }

    func testCommandZUndoesAMixEditInAnyWidth() {
        let app = XCUIApplication()
        app.launch()
        XCTAssertTrue(app.buttons["Choose a preset"].waitForExistence(timeout: 10))
        navigate("Mix", in: app)
        app.buttons["Mix options"].firstMatch.tap()
        app.buttons["New mix"].tap()
        let alert = app.alerts.firstMatch
        alert.textFields.firstMatch.tap()
        alert.textFields.firstMatch.typeText("Undo check")
        alert.buttons["Create"].tap()
        let demo = app.buttons["Try the piano recording"]
        XCTAssertTrue(demo.waitForExistence(timeout: 5))
        demo.tap()
        // Wait for the lane itself: on iPad a "Play mix" control exists while the recording is still importing,
        // and Undo is unavailable until the import finishes.
        let lane = app.buttons.matching(NSPredicate(
            format: "identifier == 'mix-selected-track' OR identifier BEGINSWITH 'mix-track-'")).firstMatch
        XCTAssertTrue(lane.waitForExistence(timeout: 30))
        connectHardwareKeyboard(in: app)
        // The Undo Mix Edit menu command, not a toolbar button, so it also works where Undo is only in a menu.
        app.typeKey("z", modifierFlags: .command)
        XCTAssertTrue(demo.waitForExistence(timeout: 5), "⌘Z should remove the lane that was just added.")
        XCTAssertFalse(lane.exists)
        app.typeKey("z", modifierFlags: [.command, .shift])
        XCTAssertTrue(lane.waitForExistence(timeout: 5), "⇧⌘Z should bring the lane back.")
    }

    /// XCUITest attaches its virtual hardware keyboard only when it types a key, and sends that key at once. UIKit
    /// tells the system which shortcuts the app handles only once a keyboard is attached, so the first key cannot
    /// reach the app's menu commands. On iPad, SpringBoard claims ⌘Z, ⌘U, ⌘C and other editing shortcuts for itself,
    /// so a first ⌘Z goes there and is lost. A real keyboard is attached long before anyone types, so press Shift
    /// alone first, which nothing handles, and let the app register its shortcuts.
    private func connectHardwareKeyboard(in app: XCUIApplication) {
        app.typeKey(XCUIKeyboardKey.shift.rawValue, modifierFlags: [])
    }

    private func reveal(_ element: XCUIElement, in app: XCUIApplication) {
        for _ in 0..<8 {
            if element.exists && element.isHittable { return }
            app.swipeUp()
        }
        XCTAssertTrue(element.isHittable, app.debugDescription)
    }

    private func navigate(_ title: String, in app: XCUIApplication) {
        let side = app.buttons["workspace-nav-" + title]
        if side.exists && side.isHittable { side.tap(); return }
        if title == "Models" {
            // A phone reaches Models from the model status in the Compose masthead once a model is installed,
            // and from the primary Set up model button before that.
            navigate("Compose", in: app)
            let status = app.buttons["compose-model-status"]
            let setup = app.buttons["Set up model"].firstMatch
            XCTAssertTrue(status.waitForExistence(timeout: 5) || setup.waitForExistence(timeout: 5))
            if status.exists {
                status.tap()
            } else {
                reveal(setup, in: app)
                setup.tap()
            }
            XCTAssertTrue(app.descendants(matching: .any)["models-workspace"].firstMatch.waitForExistence(timeout: 5))
            return
        }
        let tab = app.tabBars.buttons[title]
        if tab.exists { tab.tap(); return }
        let sidebar = app.collectionViews.descendants(matching: .any).matching(NSPredicate(format: "label == %@", title)).firstMatch
        if sidebar.waitForExistence(timeout: 2) { sidebar.tap(); return }
        let showSidebar = app.buttons["Show Sidebar"]
        if showSidebar.exists { showSidebar.tap() }
        app.staticTexts[title].firstMatch.tap()
    }

    private func snapshot(_ name: String, in app: XCUIApplication) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
