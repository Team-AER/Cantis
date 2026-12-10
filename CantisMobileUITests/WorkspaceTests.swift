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
        let downloadSFT = app.buttons["models-download-SFT"]
        XCTAssertTrue(downloadSFT.exists || app.staticTexts["Installed"].exists)
        if downloadSFT.exists {
            XCTAssertEqual(downloadSFT.label, "Download the Detailed model")
            XCTAssertTrue(app.buttons["models-import-SFT"].exists, "Importing a prepared folder stays available")
        }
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

    /// The setup card offers the download in one tap, and the download's progress, phase and Cancel take the
    /// button's place inline. The download's state is staged with `--ui-model-download`; nothing is fetched.
    func testModelDownloadShowsInlineOnTheSetupCard() throws {
        let app = XCUIApplication()
        app.launchArguments = ["--ui-model-download", "downloading"]
        app.launch()
        XCTAssertTrue(app.buttons["Choose a preset"].waitForExistence(timeout: 10))
        navigate("Models", in: app)
        try skipIfDetailedIsInstalled(app)
        XCTAssertTrue(app.descendants(matching: .any)["models-setup-card"].firstMatch.waitForExistence(timeout: 5))
        let progress = app.descendants(matching: .any)["models-download-progress-SFT"].firstMatch
        XCTAssertTrue(progress.waitForExistence(timeout: 5))
        XCTAssertTrue(app.staticTexts["Downloading"].exists)
        XCTAssertTrue(app.staticTexts.matching(NSPredicate(format: "label CONTAINS %@", " of ")).firstMatch.exists,
                      "Progress is shown in bytes")
        XCTAssertFalse(app.buttons["models-import-SFT"].isEnabled, "A folder import waits for the download")
        let cancel = app.buttons["models-download-cancel"]
        reveal(cancel, in: app)
        cancel.tap()
        let download = app.buttons["models-download-SFT"]
        XCTAssertTrue(download.waitForExistence(timeout: 5), "Cancel returns to the download button")
        XCTAssertEqual(download.label, "Download the Detailed model")
        XCTAssertTrue(download.isEnabled)
        XCTAssertTrue(app.buttons["models-import-SFT"].isEnabled)
    }

    func testAStoppedModelDownloadSaysWhyAndOffersResume() throws {
        let app = XCUIApplication()
        app.launchArguments = ["--ui-model-download", "stopped"]
        app.launch()
        XCTAssertTrue(app.buttons["Choose a preset"].waitForExistence(timeout: 10))
        navigate("Models", in: app)
        try skipIfDetailedIsInstalled(app)
        XCTAssertTrue(app.staticTexts["Download stopped"].waitForExistence(timeout: 5))
        let message = app.descendants(matching: .any)["models-download-message"].firstMatch
        XCTAssertTrue(message.exists)
        XCTAssertTrue(message.label.contains("Resume"), "The message says what to do")
        let resume = app.buttons["models-download-resume"]
        reveal(resume, in: app)
        resume.tap()
        XCTAssertTrue(app.staticTexts["Downloading"].waitForExistence(timeout: 5))
    }

    /// With Detailed installed, Models shows its ready card instead of the setup card.
    private func skipIfDetailedIsInstalled(_ app: XCUIApplication) throws {
        let setup = app.descendants(matching: .any)["models-setup-card"].firstMatch
        if !setup.waitForExistence(timeout: 3), app.staticTexts["Installed"].exists {
            throw XCTSkip("The Detailed model is installed on this device, so there is no setup card to check.")
        }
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

    func testCompactTabBarHasFiveDestinations() {
        let app = XCUIApplication()
        app.launch()
        XCTAssertTrue(app.buttons["Choose a preset"].waitForExistence(timeout: 10))
        guard !app.buttons["workspace-nav-Models"].exists else { return }
        for title in ["Compose", "Record", "Sounds", "Library", "Mix"] {
            XCTAssertTrue(app.tabBars.buttons[title].exists, "The tab bar should offer \(title).")
        }
        XCTAssertFalse(app.tabBars.buttons["Models"].exists)
        // The model status in the Compose masthead stands in for Models, set up or not.
        XCTAssertTrue(app.buttons["compose-model-status"].exists)
    }

    func testOpenAdvancedKeepsTheNextStepOnScreen() {
        let app = XCUIApplication()
        app.launch()
        let advanced = app.buttons["Advanced"]
        expand(advanced, in: app)
        expand(app.buttons["Style & lyrics"], in: app)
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
        // Scroll back by the page's leading margin: in the middle of the page the open Advanced panel's sliders
        // take a drag for themselves, as they would from a finger.
        func scrollBack() {
            let window = app.windows.firstMatch.frame
            let x = max(advanced.frame.minX - 10, window.minX + 8)
            let origin = app.coordinate(withNormalizedOffset: .zero)
            origin.withOffset(CGVector(dx: x, dy: window.minY + window.height * 0.3))
                .press(forDuration: 0.05, thenDragTo: origin.withOffset(CGVector(dx: x, dy: window.minY + window.height * 0.8)))
        }
        for _ in 0..<3 {
            scrollBack()
            assertOnePrimary("while scrolling back")
        }
        for _ in 0..<6 { scrollBack() }
        assertOnePrimary("at the top of the page")
        XCTAssertFalse(dock.exists, "The dock should leave once the inline action is fully visible.")
    }

    func testTappingStarterArtworkAppliesItsBrief() {
        let app = XCUIApplication()
        app.launch()
        let browser = app.buttons["Choose a preset"]
        reveal(browser, in: app)
        browser.tap()
        app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Campfire Strum'")).firstMatch.tap()
        let short = app.buttons["15 seconds"]
        reveal(short, in: app)
        short.tap()
        let jacket = app.buttons.matching(NSPredicate(format: "label BEGINSWITH 'Piano Sonata'")).firstMatch
        XCTAssertTrue(jacket.isHittable)
        jacket.coordinate(withNormalizedOffset: CGVector(dx: 0.16, dy: 0.35)).tap()
        XCTAssertTrue(app.buttons["30 seconds"].isSelected)
        let brief = app.descendants(matching: .any)["composeBrief"].firstMatch
        XCTAssertTrue((brief.value as? String)?.contains("piano") == true)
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
        let starter = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Campfire Strum")).firstMatch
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

    /// Opens a Compose disclosure unless it is already open, and waits until it reports itself open, so a section
    /// left open is never closed by mistake and a tap that did nothing fails here rather than three steps later.
    private func expand(_ disclosure: XCUIElement, in app: XCUIApplication,
                        file: StaticString = #filePath, line: UInt = #line) {
        reveal(disclosure, in: app, file: file, line: line)
        if disclosure.value as? String == "Expanded" { return }
        disclosure.tap()
        let open = XCTNSPredicateExpectation(predicate: NSPredicate(format: "value == 'Expanded'"), object: disclosure)
        if XCTWaiter.wait(for: [open], timeout: 3) != .completed {
            XCTFail("\(disclosure) never opened.\n\(app.debugDescription)", file: file, line: line)
        }
    }

    /// Scrolls until `element` can be tapped, as a person would: by scrolling the column the element is in. On a
    /// wide iPad page the middle of the screen can belong to another pane, such as Library's list beside the
    /// player, so the swipe moves over to the element's own column there, above the keyboard when one is up.
    /// `isHittable` alone is not enough: on iPad it can report a control in a scroll view as hittable while the
    /// control lies below the window, where a tap is lost, so the control's middle must also be on screen. A failure
    /// is reported where `reveal` was called, so it names the control that could not be reached.
    private func reveal(_ element: XCUIElement, in app: XCUIApplication,
                        file: StaticString = #filePath, line: UInt = #line) {
        func reachable() -> Bool {
            guard element.exists, element.isHittable else { return false }
            let window = app.windows.firstMatch.frame
            let keyboard = app.keyboards.firstMatch
            let bottom = keyboard.exists ? min(keyboard.frame.minY, window.maxY) : window.maxY
            let middle = CGPoint(x: element.frame.midX, y: element.frame.midY)
            return window.contains(middle) && middle.y < bottom
        }
        for _ in 0..<8 {
            if reachable() { return }
            let window = app.windows.firstMatch.frame
            guard element.exists, !element.frame.isEmpty,
                  element.frame.maxX < window.midX || element.frame.minX > window.midX else {
                app.swipeUp()
                continue
            }
            let keyboard = app.keyboards.firstMatch
            let bottom = keyboard.exists ? min(keyboard.frame.minY, window.maxY) : window.maxY
            let visible = bottom - window.minY
            let x = min(max(element.frame.midX, window.minX + 24), window.maxX - 24)
            // Within the middle of what shows, clear of bars and pills along either edge.
            let origin = app.coordinate(withNormalizedOffset: .zero)
            let start = origin.withOffset(CGVector(dx: x, dy: window.minY + visible * 0.7))
            let end = origin.withOffset(CGVector(dx: x, dy: window.minY + visible * 0.3))
            start.press(forDuration: 0.05, thenDragTo: end)
        }
        XCTAssertTrue(reachable(), "\(element) never became hittable.\n\(app.debugDescription)",
                      file: file, line: line)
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
