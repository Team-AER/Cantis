import XCTest

/// Apple Intelligence on iPhone and iPad, driven by touch. `--ui-demo-intelligence` (Debug only) stands in for
/// Apple Intelligence, streaming canned lyrics and drawing stand-in covers into the crate as `ImageCreator` would.
@MainActor
final class IntelligenceTests: XCTestCase {
    private var isPad: Bool { UIDevice.current.userInterfaceIdiom == .pad }

    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    func testWrittenLyricsInkIntoTheFieldAndUndo() {
        let app = XCUIApplication()
        app.launchArguments = ["--ui-demo-intelligence"]
        app.launch()
        openStyleAndLyrics(in: app)
        // The brief persists between launches, and an instrumental brief rightly has no lyrics to write, so a
        // starter applied by an earlier test (Piano Sonata is instrumental) is taken off first.
        let instrumental = app.buttons["Remove instrumental"]
        if instrumental.waitForExistence(timeout: 2) {
            reveal(instrumental, in: app)
            instrumental.tap()
        }
        let field = app.textViews["compose-lyrics"].exists ? app.textViews["compose-lyrics"] : app.textFields["compose-lyrics"]
        XCTAssertTrue(field.waitForExistence(timeout: 5))
        let before = field.value as? String ?? ""

        let write = app.buttons["lyrics-write"]
        reveal(write, in: app)
        XCTAssertTrue(write.waitForExistence(timeout: 5) && write.isEnabled, "Write lyrics should be offered.")
        write.tap()
        XCTAssertTrue(app.buttons["lyrics-stop"].waitForExistence(timeout: 6) || app.buttons["lyrics-undo"].exists,
                      "Writing offers Stop.")
        snapshot("Lyric ink", in: app)
        let undo = app.buttons["lyrics-undo"]
        XCTAssertTrue(undo.waitForExistence(timeout: 30), "Undo should wait under the result once the ink has dried.")
        let written = field.value as? String ?? ""
        XCTAssertTrue(written.contains("[verse]") || written.contains("[hook]"), "The sheet should be the field's text: \(written)")
        XCTAssertTrue(app.buttons["lyrics-refine-tighterRhymes"].exists, "Refinements should follow a result.")
        snapshot("Lyrics written", in: app)
        reveal(undo, in: app)
        undo.tap()
        XCTAssertTrue(wait(timeout: 5) { (field.value as? String ?? "") == before || (before.isEmpty && (field.value as? String ?? "") == "Lyrics (optional)") },
                      "Undo should put back what the field held, read \(field.value ?? "nil").")
    }

    func testUnavailableLyricsExplainInPlace() {
        let app = XCUIApplication()
        app.launchArguments = ["--ui-demo-intelligence", "--ui-demo-intelligence-issue", "appleIntelligenceOff"]
        app.launch()
        openStyleAndLyrics(in: app)
        let note = app.descendants(matching: .any)["intelligence-note-appleIntelligenceOff"].firstMatch
        XCTAssertTrue(note.waitForExistence(timeout: 5), "The issue should show in the button's place.")
        XCTAssertTrue(note.label.contains("Apple Intelligence & Siri"), "The note should say how to recover: \(note.label)")
        XCTAssertFalse(app.buttons["lyrics-write"].exists, "No control that can only fail.")
        snapshot("Lyrics unavailable", in: app)
    }

    func testModelsShowsAppleIntelligenceAndTheCoverSetting() {
        let app = XCUIApplication()
        app.launchArguments = ["--ui-demo-intelligence", "--ui-open-models"]
        app.launch()
        let lyrics = app.descendants(matching: .any)["intelligence-lyrics"].firstMatch
        XCTAssertTrue(lyrics.waitForExistence(timeout: 10), "Models should show Apple Intelligence's status.")
        let toggle = app.descendants(matching: .any)["intelligence-cover-each-take"].firstMatch
        reveal(toggle, in: app)
        XCTAssertTrue(toggle.waitForExistence(timeout: 5), "With automatic covers the setting is offered.")
        snapshot("Apple Intelligence in Models", in: app)
    }

    func testATakesCoverDeskMakesUsesAndRemovesACover() throws {
        let title = "Cover desk \(UUID().uuidString.prefix(6))"
        let app = XCUIApplication()
        // A cover for each new take, if a previous run left the setting on, would give the take a cover before
        // the desk is opened; the argument domain turns it off for this launch only.
        app.launchArguments = ["--ui-demo-intelligence", "--ui-demo-render", "--ui-demo-render-seconds", "3",
                               "--ui-auto-generate", title, "-intelligence.coverEachTake", "NO"]
        app.launch()
        let pill = app.buttons["render-result"]
        XCTAssertTrue(pill.waitForExistence(timeout: 40), "The demo take should finish.")
        pill.tap()
        XCTAssertTrue(app.staticTexts["take-player-title"].waitForExistence(timeout: 8))

        let make = app.buttons["cover-make"]
        XCTAssertTrue(make.waitForExistence(timeout: 5))
        XCTAssertEqual(make.label, "Make cover")
        make.tap()
        let use = app.buttons["Use cover"]
        XCTAssertTrue(use.waitForExistence(timeout: 5), "The desk should open with its crate.")
        XCTAssertTrue(wait(timeout: 25) { use.isEnabled }, "A drawn cover should be chosen and usable.")
        snapshot("Cover crate", in: app)

        // Steer with a finish chip: the set is drawn again in it.
        let finish = app.buttons["cover-facet-finish"]
        XCTAssertTrue(finish.waitForExistence(timeout: 5))
        finish.tap()
        let chip = ["halftone", "grain", "riso"].map { app.buttons["cover-finish-\($0)"] }.first { $0.waitForExistence(timeout: 2) && !$0.isSelected }
        let steered = try XCTUnwrap(chip, "Finish chips should be offered.")
        steered.tap()
        XCTAssertTrue(wait(timeout: 10) { steered.isSelected }, "The musician's chip should win over the direction.")
        XCTAssertTrue(wait(timeout: 25) { use.isEnabled && app.buttons["cover-try-again"].isEnabled }, "The steered set should be drawn.")
        snapshot("Cover steered", in: app)
        use.tap()
        XCTAssertTrue(use.waitForNonExistence(timeout: 5), "Using a cover closes the desk.")
        XCTAssertTrue(wait(timeout: 5) { make.label == "Replace cover" }, "The take now has a cover: \(make.label)")
        snapshot("Cover on the jacket", in: app)

        let options = app.buttons["cover-options"]
        options.tap()
        let remove = app.buttons["Remove Cover"]
        XCTAssertTrue(remove.waitForExistence(timeout: 5))
        remove.tap()
        XCTAssertTrue(wait(timeout: 5) { make.label == "Make cover" }, "Removing returns the take to its print.")
        if !isPad { app.navigationBars.buttons.firstMatch.tap() }
        deleteTake(title, in: app)
    }

    // MARK: Helpers

    private func openStyleAndLyrics(in app: XCUIApplication) {
        let disclosure = app.buttons["Style & lyrics"]
        XCTAssertTrue(disclosure.waitForExistence(timeout: 10))
        reveal(disclosure, in: app)
        // A tap while the page still coasts from a swipe only stops it, so tap until the section reports open.
        for _ in 0..<3 where disclosure.value as? String != "Expanded" {
            disclosure.tap()
            _ = wait(timeout: 1.5) { disclosure.value as? String == "Expanded" }
        }
        XCTAssertEqual(disclosure.value as? String, "Expanded")
    }

    private func deleteTake(_ title: String, in app: XCUIApplication) {
        let row = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'take-row-' AND label CONTAINS %@", title)).firstMatch
        XCTAssertTrue(row.waitForExistence(timeout: 5))
        reveal(row, in: app)
        row.press(forDuration: 1.2)
        let item = app.buttons["Delete take"].firstMatch
        XCTAssertTrue(item.waitForExistence(timeout: 5))
        item.tap()
        let confirm = app.buttons["Delete take"].firstMatch
        XCTAssertTrue(confirm.waitForExistence(timeout: 5))
        confirm.tap()
        XCTAssertTrue(row.waitForNonExistence(timeout: 5))
    }

    /// Scrolls until the element lies wholly inside the window, then lets the page come to rest.
    private func reveal(_ element: XCUIElement, in app: XCUIApplication) {
        let window = app.windows.firstMatch.frame
        for _ in 0..<8 {
            if element.waitForExistence(timeout: 1), !element.frame.isEmpty,
               element.frame.minY >= window.minY + 60, element.frame.maxY <= window.maxY - 120 { break }
            app.swipeUp()
        }
        RunLoop.current.run(until: Date().addingTimeInterval(0.8))
    }

    private func wait(timeout: TimeInterval, until condition: @escaping () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        repeat {
            if condition() { return true }
            RunLoop.current.run(until: Date().addingTimeInterval(0.1))
        } while Date() < deadline
        return condition()
    }

    private func snapshot(_ name: String, in app: XCUIApplication) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
