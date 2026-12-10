import XCTest

/// Sounds against the Debug-only demo iCloud (`--ui-demo-sounds <scene>`, see `MobileSoundsDemo`): the real sync
/// engine fetches a Mac's sounds from an in-memory iCloud, so each state can be reached without an iCloud account.
@MainActor
final class SoundsDemoTests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    private func launch(_ scene: String, render: Bool = false) -> XCUIApplication {
        let app = XCUIApplication()
        app.launchArguments = ["--ui-demo-sounds", scene] + (render ? ["--ui-demo-render", "--ui-demo-render-seconds", "3"] : [])
        app.launch()
        return app
    }

    func testFirstVisitExplainsSyncAndOffersImport() {
        let app = launch("off")
        let turnOn = app.buttons["sounds-turn-on"]
        XCTAssertTrue(turnOn.waitForExistence(timeout: 10), "With sync off, Sounds opens on what turning it on does.")
        XCTAssertTrue(app.staticTexts["Your iCloud, nobody else’s"].exists)
        XCTAssertTrue(app.buttons["sounds-import-intro"].exists)
        snapshot("Sounds, sync off", in: app)
        turnOn.tap()
        XCTAssertTrue(row("sound-row-Midnight tape").waitForExistence(timeout: 20),
                      "Turning sync on brings the Mac's sounds here.")
        snapshot("Sounds, first sync", in: app)
    }

    func testShelfShowsWhereEachSoundIs() {
        let app = launch("shelf")
        let midnight = row("sound-row-Midnight tape")
        XCTAssertTrue(midnight.waitForExistence(timeout: 20))
        XCTAssertTrue(row("sound-row-Choir in the stairwell").waitForExistence(timeout: 10))
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "Tuning happens in Cantis on a Mac")).firstMatch.exists)
        snapshot("Sounds shelf", in: app)
        midnight.tap()
        let title = app.staticTexts["sound-title"]
        XCTAssertTrue(title.waitForExistence(timeout: 5))
        XCTAssertEqual(title.label, "Midnight tape")
        XCTAssertTrue(app.descendants(matching: .any)["sound-version-3"].firstMatch.exists)
        snapshot("A sound", in: app)
    }

    func testTurningICloudOffAsksWhenSomethingIsOnlyThere() {
        let app = launch("shelf")
        let choir = row("sound-row-Choir in the stairwell")
        XCTAssertTrue(choir.waitForExistence(timeout: 20))
        XCTAssertTrue(app.descendants(matching: .any)["sound-download-Choir in the stairwell"].waitForExistence(timeout: 10),
                      "The choir stays in iCloud until asked for.")
        app.buttons["sounds-cloud-menu"].tap()
        let toggle = app.switches["Keep sounds in iCloud"].exists ? app.switches["Keep sounds in iCloud"] : app.buttons["Keep sounds in iCloud"]
        XCTAssertTrue(toggle.waitForExistence(timeout: 5))
        toggle.tap()
        let question = app.staticTexts.containing(NSPredicate(format: "label BEGINSWITH %@", "Turn off iCloud for sounds")).firstMatch
        XCTAssertTrue(question.waitForExistence(timeout: 5), "Turning iCloud off asks first while files are only in iCloud.")
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "stays usable")).firstMatch.exists)
        snapshot("Turning iCloud off", in: app)
        app.buttons["Turn Off iCloud"].tap()
        XCTAssertTrue(wait(timeout: 5) { choir.label.contains("turn iCloud on to get it") },
                      "A sound only in iCloud waits for iCloud rather than failing: \(choir.label)")
        snapshot("iCloud off", in: app)
    }

    private func wait(timeout: TimeInterval, until condition: () -> Bool) -> Bool {
        let end = Date().addingTimeInterval(timeout)
        while Date() < end {
            if condition() { return true }
            RunLoop.current.run(until: Date().addingTimeInterval(0.2))
        }
        return condition()
    }

    func testAnArrivalIsAnnouncedAndLeadsToCompose() {
        let app = launch("arrival")
        let card = app.descendants(matching: .any)["sounds-arrival"]
        XCTAssertTrue(card.waitForExistence(timeout: 25), "A version from the Mac is announced on the shelf.")
        snapshot("Arrival", in: app)
        app.buttons["sounds-arrival-compose"].tap()
        XCTAssertTrue(app.descendants(matching: .any)["sound-in-use"].waitForExistence(timeout: 5),
                      "Use it in Compose puts the sound in Compose.")
    }

    func testComposeSaysWhichVersionItUses() {
        let app = launch("compose", render: true)
        let row = app.descendants(matching: .any)["sound-in-use"]
        XCTAssertTrue(row.waitForExistence(timeout: 20))
        XCTAssertTrue(app.staticTexts.containing(NSPredicate(format: "label CONTAINS %@", "tuned for Detailed")).firstMatch.exists)
        snapshot("Compose in a sound", in: app)
        app.buttons["sound-in-use-remove"].tap()
        XCTAssertTrue(row.waitForNonExistence(timeout: 5), "× renders without the sound.")
    }

    func testANotTunedSoundOffersTheOtherModel() {
        let app = launch("untuned", render: true)
        let issue = app.descendants(matching: .any)["sound-in-use-issue"]
        XCTAssertTrue(issue.waitForExistence(timeout: 20))
        snapshot("Not tuned for Fast", in: app)
        let switchModel = app.buttons["sound-in-use-switch"]
        XCTAssertTrue(switchModel.exists)
        switchModel.tap()
        XCTAssertTrue(issue.waitForNonExistence(timeout: 5), "Rendering with Detailed clears the issue.")
    }

    func testWhatGetsInTheWayIsSaidWithItsAction() {
        for (scene, title) in [("storage-full", "iCloud storage is full"),
                               ("account-changed", "A different iCloud account is signed in"),
                               ("not-signed-in", "Not signed in to iCloud")] {
            let app = launch(scene)
            XCTAssertTrue(app.staticTexts[title].waitForExistence(timeout: 25), "\(scene) should say \(title).")
            XCTAssertTrue(app.buttons["sounds-problem-action"].exists)
            snapshot(title, in: app)
            app.terminate()
        }
    }

    /// A sound on the shelf: a row on a phone, a sleeve in the grid on iPad.
    private func row(_ identifier: String, in app: XCUIApplication? = nil) -> XCUIElement {
        (app ?? XCUIApplication()).descendants(matching: .any)[identifier].firstMatch
    }

    private func snapshot(_ name: String, in app: XCUIApplication) {
        let attachment = XCTAttachment(screenshot: app.screenshot())
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}
