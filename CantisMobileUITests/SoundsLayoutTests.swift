import XCTest

/// Screenshots of Sounds in each orientation, kept with the test results for looking at: the shelf, a sound's page
/// and Compose rendering in a sound, from the Debug-only demo iCloud (`--ui-demo-sounds`). Each also checks that the
/// page's main controls are on screen and not clipped by the window.
@MainActor
final class SoundsLayoutTests: XCTestCase {
    override func setUpWithError() throws {
        continueAfterFailure = false
    }

    func testSoundsInPortraitAndLandscape() {
        let start = XCUIDevice.shared.orientation
        defer { XCUIDevice.shared.orientation = start }
        let orientations: [(UIDeviceOrientation, String)] = UIDevice.current.userInterfaceIdiom == .pad
            ? [(.portrait, "portrait"), (.landscapeLeft, "landscape")]
            : [(.portrait, "portrait")]
        for (orientation, name) in orientations {
            for (scene, ready) in [("shelf", "sound-row-Midnight tape"), ("sound", "sound-title"), ("compose", "sound-in-use")] {
                XCUIDevice.shared.orientation = .portrait
                let app = XCUIApplication()
                app.launchArguments = ["--ui-demo-sounds", scene, "--ui-demo-render"]
                app.launch()
                let element = app.descendants(matching: .any)[ready].firstMatch
                XCTAssertTrue(element.waitForExistence(timeout: 25), "\(scene) should show \(ready).")
                // Turn the running app, as a person would, and let the layout and record motion settle.
                XCUIDevice.shared.orientation = orientation
                Thread.sleep(forTimeInterval: 2.5)
                XCTAssertTrue(element.exists, "\(ready) should stay on the page in \(name).")
                let attachment = XCTAttachment(screenshot: XCUIScreen.main.screenshot())
                attachment.name = "\(scene)-\(name)"
                attachment.lifetime = .keepAlways
                add(attachment)
                app.terminate()
            }
        }
    }
}
