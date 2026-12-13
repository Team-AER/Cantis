# Release Checklist

## Code and Quality

- [ ] `swift build` succeeds with no warnings.
- [ ] `tools/check.sh` passes, and the full CI build on `main` is green.
- [ ] Full `swift test` (including MLX integration suites) passes locally in Xcode against real weights.
- [ ] No debug code, private paths, or credentials committed.

## Engine and Inference

- [ ] First-launch onboarding (`SetupView`) offers Flash by default and downloads the verified model cleanly on a fresh `~/Library/Application Support/Cantis/Models/` directory.
- [ ] A fresh SFT or Base installation downloads one generator plus the shared encoders. Switching models reuses installed `vae/` and `text/` files. Deleting a model preserves components referenced by other models.
- [ ] `tools/convert_weights.py --variant xl-turbo` produces a directory the engine can load.
- [ ] End-to-end text-to-music generation succeeds in each implemented mode (`text2music`, `cover`, `repaint`, `extract`).
- [ ] CFG knob is applied for `base` / `sft` and ignored for `turbo` / `xl-turbo` (CFG-distilled).
- [ ] Engine shuts down cleanly on app quit (no orphaned MLX allocations or file handles).

## Application

- [ ] Onboarding overlay disappears once `modelState` reaches `.ready`.
- [ ] Studio toolbar offers Download Model before installation, Generate with a usable model, and Cancel while generating.
- [ ] Generation, playback, export (WAV / AAC / ALAC), history, and presets all functional.
- [ ] Log viewer window opens via Window menu and displays logs correctly.
- [ ] App appears in Dock and gets keyboard focus (AppDelegate `setActivationPolicy(.regular)`).
- [ ] Low-memory mode toggle takes effect on next launch (halves `MLX.Memory.cacheLimit`).

## Sandbox and Distribution

- [ ] App Sandbox enabled (`com.apple.security.app-sandbox` = `true`).
- [ ] Network entitlement allows HuggingFace downloads and iCloud.
- [ ] User-selected file entitlement covers audio import and export panels.
- [ ] Hardened Runtime enabled for direct distribution.
- [ ] Notarization succeeds for the signed build.

## iCloud Sound Sync

Do these once per developer team before the first signed build with sound sync, then check them each release.

- [ ] In the Apple Developer portal (or Xcode ▸ Signing & Capabilities), the App ID `app.aer.cantis` has **iCloud** with **CloudKit** and **Push Notifications** enabled, and the container `iCloud.app.aer.cantis` exists and is assigned to it. The Mac and the iPhone/iPad app share this App ID and container.
- [ ] Both targets show iCloud (CloudKit, container `iCloud.app.aer.cantis`) and Push Notifications in Signing & Capabilities, matching `Cantis/Entitlements.plist` and `CantisMobile/CantisMobile.entitlements`. Let Xcode regenerate the provisioning profiles; a profile made before the capabilities were added won't sign.
- [ ] The iPhone/iPad target lists **Background Modes ▸ Remote notifications** (`UIBackgroundModes` includes `remote-notification` in `CantisMobile/MobileInfo.plist`).
- [ ] `aps-environment` is `development` in source. Xcode writes `production` into App Store and Developer ID builds; check the signed build's entitlements with `codesign -d --entitlements - Cantis.app`.
- [x] In the CloudKit Console, the development schema has the record types `Sound`, `SoundClip`, `SoundVersion` and `SoundFile` (created by the first sync from a development build), and it has been **deployed to production** before release (done 2026-12-10 for 1.2.0; deploy again whenever a record type or field changes). Fields are encrypted and none needs an index.
- [ ] With two devices on the same Apple Account: turn sync on, train a version on the Mac, and see it arrive on the other Mac and on iPhone/iPad (active version downloaded, others on request). Rename on one device and see it on the other; delete and see it go; turn sync off and check that every local file stays.
- [ ] Developer ID (direct download) builds of the Mac app carry `com.apple.developer.icloud-container-environment` = `Production` (capital P). CloudKit reads this key to choose the development or production environment, and a Developer ID build has nothing but its signature to tell it. Not yet verified on a real Developer ID build: Apple's forum answers say distribution profiles supply `Production`, but builds have also been reported to land in the wrong environment. Use a Developer ID provisioning profile that includes iCloud and Push Notifications, export with `iCloudContainerEnvironment` = `Production` in the export options if the exporter offers it, and before notarizing confirm the key, `com.apple.developer.aps-environment` = `production` and the container identifier with `codesign -d --entitlements - Cantis.app`. Then check in the CloudKit Console that the build's records land in Production. Don't add the key to `Cantis/Entitlements.plist`: development builds must stay on the development environment.
- [ ] A build without the capability (`swift build`, or Xcode with `CODE_SIGNING_ALLOWED=NO`) launches and reports that iCloud isn't available in this build.

### First run on real devices

The unit tests use an in-memory server. Check each with two Macs and an iPhone or iPad on one test Apple Account, using a development build, before the first release with sync, and again after any change to `CloudKitSoundTransport`.

**Verified on 2026-12-10 against real iCloud** (development environment; `docs/DEVELOPMENT.md` ▸ Sounds sync against real iCloud, plus an iPhone 17 running a development build): the signed, unsandboxed Debug Mac build reaches CloudKit; the first sync creates the `Sounds` and `SoundFiles` zones; a sound with three recordings and a Fast version uploads (9 records, 31 MB); another Mac home and the iPhone receive it, the iPhone downloading only the active version, and every file matches the maker's SHA-256 byte for byte; a render with the downloaded version is identical to the maker's; a rename on the Mac reaches the running iPhone by push in about a second; a rename on the iPhone reaches the Mac's incremental fetch; edits merge without re-uploading or re-downloading; a delete removes all 9 records and another home removes the sound and its files. A later run (a sound with recordings only, from `make-plain`): the iPhone, opened after being locked, removed the deleted sound and received the new one; a rename on the iPhone reached iCloud and then the Mac by push, with polling off, about two minutes after the rename (CKSyncEngine fetched only the renamed Sound record). This run found and fixed three bugs: the Library's SwiftData store failing to load once the app has the iCloud entitlement, an iPhone launch crash (Compose's view type was too deep for the main thread's stack), and the Mac never fetching other devices' changes while `CKSyncEngine` synced automatically (the Mac now drives it). Still to check: account changes, quota and removal, and the sandboxed app launched from Finder.

- [ ] **Sandbox.** The sandboxed, signed app reaches CloudKit when launched from Finder, not only from Xcode (macOS reports describe the sandbox refusing `com.apple.cloudd` outside Xcode).
- [ ] **Zones.** The first sync creates the `Sounds` and `SoundFiles` zones in the private database (CloudKit Console ▸ the container ▸ Private Database ▸ Zones) and a second device finds them.
- [ ] **Encrypted fields.** Every field shows as encrypted in the CloudKit Console schema, records save, and a fetched record decodes on another device.
- [ ] **Assets.** A recording and a version upload; another Mac downloads them; an iPhone downloads only active versions, then another on request, with progress. Each downloaded file arrives whole and passes its checks (the transport copies CloudKit's cached asset before the fetch completes). Try a recording near 250 MB, and confirm what `CKSyncEngine` does with a batch over the request limit (`limitExceeded`): split batches or report each record.
- [ ] **Push.** An edit on one device reaches another within a minute with the app in the background, without a manual refresh (check the device log for "Sync" lines), and an iPhone woken by a push fetches without downloading.
- [ ] **Account change.** Sign out and back in to the same account: sync carries on. Switch to a second account: Cantis waits, "Use this account" brings that account's sounds, and the first account's sounds stay on the device and out of the second. Switch back: they rejoin the first account and nothing is deleted from it on any device.
- [ ] **Quota.** Fill the test account's iCloud storage: Cantis says iCloud is full, small records still go up, and it catches up once there's room, without retrying in a loop.
- [ ] **Removal.** Delete Cantis' data in iCloud settings: every device pauses with its sounds intact, and turning sync on uploads them again.

## Documentation

- [ ] `README.md` reflects current features, requirements, and quick-start.
- [ ] `CHANGELOG.md` updated with notable changes.
- [ ] `AGENTS.md` is current with codebase structure and conventions.
- [ ] New settings or `DiTVariant` options documented in `DEVELOPMENT.md`.
- [ ] `docs/ARCHITECTURE.md` matches the current state machine and inference layout.

## Community and Governance

- [ ] `LICENSE`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md` present and current.
- [ ] Issue and PR templates remain aligned with the workflow.

## Release Prep

- [ ] Verify the Mac listing includes the Flash model credit and the [ACE Music](https://acemusic.ai) link. Keep the app and window titles as Cantis.

- [ ] Tag/version prepared.
- [ ] Release notes summarize user-visible changes and known limitations.
- [ ] App version string updated in `CantisApp.swift` (`applicationVersion`).
