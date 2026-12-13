# Privacy Policy

**App:** Cantis
**Developer:** Prakhar Shukla
**Effective date:** 2026-12-10

## Summary

Cantis generates music on your Mac, iPhone and iPad. Your prompts, lyrics, generation history, imported audio and exported tracks stay on your device. If you turn on iCloud sync for personal sounds, those sounds go to your own private iCloud and your other devices, and nowhere else. The app downloads model weights and, in official monitored builds, sends limited crash and error diagnostics to our GlitchTip service to help fix faults. It has no user accounts, advertising, usage analytics or tracking.

## Information we do not collect

We do not collect, store, or transmit any of the following:

- Personal information (name, email address, phone number, postal address)
- Account credentials — Cantis has no sign-in or account system
- Usage analytics or behavioral profiling
- Advertising identifiers (IDFA, IDFV) or any tracking identifiers
- Contacts, calendars, photos, or other system data
- Location

Cantis does not display advertising, does not use any third-party analytics SDK, and does not share any information with data brokers.

## Information stored locally on your Mac

Cantis stores the following on your device only. None of it leaves the device, except personal sounds you choose to sync to your own iCloud.

- **Generation history** (in SwiftData): the prompts, lyrics, tags, generation parameters (duration, variance, seed), and file paths for tracks you have generated.
- **Music editor sessions** contain local copies of imported or generated audio, channel selections, timeline edits, mixer settings, and any separated parts. These are stored in the Cantis Application Support folder. Instrument separation runs on your Mac. When you choose to install its model, Cantis downloads model files from Hugging Face.
- **Saved presets**: prompts, lyric templates, tags, and parameters you have saved for reuse.
- **Personal sounds** include copies of the recordings you import into Sound library, their captions, prepared training examples, checkpoints and the trained sound. Training and comparison audio stay on your Mac. If you turn on iCloud sync, a sound's recordings, captions and versions also go to your private iCloud (see below); prepared examples and checkpoints never do.
- **Exported audio**: WAV, AAC, or ALAC files written to locations you choose.
- **App settings** (in `UserDefaults`): preferences such as low-memory mode and the active model.
- **Model weights**: AI model files downloaded into `~/Library/Application Support/Cantis/Models/`.
- **Custom model registry** (if you add your own models): a list of HuggingFace repository identifiers in `~/Library/Application Support/Cantis/CustomModels/registry.json`.
- **Local diagnostic logs**: written via Apple's unified logging system (`OSLog`). These are not attached to remote error reports.

## iCloud sync of personal sounds

Sound sync is off until you turn it on, and the choice is made on each device. When it is on, Cantis stores each personal sound in the private database of your own iCloud account, in the app's iCloud container, using Apple's CloudKit:

- the sound's name and its choice of active versions;
- each recording you added to it, with its caption, role and chosen passage;
- each trained or imported version file (a few megabytes to tens of megabytes), with its name, note and training record.

Every field is stored encrypted by CloudKit, and recordings and version files are stored as encrypted CloudKit assets. With Advanced Data Protection on, they are end-to-end encrypted. The data is in your iCloud account, counts against your iCloud storage, and is visible only to devices signed in to that account. We do not operate a server for it and cannot read it. Takes, Library recordings, mixes, prompts, generation history, training workspaces and caches are never synced.

You stay in control:

- **Turn sync off** in Cantis on any device. It stops syncing there and keeps every file on that device.
- **Keep a sound only on one device.** Cantis removes it from iCloud, and your other devices remove their copy.
- **Remove a file from an iPhone or iPad** to free space. It stays in iCloud and can be downloaded again.
- **Delete a sound, recording or version** in Cantis, and it is deleted from iCloud and your other devices.
- **Delete all of Cantis' iCloud data** in Settings → [your name] → iCloud → Manage Storage (System Settings on the Mac). Sync then pauses on your devices, and every sound already on a device stays there.
- **Signing out of iCloud, or into another account,** never deletes your sounds, on the device or in either account. Cantis doesn't mix one account's sounds into another's: after a switch it waits for you, and sounds from the previous account stay on the device without being uploaded to the new one, unless you choose to let one sync there. If you sign back in to the previous account, its sounds sync with it again.
- **A sound, recording or version deleted on another device** is deleted here too, except for recordings and versions whose audio never reached iCloud. This device keeps those, on this device only, and says so.

Apple processes iCloud data under its own privacy policy: <https://www.apple.com/legal/privacy/>.

## Network activity

Cantis uses the network for model downloads and the limited diagnostics described below. Music generation runs locally.

The network destinations are:

- Apple's iCloud (CloudKit), only for sound sync and only when you turn it on.
- `https://huggingface.co` — for model weights. Installing SFT downloads shared components from `Team-AER/ace-step-v1.5-mlx` and SFT weights from `Team-AER/ace-step-v1.5-sft-mlx`. Choosing Base uses `Team-AER/ace-step-v1.5-base-mlx` with the same shared components.
- On Mac, choosing Flash downloads the model and its license from `ACE-Music/ACE-Music-V1-Flash` on Hugging Face. The music plan and audio are generated locally.
- The optional instrument separator downloads its HTDemucs model from `arraypress/stems-demucs` on Hugging Face.
- Any HuggingFace repository you choose to add via the "custom model" feature. If you add a custom model, Cantis fetches its weights from that HuggingFace repository.

When the app downloads model files, HuggingFace receives the standard request metadata that any web request includes — your IP address, a User-Agent string, and the requested file path — under HuggingFace's own privacy policy: <https://huggingface.co/privacy>. We (the developer of Cantis) do not operate that endpoint, do not control or receive that metadata, and do not send any Cantis-specific information along with the request. Specifically, **no prompts, lyrics, generated audio, imported audio, generation history, settings, or device identifiers are transmitted as part of the model download.**

After model downloads, generation works offline. Configured diagnostics can be sent when a network connection is available. No prompts, lyrics, generated audio or generation results are ever sent to any server. The only audio that leaves the device is a personal sound's recordings and versions, sent to your own iCloud when you turn on sound sync.

## Crash and error diagnostics

Official monitored builds use the Sentry Cocoa SDK to send diagnostics to our GlitchTip service at `https://glitchtip.brainfc.uk/`. Reports contain error types, diagnostic code stacks, app release information and SDK metadata. Before sending, the app removes request context, users, breadcrumbs, extras, exception messages and NSError user-info and mechanism text. Stored error events have IP-address scrubbing enabled.

Prompts, lyrics, audio, generated tracks and history are not attached to these reports. Reports are not linked to an app account, and we do not configure advertising or persistent user identifiers. We use diagnostics to investigate application faults, not to profile behavior or track people across apps and websites. Network infrastructure necessarily receives connection metadata, including the source IP address, and its access logs may contain that metadata. Diagnostics follow the service's configured retention policy.

Source builds with no monitoring DSN configured do not send reports. The reporting configuration for a distributed build is set before signing.

## Microphone access

Cantis asks for the microphone for one feature: recording an idea in Record, so you can reimagine it. The system permission prompt explains this with the following text:

> "Cantis records your ideas with the microphone so you can reimagine them. Recordings stay on this Mac."

(On iPhone and iPad the last sentence reads "Recordings stay on this device.") The microphone is open only while the Record page is showing its input level or recording. A recording you keep is stored in your Library on the device, like an imported recording, and is processed by the on-device model when you reimagine it. It is never transmitted off the device.

You can decline microphone access when asked, revoke it later in **System Settings → Privacy & Security → Microphone** on the Mac or **Settings → Privacy & Security → Microphone** on iPhone and iPad, or simply not use Record. Every other feature works without the microphone.

## Imported audio

Cantis lets you drag and drop audio files (WAV, AAC, ALAC, etc.) as input to the cover, repaint, and extract generation modes. Imported audio is read locally through the macOS App Sandbox's user-selected file access. It is processed on-device and is never uploaded.

## Exported audio

When you export a generated track, Cantis writes a WAV, AAC (`.m4a`), or ALAC (`.m4a`) file to the location you choose. Exports are local file writes; nothing is sent over the network.

## Third-party software

Cantis is built with the following open-source libraries. These are compiled into the app and run in-process:

- [`mlx-swift`](https://github.com/ml-explore/mlx-swift) — Apple's MLX framework for on-device machine learning.
- [`swift-collections`](https://github.com/apple/swift-collections) — Standard Swift data structures.
- [`swift-numerics`](https://github.com/apple/swift-numerics) — Numeric protocols and types.
- [`SwiftUI-Shimmer`](https://github.com/markiv/SwiftUI-Shimmer) — A SwiftUI loading-shimmer effect.

The Sentry Cocoa SDK provides the configured GlitchTip diagnostics described above; no Sentry-hosted service is configured. HuggingFace provides model downloads.

## Children's privacy

Cantis is not directed at children under 13 and does not knowingly collect personal information from anyone, including children. Diagnostic reporting follows the limits described above.

## Your control over your data

Because your data stays on your devices (and, for synced sounds, in your own iCloud), you control it directly:

- **Delete a single track**: remove it from the in-app history.
- **Delete all generation history**: remove the SwiftData store and exported audio under `~/Library/Application Support/Cantis/`.
- **Remove model weights**: delete `~/Library/Application Support/Cantis/Models/`.
- **Uninstall**: drag Cantis to the Trash and remove `~/Library/Application Support/Cantis/`. Local data removal is separate from diagnostics already received by the monitoring service.

## Privacy questions

For questions about local data or diagnostic reports, use the contact channels below. The app has no user account identifier that links a diagnostic report to your local generation history.

## Security

Cantis runs in the macOS App Sandbox and requests only the entitlements it needs:

- `com.apple.security.app-sandbox` — App Sandbox (required for Mac App Store).
- `com.apple.security.files.user-selected.read-write` — read and write files you explicitly choose or drag in.
- `com.apple.security.device.audio-input` — microphone access for audio-to-audio (only when you use it).
- `com.apple.security.network.client` — outbound HTTPS requests for model downloads and configured diagnostics.
- `com.apple.developer.icloud-services` (CloudKit) and `com.apple.developer.icloud-container-identifiers` (`iCloud.app.aer.cantis`) — sound sync through your private iCloud database, used only when you turn it on.
- `com.apple.developer.aps-environment` — silent push notifications from iCloud that tell Cantis another of your devices changed a sound.

If you discover a security or privacy issue, please report it privately using GitHub Security Advisories on the Cantis repository (see [SECURITY.md](SECURITY.md)) rather than a public issue.

## Changes to this policy

If this policy ever changes, the new version is committed to the Cantis repository and the **Effective date** at the top of this document is updated. The full revision history is available in git.

## Contact

Cantis is maintained by an individual developer. For privacy-related questions, please use GitHub:

- **General questions**: open an issue on the Cantis GitHub repository.
- **Security or privacy vulnerabilities**: use GitHub Security Advisories on the Cantis GitHub repository (per [SECURITY.md](SECURITY.md)). Please do not file public issues for vulnerabilities.
