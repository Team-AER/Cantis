# Cantis for iPhone and iPad

## Product

A musician can sketch a track on an iPhone, audition variations and export a take. On iPad the same app also acts as a small mixing desk. Each device owns its files. A shared WAV is the handoff between devices. A clean install must be useful for editing audio before the musician installs generation weights.

## Delivery requirements

| Workflow | User outcome | Acceptance |
| --- | --- | --- |
| Set up | Download Flash after reviewing its terms, download Detailed, or use a prepared mobile pack through Files or Finder | The download checks free space first, continues in the background and across relaunches, shows its phase and bytes inline with Cancel and Resume, verifies every file against the pinned catalog and the stage manifests, and installs atomically. Fast is an optional add-on once Detailed is installed. Models still identifies a copied folder, checks it again after copying, and distinguishes device generation from simulator use. Existing installed packs work in place. |
| Compose | Start from words, saved settings or a recording | Edit a brief, tags and lyrics. Choose 15s or 30s. Start with Flash at 15 steps on supported devices. Keep SFT at 60 steps for clips and other hardware. Advanced controls only expose parameters consumed by inference. |
| Transform audio | Reimagine a source, repaint a range or match a reference | The selected mode requires the appropriate local audio. Bound decoding to the selected geometry and show how long or short inputs are handled. |
| Monitor | Understand progress, cancel, and inspect past attempts | Show the current stage, its measured percentage and Cancel. Save wall time and exact or sampled peak in the per-take report. Keep background cancellation, the 2.5 billion byte guard, old reports and audio. The guard is sampled and cancellation is cooperative. |
| Library | Find, audition, share and reuse work | Search and favorite takes, play/pause and seek, export audio, reuse a brief. Incomplete takes retain diagnostics. Keep saved settings and source recordings on-device. |
| Mix | Build a local arrangement from Files and generated takes | Save and reopen sessions, control trim, position, gain, pan, mute and solo, audition and export a stereo WAV. Support track export, model-free channel and tonal/transient separation, Mix Check and sending a trimmed lane back to Compose. |
| Adapt | Complete the same workflows on either screen | Use compact navigation on a phone or narrow iPad window and a persistent sidebar when there is space. Support touch, Dynamic Type and accessible control labels. |

## Capability boundaries

Flash runs locally with Apple Core AI on physical iPhones and iPads in the 8 GB RAM class or higher (at least 7 billion reported physical bytes, Metal Apple 7 or later). It uses a separate verified 7.72 GB checkpoint, maps weights on demand for each diffusion layer, and decodes one channel at a time in 28-frame windows with 12 frames of context on each side. Personal sounds and clips require Detailed or Fast.

The Core AI configuration uses the original 2B weights, fixed-duration decoder graphs and shared text encoder and codec. The measured reduction comes from fixed geometry and mapped weights. SFT takes about 9.5 GB on disk. A separate installed Turbo pack may be selected. The generation path must never automatically request a larger desktop model or substitute a lower step count. Model-free playback, library and mix actions remain available independently of setup. Preserve personal-sound source recordings and the ability to reuse them for reference conditioning. Personal sounds reach mobile through the musician's own iCloud (or an imported version file), and rendering with a tuned version runs on mobile for Fast and Detailed. Tuning a sound (MLX training) and same-seed comparison stay on Mac and need a separate training stack before they could move. Base instrument-layer generation and learned stem separation each require an additional model. Keep these as explicit gaps until separately validated on mobile.

## Feature decisions

| Mac capability | Mobile design |
| --- | --- |
| Easy and Advanced generation, starter and user presets | One editable draft with a preset picker and an Advanced disclosure. Disk-backed source selections survive relaunch. |
| Sound library | A **Sounds** tab (third, ⌘3) shows the musician's sounds from iCloud: recordings, versions per model, where each file is, and arrivals from the Mac. Compose and Record render with the version that fits the chosen model and say in place when it isn't tuned for it or isn't downloaded. Recordings play on demand and can condition a take or become mix tracks. iPhone and iPad keep each sound's active versions and fetch the rest on request. Tuning and same-seed comparison stay on Mac. |
| Playback and mix editing | Native transport, waveform and scrubber, track mixer, bounded file processing and system share sheets. The Mac live FFT display, tempo alignment tools and full piano onboarding tour are outside this build. |
| Model management | Download Flash independently or Detailed followed by optional Fast from Hugging Face in the app: the mobile layout of the published packs and weights, pinned to the catalog's commits, staged and verified before it is installed. Importing a prepared mobile pack or reusing an installation through Files still works. Custom and XL packs, Base, and full desktop model downloads are outside the mobile model contract. A Mac with Detailed or Fast installed shares it as a `.cantismodel` package through the share menu (usually AirDrop); opening it on the device or from Files imports and verifies it against its `Info.json` like a prepared folder. |
| Project handoff | Share finished audio or aligned tracks. Mix sessions and history are local to each installation. |

## Release checks

Build the device binary for both families and launch the simulator build at phone and tablet sizes. Exercise real file-backed studio flows without a new full phone benchmark. Treat previously observed performance as baseline evidence. New audio-conditioned modes and simultaneous studio activity need physical-device profiling before making new memory or speed claims. See the [interaction storyboard](MOBILE_STORYBOARD.md). Debug builds accept `--ui-demo-sounds <scene>` (`off`, `shelf`, `arrival`, `sound`, `compose`, `record`, `untuned`, `not-here`, `storage-full`, `account-changed`, `not-signed-in`, `not-in-build`, `storage`, `held`), which runs the real sync engine against an in-memory iCloud in a temporary folder so each Sounds state can be checked without an account. `--ui-model-download <downloading|checking|installing|stopped|fast>` shows the in-app model download in that state without touching the network. Release builds have no demo path.

## Build 4 verification

The signed 1.1.0 archive declares both device families and OS 27.0 as its minimum. Its two bundled decoder graphs match the digests from the earlier iPhone 17 benchmark. A Release build launched on iPhone 17 and iPad Air simulators. Four mobile XCTest cases passed on each, including the preset, mix, reimagine and draft-restoration flow. The Mac regression suite ran 158 tests with four skips and zero failures.

Targeted checks with the actual prepared SFT pack on Mac exercised VAE encoding, cover hints and reference conditioning at 375 and 750 latent frames. Only the earlier text-generation build has on-device peak and timing measurements. Audio-conditioned modes, iPad inference and peak footprint for this expanded studio still need physical-device verification. [Earlier benchmark](../tools/coreai/dit/README.md#iphone-17-render-measurements)
