# Development Guide

### Mac treble model

Run `tools/fetch_treble.sh` before building the Mac target in Xcode or rendering from SwiftPM. It stages the pinned [4.52M checkpoint](https://huggingface.co/Team-AER/cantis-subband-lbm-4.52m) under `~/Library/Caches/CantisBuild`. To reuse a verified local file, set `CANTIS_TREBLE_FILE` to its absolute path in the shell or as an Xcode build setting. Xcode verifies and embeds the model in the Mac app. SwiftPM uses the cache for development. The weight-free tests run without it.

Keep the CPU pass free of runtime compilation. The App Sandbox blocks the compiler that MLXNN uses for fused SiLU and GELU. A debug render can hide this failure through cached kernels. After building the tests with the model available, run the following check in a fresh temporary directory. Both checkpoint tests must run without skips and the CPU kernel cache must stay empty.

```sh
(
  set -eu
  scratch=$(mktemp -d)
  trap 'rm -rf "$scratch"' EXIT
  TMPDIR="$scratch/" swift test --skip-build --filter TrebleRestorationTests
  test -z "$(find "$scratch/mlx" -name '*.so' -print 2>/dev/null)"
)
```

For release testing, generate a short take in TestFlight. Confirm that a take which shows “Restoring treble” reaches Library and plays after relaunch. Repeat with Restore treble off and verify the choice survives relaunch.

## Prerequisites

- macOS 27 or later with the latest Xcode 27 and Swift 6.4
- Apple Silicon (M1 or later)
- Internet connection (for the first-launch model download)
- Python for offline model tooling. The Core AI pack builder was verified with Python 3.13.

## Running the App

### From Xcode

Open `Package.swift` in Xcode, select the `Cantis` executable target, and run (Cmd+R). For the bundled app and signing settings, open `Cantis.xcodeproj`. Both target macOS 27. SPM executables do not inherit the Xcode app target's sandbox entitlements.

### Without the project's signing team

The Xcode project signs with the project's team, which owns the iCloud container `iCloud.app.aer.cantis`. Without membership of that team you can still build and run everything except iCloud sync of personal sounds, which then reads "iCloud isn't available in this build" and never touches CloudKit:

- **Mac:** `swift run Cantis`, or `Package.swift` in Xcode. These binaries carry no entitlements.
- **Mac app bundle or iPhone/iPad simulator from `Cantis.xcodeproj`:** build with signing turned off, for example `xcodebuild -scheme "Cantis Mobile" -destination 'platform=iOS Simulator,name=iPhone 17' CODE_SIGNING_ALLOWED=NO build`. Don't switch the targets to your own team with the iCloud capability still on: your team can't use the container, so signing fails.
- **A physical device** needs a team. Use your own locally, remove the iCloud and Push Notifications capabilities from the target for that build, and don't commit the change.

The check is `CloudEntitlement.hasCloudKit(container:)`, which reads the running app's own entitlements, so no setting is needed. To work on sync itself, use the in-memory server in `CantisTests/Helpers/FakeSoundCloud.swift` (`swift test --filter SoundSyncTests`).

### From the terminal

```bash
swift run Cantis
```

On first launch, review the active model’s download in the studio, or choose **Explore first** to work on a brief. On macOS 27 or later, the built-in ACE-Step model's Core AI pack downloads with it once it is published (see [publishing packs](../tools/coreai/README.md#publish-the-built-in-packs)). Custom models take a pack folder you build. The first ACE-Step generation loads all four Core AI components, tokenizes the brief and renders audio in the app process.

## Converting XL or Custom Weights

The Turbo, SFT, and Base variants are pre-converted and download from HuggingFace directly. The converter includes XL targets, although `DiTVariant.isAvailable` currently hides XL from the standard model picker. Treat XL conversion as developer tooling, not a supported in-app selection. The in-app installer retrieves shared components with the selected built-in model. For offline XL conversion, prepare Turbo first:

```bash
uv run --with numpy --with safetensors --with huggingface_hub tools/convert_weights.py --variant turbo
uv run --with numpy --with safetensors --with huggingface_hub tools/convert_weights.py --variant xl-turbo
```

The converter reads safetensors and the serialized silence latent without a runtime PyTorch dependency. Raw downloads are cached under `~/.cache/cantis-weights`; allow room for source and converted files. `--help` lists cache/output/dtype options.

Output is written into `~/Library/Application Support/Cantis/Models/<variant-directory>/`. See `tools/convert_weights.py` for flags and `modeling_acestep_v15_turbo.py` for the reference PyTorch model used by the converter.

## Building a Core AI pack

Once the full converted model folder exists, run the following command in the development environment from the [pack guide](../tools/coreai/README.md). The output directory must be new. For a custom model, choose **Choose a pack folder…** in Cantis and select it when the build finishes. Built-in packs are published with `tools/coreai/publish_packs.py`.

```sh
python tools/coreai/build_pack.py '/path/to/converted/model' '/path/to/exports/Turbo Core AI'
```

The original weights stay installed. The text encoder, audio VAE and conditioning graph each bind to the exact source checkpoint SHA-256. The DiT graph reads compatible external weights. Pack construction and installation publish all four components together.

## Package a local app preview

Run `tools/build_app_bundle.sh` to build a debug `Cantis.app` and print its path. The default bundle supports installing a local pack from Settings. To include packs with the app, point the script at the preview’s `Models` folder, or at a directory containing your own exports. It accepts `Turbo Core AI`, `SFT Core AI` and `Base Core AI`, or the lowercase folder names `turbo`, `sft` and `base`. Each included variant folder must contain the `dit`, `text` and `vae` exports from the pack builder. You can include any subset.

```sh
CANTIS_COREAI_PACKS_DIR='/path/to/packs' tools/build_app_bundle.sh
```

Use Xcode 27 with the Metal Toolchain installed to reproduce the generation and training preview. Set `CONFIGURATION=release` for an optimized build. The script verifies each compiled graph’s digest and embeds the four components in `Contents/Resources/CoreAI/<variant>`. It also embeds the compiled MLX shaders for local training when the build produces them. With Xcode 27’s default SwiftPM build system, the script ad-hoc signs and verifies the app. Original checkpoints and tokenizer files are installed through the app’s usual model download or local setup. Pack exports and model files belong outside the repository.

## Mobile Flash checks

Use the Cantis Mobile scheme on a physical device with an isolated library and a verified Flash installation. Launch with `--render-preset 15` or `--render-preset 30` to exercise the device default. Add `--render-profile flash` for an explicit selection. Debug builds and optimized builds compiled with `CANTIS_BENCHMARK` also accept `--render-prompt`, `--render-lyrics` and `--render-seed`. The prompts and lyrics should be non-sensitive test inputs. Check the resulting audio and `Documents/Renders/<id>/metrics.json` for the actual profile, completion, peak footprint and elapsed time. A Debug simulator can show Flash controls with `--ui-show-flash`. It cannot run the renderer.

## Running tests

`tools/check.sh` builds the Swift package, runs the deterministic model, service, engine-state, view-model and sound-library tests, and checks the Python tools' syntax. Pull requests run it on the `xcode-27` GitHub-hosted image, together with a small, weight-free Core AI graph whose adapted outputs are compared against NumPy. Pushes to `main` also build the iPhone and iPad app for devices and simulators. Docs-only changes skip CI. [GitHub’s runner catalog](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) · [Xcode 27 image](https://github.com/actions/runner-images/blob/main/images/macos/xcode-27-arm64-Readme.md)

```sh
tools/check.sh
```

On an Apple silicon Mac with Metal, run `SoundLoRATrainerTests` to exercise synthetic training for each model's objective, frozen weights and optimizer restoration. Run the MLX suites from Xcode when the SwiftPM build lacks the MLX Metal shader library. Real-weight tests are opt-in. Set the appropriate environment variable for the test process.

```sh
CANTIS_TEST_TURBO_DIRECTORY='/path/to/converted/turbo' \
  swift test --filter SoundTrainingIntegrationTests
CANTIS_TEST_MODEL_DIRECTORY='/path/to/converted/model' CANTIS_TEST_MODEL_VARIANT=turbo \
  swift test --filter CoreAIGenerationTests
```

The isolated render check uses the Mac default on a fresh profile. Review the Flash terms in Settings → Models in the isolated profile before running an automatic Flash take.

Run the Flash reference and audio tests on Apple silicon with the model installed. The suite compares the tokenizer, cached language model, diffusion and decoder to upstream MLX reference values and renders a 20-second take with lyrics. Set `CANTIS_FLASH_SAMPLE` to a new WAV path to keep the result. Set `CANTIS_FLASH_NETWORK=1` to also test an interrupted download using the small pinned license file.

```bash
CANTIS_FLASH_DIRECTORY="$HOME/Library/Application Support/Cantis/Models/ace-music-v1-flash" \
    swift test --filter FlashTests
```

The Core AI generation check needs the matching pack and macOS 27+. It verifies 48 kHz stereo output from all four production modes. Use `sft` and the matching model directory to render an eight-second text prompt with Detailed's 60-step settings. The other cases use one-second clips. Base also exercises classifier-free guidance. Training tests use actual local Turbo weights and can compare base and adapted audio when a Turbo pack is installed.

Personal sounds on any model: the tiny adapted decoder from [`tools/coreai/dit`](../tools/coreai/dit/README.md) drives `CoreAIDecoderAdapterTests` (resident and mapped blocks, guidance, model checks) through `CANTIS_TEST_TINY_DECODER_PACKAGE` and `CANTIS_TEST_TINY_DECODER_FIXTURE`. `MobileDecoderVersionTests` compares the iPhone and iPad decoder graph with the Mac's on real weights and a real version (`CANTIS_TEST_MODEL_DIRECTORY`, `CANTIS_TEST_MODEL`, `CANTIS_TEST_VERSION`). For the whole path in the app, a Debug build run as a render check with `--ui-sound-check turbo|sft|base` tunes a sound on synthetic recordings through `SoundTrainingService`, pauses and resumes once, renders with and without the version (also with "Use less memory") through `NativeInferenceEngine`, runs the listening comparison and checks the not-tuned state, then quits; see `Cantis/Services/SoundCheck.swift`.

### Sounds sync against real iCloud

`--ui-render-check --ui-sync-check <role> --ui-sync-check-exchange <folder>` (Debug only, `Cantis/Services/SoundSyncCheck.swift`) proves Sounds sync end to end on the iCloud account the build is signed for, in its development environment. It needs an Xcode Debug build of the `Cantis` target signed with the iCloud and Push Notifications capabilities, run unsandboxed (the render check refuses a sandboxed launch), with `CFFIXED_USER_HOME` set to an isolated home that has the Fast model installed as the sound check expects. Two homes on one Mac act as two devices; the exchange folder carries `made.json`, `received.json`, `confirmed.json` and the maker's render between launches. Each home keeps its library and sync state in `<home>/RenderCheck/SyncCheck`, so a role can rely on what an earlier launch of that home did.

| Role | Home | What it proves |
| --- | --- | --- |
| `make` | A (fresh) | Entitlement and account; a "Sync check …" sound from three synthetic recordings, tuned on Fast (`--ui-sound-check-steps`, default 6) and rendered (15 s, fixed seed); sync on; everything in iCloud; upload time and bytes. Writes `made.json` and `made.wav`. |
| `make-plain` | A (fresh) | A sound from three synthetic recordings and no version (name with `--ui-sync-check-name`), so it needs no model; sync on; everything in iCloud. Writes `made.json` with only the sound's id and name, enough for `watch`, `rename`, `delete` and `gone` (and for a rename made on an iPhone while `watch` runs). |
| `receive` | B (fresh) | The sound arrives; with `--ui-sync-check-policy everything` every file downloads, with `active` (iPhone and iPad) only the active version, then one recording on request with its progress callbacks. Files match the maker's SHA-256 and size; the version validates for Fast; the render matches the maker's within 1e-4; the arrival is announced once. Renames the sound and edits a caption, and writes `received.json`. |
| `confirm` | A | After a relaunch, the rename and caption arrive, no file is uploaded or downloaded again. Writes `confirmed.json`. |
| `watch` | B | With `--ui-sync-check-expect-name <text>`, waits for that name without refreshing after the first sync and reports whether a push brought it and how long it took. A missing push is a `note`. |
| `rename` | A | With `--ui-sync-check-name <text>`, renames the sound and waits until it is sent. Run it while `watch` runs. |
| `delete` | A | Deletes the sound and waits until iCloud confirms the deletes. |
| `gone` | B | Waits until the sound and its files are gone, and checks no other sound changed. |
| `survey` | C (fresh) | Lists every record in the two zones, from scratch. With `--ui-sync-check-purge`, deletes every record of a sound named "Sync check …" and nothing else. |

Every result is a `RENDER CHECK SYNC` line marked `ok`, `FAIL` or `note`, and the last line is `SYNC CHECK PASSED` or `SYNC CHECK FAILED: …`; the exit code is 0 or 1. Each wait gives up after `--ui-sync-check-timeout` seconds (default 300) and prints the sync status, every item state, the engine's counters and the last raw CloudKit error. Debug builds also log each raw CloudKit error (domain, code, description) where the transport maps it, in the `Sync` log category.

Two homes on one Mac see each other's changes through ordinary incremental fetches, so every role works on one Mac. A push, though, isn't delivered to the device that made the change, so `watch` needs the change to come from another device (an iPhone or iPad running a development build on the same account). The run prints every fetch (`fetch log:` lines, including the database-level changes CloudKit reported), so an empty fetch is visible.

## Settings and User Defaults

Most knobs surface via `SettingsViewModel` and persist in `UserDefaults` under `SettingsViewModel.Keys.*`:

| Setting | Key | Notes |
|---------|-----|-------|
| Active DiT variant | `settings.ditVariant` | `turbo` / `sft` / `base` / `xl-*` |
| Default generation mode | `settings.defaultMode` | `text2music` etc. |
| Default num steps | `settings.defaultNumSteps` | Clamped to `DiTVariant.maxNumSteps` |
| Default schedule shift | `settings.defaultScheduleShift` | One of {1.0, 2.0, 3.0} |
| Default guidance (CFG scale) | `settings.defaultCfgScale` | Ignored by CFG-distilled variants |
| Quantization mode | `settings.quantizationMode` | Currently `fp16` only |
| Low-memory mode | `settings.lowMemoryMode` | Loads the text encoder and conditioner only for encoding, runs the decoder from the memory-mapped checkpoint and halves the MLX training cache. Toggling it releases the model; the next render loads it in the new mode. |

Storage formats live in `StoragePreferences.Keys.*`. They're shared with iPhone and iPad and edited in Settings ▸ Storage:

| Setting | Key | Values |
|---------|-----|--------|
| Takes | `storage.takes` | `smallest` (AAC 128 kbps), `balanced` (AAC 256 kbps, default), `lossless` (Apple Lossless), `uncompressed` (16-bit WAV) |
| Mix lanes and stems | `storage.working` | `lossless` (Apple Lossless CAF, default) or `uncompressed` (32-bit float CAF) |
| Covers | `storage.covers` | `efficient` (HEIC 1024 px, default) or `high` (HEIC 1536 px) |
| Recordings | `storage.recordings` | `storeLossless` (default) or `keepOriginal` |
| Cache limit | `storage.cacheLimit` | Bytes for rebuildable caches (1 GB default) |

There are no environment variables for runtime configuration — everything is in-app settings or UserDefaults.

## Project Structure

```
Cantis/
├── CantisApp.swift                     # App entry point, ModelContainer and environment injection
├── Info.plist                           # App metadata
├── Entitlements.plist                   # App Sandbox + network/files/audio entitlements
│
├── Components/                          # Reusable UI components
│   ├── AudioDropZone.swift
│   ├── StudioToolbarAction.swift
│   ├── ProgressOverlay.swift
│   ├── SliderControl.swift
│   └── TagChip.swift
│
├── Inference/                           # Core AI rendering and MLX training
│   ├── NativeInferenceEngine.swift      # @MainActor coordinator
│   ├── CoreAI/                          # Text, conditioning, DiT and Oobleck runtime
│   ├── Training/                        # MLX dataset preparation and LoRA updates
│   ├── DiT/
│   │   ├── ACEStepDiT.swift
│   │   ├── DiTWeightLoader.swift
│   │   ├── TurboSampler.swift           # 8-step CFG-distilled sampler
│   │   ├── CFGSampler.swift             # Twin-pass CFG sampler (base/SFT)
│   │   ├── AudioVAE.swift               # Oobleck codec for MLX training
│   │   ├── VAEWeightLoader.swift
│   │   ├── AceStepAudioTokenizer.swift  # FSQ audio token codec
│   │   ├── AudioFileLoader.swift        # cover/repaint/extract source loading
│   │   └── SilenceLatentLoader.swift
│   ├── LM/                              # Research-only 5 Hz audio-token LM
│   │   ├── ACEStepLM.swift
│   │   ├── ACEStepLMSampler.swift
│   │   ├── BPETokenizer.swift
│   │   └── LMWeightLoader.swift
│   └── Text/                            # Qwen3 text conditioning encoder
│       ├── Qwen3Encoder.swift
│       ├── Qwen3EncoderWeightLoader.swift
│       ├── Qwen3Tokenizer.swift
│       └── PackSequences.swift
│
├── Models/                              # SwiftData models + DTOs + enums
│   ├── DiTVariant.swift
│   ├── GeneratedTrack.swift
│   ├── GenerationMode.swift
│   ├── GenerationParameters.swift
│   ├── Preset.swift
│   └── Tag.swift
│
├── Services/                            # Business logic
│   ├── AudioExportService.swift
│   ├── AudioPlayerService.swift
│   ├── HistoryService.swift
│   ├── ModelDownloader.swift            # actor; HuggingFace sequential downloads
│   ├── ModelManagerService.swift        # MLX artifact registry
│   ├── PlaybackDiagnosticsService.swift
│   └── PresetService.swift
│
├── Utilities/                           # Helpers
│   ├── AppLogger.swift
│   ├── AudioFFT.swift
│   ├── Constants.swift
│   └── FileUtilities.swift
│
├── ViewModels/                          # @Observable state
│   ├── GenerationViewModel.swift
│   ├── HistoryViewModel.swift
│   ├── PlayerViewModel.swift
│   ├── SettingsViewModel.swift
│   └── SidebarViewModel.swift
│
├── Views/
│   ├── ContentView.swift                # Root: bootstraps services, overlays SetupView
│   ├── LogViewerView.swift
│   ├── AudioToAudio/
│   │   ├── AudioImportView.swift
│   │   └── LoRAManagerView.swift
│   ├── Generation/
│   │   ├── GenerationView.swift
│   │   ├── LyricEditorView.swift
│   │   ├── ParameterControlsView.swift
│   │   └── TagEditorView.swift
│   ├── History/
│   │   ├── HistoryBrowserView.swift
│   │   └── HistoryItemView.swift
│   ├── Onboarding/
│   │   └── SetupView.swift
│   ├── Player/
│   │   ├── PlayerView.swift
│   │   ├── SpectrumAnalyzerView.swift
│   │   └── WaveformView.swift
│   ├── Settings/
│   │   ├── ModelSettingsView.swift
│   │   └── SettingsView.swift
│   └── Sidebar/
│       ├── PresetListView.swift
│       ├── RecentListView.swift
│       └── SidebarView.swift
│
└── Resources/

CantisTests/
├── ModelTests.swift
├── ServiceTests.swift
├── ViewModelTests.swift
├── ACEStepDiTTests.swift               # MLX integration (Xcode-only)
├── ACEStepLMTests.swift                # MLX integration (Xcode-only)
├── FeasibilityProbeTests.swift         # MLX integration (Xcode-only)
├── Qwen3ConditioningTests.swift        # MLX integration (Xcode-only)
└── Qwen3RealWeightsTests.swift         # MLX integration (Xcode-only)

tools/
├── coreai/                             # Pack builder, graph exporters and parity tests
└── convert_weights.py                  # Cantis checkpoint converter

modeling_acestep_v15_turbo.py           # Reference PyTorch model (used by converter)
```

## Suggested Checks Before Opening a PR

```bash
tools/check.sh
```

Run the MLX integration suites from Xcode if your change touches `Cantis/Inference/`.

## Troubleshooting

- **Setup overlay sticks at "downloading"**: check the Cantis log window (Window > Cantis Logs) for HTTP errors. Downloads are resumable — quit and re-launch and the engine will pick up where it left off.
- **`weightsNotFound` error after download**: confirm every file listed in `ModelDownloader.requiredWeightPaths` is present under `~/Library/Application Support/Cantis/Models/<variant>/`. For a built-in model, run its download action to restore missing shared encoders or reconnect them to the checkpoint.
- **XL variant missing in Settings**: XL targets exist in conversion tooling but are filtered out of the standard model picker by `DiTVariant.isAvailable`.
- **Memory pressure between renders**. Enable low-memory mode to release the Core AI renderer at the end of each track. During training this setting also reduces the MLX cache.
- **App not appearing in Dock**: the SPM executable relies on `AppDelegate` to set `setActivationPolicy(.regular)`. Make sure `CantisApp.swift` still uses `@NSApplicationDelegateAdaptor`.
- **A build on macOS 27 cannot generate**. Check the active SDK with `xcrun --sdk macosx --show-sdk-version`. Build with Xcode 27 and install the matching pack for the active model.

## Coding Expectations

- Keep PRs scoped and testable.
- Add or update tests for behavior changes (deterministic suites for logic, MLX integration suites for inference).
- Update docs when introducing user-visible or workflow changes.
- Follow Swift 6 concurrency patterns (`@Observable`, `actor`, `Sendable`, `async/await`).
- Use `@MainActor` for ViewModels and UI-facing services (incl. `NativeInferenceEngine`).
- Use `actor` for thread-safe services (e.g. `ModelDownloader`).
- No Combine — use Swift structured concurrency.
- Use `AppLogger.shared` with appropriate categories.
- Constants go in `AppConstants` — avoid magic strings and numbers.
- For new generation knobs, extend `GenerationParameters` with `Codable` defaulting in the custom `init(from:)` so existing presets keep decoding.
