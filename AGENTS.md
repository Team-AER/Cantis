# AGENTS.md — Cantis AI Agent Guide

This document is the orientation for AI coding agents working on Cantis. It covers architecture, conventions, file layout, and patterns to follow when making changes.

## Project Overview

Cantis is a **fully native macOS application for AI music generation**. ACE-Step v1.5 generates music in-process through Apple Core AI. Personal sound training uses [mlx-swift](https://github.com/ml-explore/mlx-swift). There is no Python backend, no HTTP server, no IPC layer at runtime. Users describe the music they want via prompts, tags, and lyrics, and the app generates it locally.

- **Platform:** Apple silicon, macOS 27+ for generation. Library, playback and training support macOS 26.
- **Language:** Swift 6.2 (entire app); Python is used by offline weight conversion and Core AI pack tools
- **Build system:** Swift Package Manager for development/CI; `Cantis.xcodeproj` for the bundled app
- **UI framework:** SwiftUI with `@Observable`
- **Persistence:** SwiftData (`GeneratedTrack`, `Preset`, `Tag`)
- **Inference:** ACE-Step v1.5 runs through four Core AI stages: Qwen3 text encoding, conditioning, DiT denoising and audio VAE.

## Repository Structure

```
cantis/
├── Cantis/                              # SwiftUI macOS application (single binary)
│   ├── CantisApp.swift                  # @main; configures ModelContainer and environment injection
│   ├── Info.plist
│   ├── Entitlements.plist                # App Sandbox + network/files/audio
│   ├── Components/                       # Reusable UI (TagChip, SliderControl, StudioToolbarAction, …)
│   ├── Inference/                        # Native Swift inference engine
│   │   ├── NativeInferenceEngine.swift   # @MainActor coordinator
│   │   ├── CoreAI/                       # Generation runtime and model package validation
│   │   ├── Training/                     # Local Turbo LoRA training and checkpoints
│   │   ├── DiT/                          # DiT, samplers, VAE, audio tokenizer, weight loaders
│   │   ├── LM/                           # Research-only 5 Hz audio-token LM + tokenizer
│   │   └── Text/                         # Qwen3 encoder + tokenizer
│   ├── Models/                           # SwiftData @Model + GenerationParameters + DiTVariant + GenerationMode
│   ├── Services/                         # AudioPlayer/Export, History, Preset, ModelDownloader, ModelManager, PlaybackDiagnostics
│   ├── Utilities/                        # AppLogger, Constants, AudioFFT, FileUtilities
│   ├── ViewModels/                       # @Observable state (Generation, Player, History, Settings, Sidebar)
│   ├── Views/
│   │   ├── ContentView.swift
│   │   ├── LogViewerView.swift
│   │   ├── AudioToAudio/
│   │   ├── Generation/
│   │   ├── History/
│   │   ├── Onboarding/SetupView.swift
│   │   ├── Player/
│   │   ├── SoundLibrary/                 # Recordings, training and comparison
│   │   ├── Settings/
│   │   └── Sidebar/
│   └── Resources/
├── CantisTests/                         # Swift unit + MLX integration tests
├── docs/                                 # ARCHITECTURE, DEVELOPMENT, PENDING_PLAN, RELEASE_CHECKLIST
├── tools/convert_weights.py              # PyTorch → MLX weight converter (XL / custom variants)
├── modeling_acestep_v15_turbo.py         # Reference PyTorch model (consumed by the converter)
├── .github/workflows/ci.yml              # macOS 26 and Xcode 27 tests, Core AI adapter probe and Python syntax
├── Package.swift                         # SPM manifest, Swift 6.2, mlx-swift dependency
├── README.md / CHANGELOG.md / CONTRIBUTING.md / CODE_OF_CONDUCT.md / SECURITY.md / SUPPORT.md
└── LICENSE
```

## Architecture

### Single-process model

Cantis runs as one Swift binary. The SwiftUI app and the inference engine share an address space, and Core AI model preparation, sampling, VAE decode and PCM writing all happen inside the app. The local trainer uses MLX on dedicated training weights. No subprocess is spawned at runtime.

Both `tools/convert_weights.py` and `tools/coreai/build_pack.py` run offline during model preparation. See `tools/coreai/README.md` for package geometry, hashes and validation.

### Layer diagram

```
┌──────────────────────────────────────────────────┐
│           SwiftUI Views + ViewModels              │
│    (@Observable, @Environment, @Query)            │
├──────────────────────────────────────────────────┤
│              Service Layer                        │
│  AudioPlayerService · AudioExportService          │
│  HistoryService · PresetService                   │
│  ModelDownloader (actor) · ModelManagerService    │
│  PlaybackDiagnosticsService                       │
├──────────────────────────────────────────────────┤
│           SwiftData Persistence                   │
│  GeneratedTrack · Preset · Tag                    │
├──────────────────────────────────────────────────┤
│            NativeInferenceEngine                  │
│      Core AI renderer · local MLX training        │
└──────────────────────────────────────────────────┘
```

### Inference engine (`Cantis/Inference/`)

`NativeInferenceEngine` is `@MainActor @Observable`. It owns:

- The active `DiTVariant`'s weights (DiT, VAE, Qwen3 encoder, BPE tokenizer, silence latent)
- `modelState: ModelState` — `notDownloaded`, `downloading(progress)`, `downloaded`, `loading`, `ready`, `error(String)`
- `isGenerating: Bool` plus the active generation `Task` and `AsyncThrowingStream` continuation

Heavy work (weight load, generation) is dispatched via `Task.detached(priority: .userInitiated)` so the main actor stays responsive. Generation progress is streamed back via `AsyncThrowingStream<GenerationProgress, Error>` (`preparing` / `step` / `saving` / `completed`).

`DiTVariant` (in `Cantis/Models/DiTVariant.swift`) is the source of truth for variant metadata: the plain name musicians see (Detailed, Fast, Exploratory) and its one-line summary, the technical name shown in Model details, MLX directory name, default num steps, default CFG scale, max steps, CFG-distillation flag, and `canDownloadInApp`.

Variants:

| Variant | Steps | CFG-distilled | App download |
|---------|-------|---------------|--------------|
| `turbo` | 8 | yes | yes (full bundle) |
| `sft` | 60 | no | yes (DiT-only; symlinks into turbo) |
| `base` | 60 | no | yes (DiT-only; symlinks into turbo) |
| `xl-turbo` / `xl-sft` / `xl-base` | — | — | no — `tools/convert_weights.py` |

Generation modes (`GenerationMode`): `text2music`, `cover`, `repaint`, `extract` are wired end-to-end. `text2musicLM` is reserved for the LM-driven hint path and is currently `isImplemented == false`.

### State machine

```
notDownloaded ──▶ downloading(progress) ──▶ downloaded ──▶ loading ──▶ ready
       ▲                                                                │
       └──────────────── error(message) ◀───────────────────────────────┘
```

`ContentView.task` calls `engine.checkStatus()` to check the selected model. It presents `SetupView` on the first studio launch even when model files already exist, and records dismissal in `studio.pianoWelcomeSeen`. Opening an audio file takes the user directly into the editor.

### Generation flow

1. User configures `GenerationParameters` in `GenerationView`.
2. `GenerationViewModel` calls `NativeInferenceEngine.generate(request:)`.
3. The Core AI renderer encodes text and conditioning, samples the DiT using Euler integration with optional APG, then decodes stereo PCM.
4. Generation requires a matching installed or bundled Core AI pack. Missing packs open the model installer. Output is written to `~/Library/Application Support/Cantis/Generated/` in the musician's take format (AAC 256 kbps `.m4a` by default; see Storage below) and persisted to SwiftData via `HistoryService`.
5. The track appears in history and plays back in `PlayerView`.

### Model storage

- Root: `~/Library/Application Support/Cantis/Models/<DiTVariant.mlxDirectoryName>/`
- Required files per variant: `dit/dit_weights.safetensors`, `dit/silence_latent.safetensors`, `vae/vae_weights.safetensors`, `text/text_weights.safetensors`, `text/text_vocab.json`, `text/text_merges.txt`
- `ModelDownloader.manifest(for:)` is the source of truth for files, repo IDs, and sizes
- Non-turbo variants symlink `vae/` and `text/` into the turbo directory

### Persistence

SwiftData models:

- `GeneratedTrack` — generated music metadata, parameters, file path, favorite
- `Preset` — saved generation parameter configurations
- `Tag` — reusable tag library with usage counts

The `ModelContainer` is created once in `CantisApp.init()` and injected via `.modelContainer()`.

## Coding Conventions

### Swift

- **Swift 6.2** strict concurrency — `@Sendable`, `actor`, structured concurrency
- `@Observable` macro for ViewModels and the engine (not `ObservableObject`)
- `@Environment` for dependency injection (not singletons, except `AppLogger.shared`)
- `@MainActor` on ViewModels, `NativeInferenceEngine`, and any service that mutates UI state
- `actor` for thread-safe services (`ModelDownloader`)
- `async/await` everywhere; **no Combine**
- SwiftData `@Model` macro for persistence
- `AppLogger.shared` with appropriate categories — never `print()`
- All constants in `AppConstants` enum (no magic strings)
- File name matches the primary type (`FooService.swift` contains `FooService`)
- For new fields on `GenerationParameters`, default-decode in `init(from:)` so existing presets keep working

### Python (converter only)

- Python 3.11+
- `tools/convert_weights.py` is offline tooling; it must not import any Swift / app code, and the running app must not depend on it
- Validate with `python3 -m py_compile modeling_acestep_v15_turbo.py tools/convert_weights.py`

### Project patterns

- **MVVM + Services**: Views → ViewModels → Services → engine
- **Service injection** in `CantisApp.init()` via `.environment(...)`
- **No singletons** for business logic (only `AppLogger.shared`)
- **Graceful guard**: Generate is disabled until `modelState == .ready`. `SetupView` overlays `ContentView` whenever `engine.isOnboarding` is true.
- **Interface voice**: the studio's typography is part of its identity. Keep the serif italic display face where it is used (page titles' accent words, take, recording and mix names, section titles, the brief, captions). Avoid eyebrow captions that restate a heading, technical model names as primary values (show `DiTVariant.plainName`; SFT, Turbo and steps live in Model details), em-dash asides and decorative chrome around plain content.
- **Training memory hygiene**: `MLX.Memory.cacheLimit` is capped by `MLXMemoryBudget` when local training starts (1 GB; 512 MB in low-memory mode) because MLX otherwise retains every buffer it has allocated.

### Git & branch conventions

- Branches: `feature/<short-name>`, `fix/<short-name>`, `docs/<short-name>`
- Commits: imperative summary (`Add CFG twin-pass sampler`, not `Added...`)
- Keep commits logically grouped; prefer small, focused PRs
- CI builds and runs the Swift unit suite on macOS 26 and Xcode 27, runs a synthetic Core AI adapter probe on the latter, and checks the Python conversion tools

## Build & Run

```bash
swift build                                # Build
swift run Cantis                          # Run (first launch shows the piano tour with an optional model download)
swift test                                 # Run tests (use --skip pattern below in CI)
swift test --skip 'ACEStepDiTTests|ACEStepLMTests|FeasibilityProbeTests|Qwen3ConditioningTests|Qwen3RealWeightsTests|TurboLoRATrainerTests'
python3 -m py_compile modeling_acestep_v15_turbo.py tools/convert_weights.py
python tools/convert_weights.py --variant xl-turbo   # Optional: convert XL or custom weights
```

Or open `Package.swift` in Xcode and run the `Cantis` target.

## Dependencies

### Swift (Package.swift)

| Package | Imports | Purpose |
|---------|---------|---------|
| `apple/swift-collections` (1.1.0+) | `Collections` | Efficient data structures (OrderedDictionary, Deque) |
| `markiv/SwiftUI-Shimmer` (1.5.1+) | `Shimmer` | Loading shimmer effects |
| `ml-explore/mlx-swift` (0.21.0+) | `MLX`, `MLXNN`, `MLXRandom` | On-device training and numerical-reference tests |

### Python (tooling only)

`tools/convert_weights.py` uses NumPy, safetensors, and huggingface_hub; its dependency guard is the source of truth. It handles the serialized silence latent without requiring PyTorch. The reference `modeling_acestep_v15_turbo.py` has its own PyTorch/model dependencies if executed directly. Neither is exercised by the app at runtime. See `docs/DEVELOPMENT.md` for an isolated conversion environment.

### System frameworks

- **SwiftUI** — UI
- **SwiftData** — persistence
- **AVFoundation / AVAudioEngine** — playback and export
- **Accelerate** — vDSP FFT for the spectrum analyzer
- **AppKit** — `AppDelegate` activation policy, log window

## Settings (UserDefaults)

`SettingsViewModel.Keys.*`:

- `settings.ditVariant` — active `DiTVariant`
- `settings.defaultMode`, `settings.defaultNumSteps`, `settings.defaultScheduleShift`, `settings.defaultCfgScale`
- `settings.quantizationMode` — currently `fp16` only
- `settings.lowMemoryMode` — halves `MLX.Memory.cacheLimit`

`StoragePreferences.Keys.*` (shared with iPhone and iPad, edited in Settings ▸ Storage):

- `storage.takes` — `TakeAudioFormat`: `smallest` (AAC 128 kbps), `balanced` (AAC 256 kbps, default), `lossless` (Apple Lossless 16-bit), `uncompressed` (16-bit WAV)
- `storage.working` — `WorkingAudioFormat` for Mix lanes and stems: `lossless` (Apple Lossless in CAF, default) or `uncompressed` (32-bit float CAF)
- `storage.covers` — `CoverQuality`: `efficient` (HEIC, 1024 px, default) or `high` (HEIC, 1536 px); JPEG where ImageIO has no HEIC encoder
- `storage.recordings` — `RecordingStoragePolicy`: `storeLossless` (integer PCM imports become Apple Lossless, default) or `keepOriginal`
- `storage.cacheLimit` — bytes the rebuildable caches may hold (1 GB default)

All audio goes through `AudioStorageEncoder` / `WorkingAudioWriter` / `RecordingStorage` (`Cantis/Services/StorageFormats.swift`); scratch work goes in `TemporaryWork` folders, swept at launch and quit.

There are no environment variables for runtime configuration.

## Testing

Tests live in `CantisTests/`:

- **ModelTests** — SwiftData model creation and validation
- **ServiceTests** — service-layer behavior and error handling
- **ViewModelTests** — state transitions, preset application, settings persistence
- **MLX integration suites** — `ACEStepDiTTests`, `ACEStepLMTests`, `FeasibilityProbeTests`, `Qwen3ConditioningTests`, `Qwen3RealWeightsTests`. Skipped in CI; run from Xcode against real weights.

## Key Files to Know

| File | Why it matters |
|------|---------------|
| `Cantis/CantisApp.swift` | Entry point, ModelContainer, environment injection |
| `Cantis/Views/ContentView.swift` | Root view; bootstraps services and overlays `SetupView` when onboarding |
| `Cantis/Inference/NativeInferenceEngine.swift` | Engine state machine, download/load/generate orchestration |
| `Cantis/Inference/DiT/TurboSampler.swift` | 8-step CFG-distilled sampler (Turbo / XL Turbo) |
| `Cantis/Inference/DiT/CFGSampler.swift` | Twin-pass CFG sampler (base / SFT / XL base / XL SFT) |
| `Cantis/Services/ModelDownloader.swift` | HuggingFace manifest, sequential resumable downloads |
| `Cantis/Models/DiTVariant.swift` | Variant metadata (defaults, max steps, CFG-distillation flag) |
| `Cantis/Models/GenerationParameters.swift` | Generation request DTO with default-decoding |
| `Cantis/Utilities/Constants.swift` | App-wide constants |
| `Package.swift` | SPM manifest, dependency versions, target config |

## Common Tasks

### Adding a new View

1. Create `Cantis/Views/<Section>/<Name>View.swift`.
2. Use `@Environment` for ViewModels / engine.
3. Follow existing patterns in the same section.
4. Put new state on the appropriate ViewModel.

### Adding a new Service

1. Create `Cantis/Services/<Name>Service.swift`.
2. Use `@Observable` (UI-facing) or `actor` (thread-safe).
3. Instantiate in `CantisApp.init()` and inject via `.environment(...)`.
4. Add tests in `CantisTests/ServiceTests.swift`.

### Adding a new SwiftData Model

1. Create `Cantis/Models/<Name>.swift` with `@Model`.
2. Register in the `ModelContainer` initializer in `CantisApp.init()`.
3. Add tests in `CantisTests/ModelTests.swift`.

### Touching the inference engine

1. Edits go in `Cantis/Inference/`. Keep weight-loader code symmetrical with `tools/convert_weights.py` so that converted bundles round-trip.
2. Exercise the affected model with the Core AI generation tests. For personal sounds, also run the local training and same-seed listening tests on real Turbo weights.
3. If you add a new required file to a variant bundle, update `ModelDownloader.manifest(for:)` and its size and content regression tests.

### Adding a generation knob

1. Extend `GenerationParameters` with a default value.
2. Default-decode the new key in `init(from:)` so existing presets keep loading.
3. Plumb it through `GenerationView` / `ParameterControlsView`.
4. Add a Settings default in `SettingsViewModel` if appropriate.

## Important Notes

- **Two build entry points** — `Package.swift` is used by CI; `Cantis.xcodeproj` is included for app-bundle/signing work. Keep deployment targets and dependency configuration consistent.
- **Models are not in the repo** — converted MLX weights are downloaded into `~/Library/Application Support/Cantis/Models/` at runtime (Turbo / SFT / Base) or produced by `tools/convert_weights.py` (XL / custom).
- **The app can run as an SPM executable** — `AppDelegate` promotes the process to a regular GUI application (menu bar, Dock icon).
- **No Combine** — the codebase uses Swift structured concurrency (`async/await`, `Task`, `AsyncThrowingStream`).
- **No Python at runtime** — the only Python in the repo is offline conversion tooling.
