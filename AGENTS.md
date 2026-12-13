# AGENTS.md

How to work on Cantis as a coding agent or a new contributor. Read [SPEC.md](SPEC.md) first: it says what the product is and which way it's going. This file covers how to change it without breaking either.

## In one paragraph

Cantis is a native SwiftUI music studio for Mac, iPhone and iPad. ACE-Step v1.5 renders music in-process through Apple Core AI. MLX renders Flash from words on Mac and supported phones and tablets. On Mac it also trains personal sounds for ACE-Step models. Foundation Models writes lyrics, and Image Playground (ImageCreator where supported) paints covers. SwiftData keeps the library. There is no server, subprocess or Python at runtime. Python exists only as offline tooling for converting weights and building packs.

## Commands

```bash
swift run Cantis                 # Build and run the Mac app from SwiftPM
tools/check.sh                   # What CI runs on pull requests: build, weight-free tests, Python syntax
swift test --filter <Suite>      # One suite; MLX suites need Metal, real-weight suites need env vars
tools/build_app_bundle.sh        # Local Cantis.app with Core AI packs (see docs/DEVELOPMENT.md)
```

- iPhone and iPad: open `Cantis.xcodeproj` and use the **Cantis Mobile** scheme.
- Python tooling runs through `uv` / `uvx`, never a bare `pip` or `venv`.
- `tools/check.sh` skips the MLX integration suites (`ACEStepDiTTests`, `ACEStepLMTests`, `FeasibilityProbeTests`, `Qwen3ConditioningTests`, `Qwen3RealWeightsTests`, `SoundLoRATrainerTests`), which need Metal. The opt-in real-weight suites are in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#running-tests).

## Map

| Path | What lives there |
| --- | --- |
| `Cantis/CantisApp.swift` | Entry point: `ModelContainer`, services, environment injection |
| `Cantis/Views/` | Mac screens: Generation (Compose), Record, AudioToAudio, History (Library), Player, SoundLibrary (Sounds), Settings, Onboarding, Sidebar |
| `Cantis/Editor/` | Mix editor: session engine, rendering, stem separation, timeline workspace |
| `Cantis/Components/` | Shared studio UI: `StudioSwitch`, `StudioChips`, sleeves, pickers, motion |
| `Cantis/ViewModels/` | `@Observable` state for each area |
| `Cantis/Inference/` | `NativeInferenceEngine`; `CoreAI/` renderer, `Flash/` MLX renderer; `Training/` MLX LoRA; `DiT/`, `Text/` and `LM/` MLX reference code |
| `Cantis/Intelligence/`, `Cantis/Intents/` | Lyrics, covers and the Write Lyrics App Intent (Apple Intelligence only) |
| `Cantis/Services/` | Audio, export, downloads, Core AI pack catalog and store, storage formats, history, presets |
| `Cantis/Services/Sync/` | iCloud sync of personal sounds: `SoundSync` for the UI, `SoundSyncEngine`, the CloudKit transport and the entitlement check. Shared with the mobile app |
| `Cantis/Models/` | SwiftData models, `DiTVariant`, `GenerationMode`, `GenerationParameters` |
| `Cantis/Resources/CoreAIPacks.json` | Published packs, pinned by Hugging Face commit, size and SHA-256 |
| `CantisMobile/` | iPhone and iPad app: Compose, Library, Mix, Workspace; it shares `Cantis/` sources |
| `CantisTests/`, `CantisMobileTests/` | Unit tests, plus opt-in Core AI, MLX and real-weight suites |
| `tools/coreai/` | Offline pack builder, exporters, parity checks and `publish_packs.py` |
| `docs/` | [Architecture](docs/ARCHITECTURE.md), [development](docs/DEVELOPMENT.md), [user guide](docs/USER_GUIDE.md), [mobile requirements](docs/MOBILE_PRD.md), [release checklist](docs/RELEASE_CHECKLIST.md) |

Two build entry points share the same sources. `Package.swift` builds the Mac app for development and CI. `Cantis.xcodeproj` builds the signed Mac and mobile apps. Keep their deployment targets and dependency pins identical: when `Package.resolved` changes, copy the pins into `Cantis.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved` and the package reference in `project.pbxproj`.

## Architecture essentials

- **Layers:** Views → ViewModels (`@MainActor @Observable`) → Services → `NativeInferenceEngine`. Dependencies are injected with `@Environment`. Don't add singletons. The few that exist (`AppLogger`, `ModelDownloader`, cover and lyric caches) are shared infrastructure.
- **Engine state:** `notDownloaded → downloading → downloaded → loading → ready`, and `error` is recoverable from any state. Generate stays disabled until `ready`.
- **Rendering:** `MusicRenderer` finds a Core AI pack in this order: installed (`CoreAIPackStore`), the model folder, `weights/CoreAI`, then bundled. It runs text encoder → conditioner → DiT sampler → VAE. With "Use less memory" on, the text encoder and conditioner load only for the encoding step, and the decoder runs on the CPU from the memory-mapped checkpoint (a personal sound's small factors stay resident beside it).
- **Variants:** `DiTVariant` is the source of truth for names, defaults and step counts. `defaultGenerationVariant` is Flash on Mac and eligible mobile devices, otherwise Detailed.
- **Downloads:** `ModelDownloader.manifest(for:)` defines the files per variant. Detailed and Exploratory share Turbo's text and VAE folders through symlinks.
- **Storage:** takes, working audio and recordings are written through `StorageFormats.swift` (`AudioStorageEncoder`, `WorkingAudioWriter`, `RecordingStorage`), which respect Settings ▸ Storage. Scratch work lives in `TemporaryWork` folders (`StorageHousekeeping.swift`), which are swept at launch and quit.
- **Training memory:** `MLXMemoryBudget` caps `MLX.Memory.cacheLimit` when training starts (1 GB, or 512 MB with "Use less memory"), because MLX otherwise keeps every buffer it has allocated.
- More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Rules

**Product**
- Follow the [SPEC.md](SPEC.md) principles. In particular:
  - Ship no fallbacks or fake results.
  - Apple Intelligence is required.
  - Generation UI stays inline, never in modals.
  - Use plain musical names in primary UI.
- **Interface voice:** keep the serif and italic display type, including accent words, take names and section titles. Don't add eyebrow captions that restate a heading, jargon as primary values, tagline or em-dash copy, or decorative chrome such as icon tiles, glows and duplicate pills.
- **Controls:** value pickers use `StudioChips` (or `StudioChipTray` with `StudioChip`). `StudioSwitch` switches what a view shows. Both are a charcoal capsule with a cobalt thumb. Reuse the existing components before making new ones.
- **Motion:** keep it expressive, and honor Reduce Motion as an opt-in alternative. Never remove animation to make a test pass.

**Code**
- Swift 6.2 strict concurrency: `async`/`await`, actors and `AsyncThrowingStream`. No Combine. No `print`: use `AppLogger`.
- Constants go in `AppConstants`. File names match their primary type.
- Before writing custom code, reach for an Apple framework: Foundation Models, ImageCreator, AVFoundation, SwiftData, App Intents, Transferable, the environment's `UndoManager`.
- Breaking changes to stored formats are fine before a stable release. Never delete or overwrite a musician's audio without an explicit ask.
- New `GenerationParameters` fields need a default and must default-decode in `init(from:)`, so saved presets keep loading. Advanced controls expose only parameters that inference actually reads.

**Verification**
- Run `tools/check.sh` before opening a PR. For inference changes, also run the relevant Core AI or MLX suite on Apple silicon.
- UI changes must be looked at in the running app: about 1100×768 pt on Mac (768 is the minimum height), and the minimum width of 720 pt. On mobile, check a compact iPhone, iPad portrait and a narrow iPad window.
- Never point a test run at real user data. Debug builds accept `--ui-render-check --ui-demo-autorender`, which renders one take with real models in an isolated home: see `Cantis/Services/RenderCheck.swift` for setup.
- Memory or speed claims need measurements: peak footprint and wall time on a 15-second Fast take.

**Repository hygiene**
- This is open source. Never commit credentials, tokens, DSNs or personal paths. Run `gitleaks` before pushing.
- Model weights, packs and build output stay outside the repository.
- Commits use an imperative summary and stay focused. Branches are named `feature/…`, `fix/…` or `docs/…`.
- CI: pull requests run `tools/check.sh` and the Core AI adapter probe on Xcode 27. Pushes to `main` also run macOS 26 and the iPhone and iPad builds. Docs-only changes skip CI.

## Common changes

| Change | Touch |
| --- | --- |
| New screen or control | `Cantis/Views/<Area>/`, state on the area's ViewModel, shared parts in `Components/`. Mirror it in `CantisMobile/` if the feature exists there. |
| New service | `Cantis/Services/<Name>Service.swift` (`@Observable` or `actor`), created in `CantisApp.init()`, with tests in `CantisTests/` |
| New SwiftData model | `Cantis/Models/`, registered in the `ModelContainer` |
| New generation knob | `GenerationParameters` with a default, the inference plumbing, then Advanced UI. Hide it if inference ignores it for the mode. |
| New model file or variant | `ModelDownloader.manifest(for:)`, `DiTVariant`, `CoreAIPacks.json` (through `tools/coreai/publish_packs.py`), and the size tests |
| Renderer or pack change | `Cantis/Inference/CoreAI/` and `tools/coreai/`, then run `CoreAIGenerationTests` against a real pack and profile memory |
| Weight loader change | Keep `Cantis/Inference/` loaders in step with `tools/convert_weights.py`, so converted bundles round-trip |
| Product scope or direction | `SPEC.md` in the same PR |
