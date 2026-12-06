# Architecture

## Overview

Cantis is a single-process SwiftUI app for Apple silicon. On macOS 27 or later, Apple Core AI runs the production text encoder, conditioner, diffusion decoder and Oobleck audio codec. MLX trains personal sounds from the Turbo checkpoint. Library and training functions target macOS 26. The Core AI implementation is enclosed in `#if canImport(CoreAI)` with macOS 27 availability checks at the entry points.

```mermaid
flowchart TD
    UI[Studio] --> Engine[NativeInferenceEngine]
    Download[ModelDownloader] --> Weights[Converted checkpoints and tokenizer]
    Pack[CoreAIPackStore] --> Render[Core AI renderer]
    Weights --> Render
    Engine --> Render
    Weights --> Train[MLX sound training]
    Train --> Adapter[LoRA adapter]
    Adapter --> Render
    Render --> Audio[Local stereo WAV]
    Audio --> Library[Player and history]
```

## High-Level Components

- **`Cantis/`** (Swift) — UI, state management, audio playback/export, persistence, and the entire inference stack.
- **`Cantis/Inference/`** — Core AI generation, shared Swift audio and tokenization utilities, and MLX training.
- **`CantisTests/`** — deterministic tests, synthetic MLX tests and opt-in real-checkpoint training and rendering suites.
- **`tools/coreai/`** — offline exporter, pack builder and component parity checks.
- **`tools/convert_weights.py`** — one-shot PyTorch → MLX weight converter. Used to produce the XL variants and any custom checkpoints that aren't already published as MLX safetensors.

## Swift App Structure

### Views

- `Onboarding/SetupView` — first-run piano playback, editable phrase selection and model setup
- `Generation/` — main generation UI (`GenerationView`, `LyricEditorView`, `ParameterControlsView`, `TagEditorView`)
- `Player/` — playback with `WaveformView` and `SpectrumAnalyzerView`
- `History/` — browse, search, favorite past tracks
- `Settings/` — `SettingsView`, `ModelSettingsView`
- `Sidebar/` — navigation, presets, recent tracks
- `AudioToAudio/` — audio import (cover / repaint / extract sources) and LoRA management
- `LogViewerView` — opened via `Window("Cantis Logs", id: "log-viewer")`

### ViewModels

`@Observable`, `@MainActor`:

- `GenerationViewModel` — request building, progress streaming, last track
- `PlayerViewModel` — playback state
- `HistoryViewModel` — history browsing
- `SidebarViewModel` — navigation
- `SettingsViewModel` — UserDefaults-backed settings (DiT variant, default mode/steps/CFG, low-memory mode)

### Services

Injected via `@Environment` from `CantisApp.init()`:

- **`AudioPlayerService`** — `AVAudioEngine` wrapper, waveform data, real-time FFT
- **`AudioExportService`** — WAV export copies the source file; AAC and ALAC are transcoded to `.m4a` through `AVAudioFile`. The UI filters formats using `AudioExportFormat.isAvailable`; MP3 and FLAC are unavailable in the supported picker.
- **`HistoryService`** — SwiftData CRUD for `GeneratedTrack`, search, favorites, orphan reconciliation
- **`PresetService`** — preset CRUD, bundle bootstrap
- **`ModelDownloader`** (`actor`) — sequential, resumable HuggingFace downloads with weighted progress, post-download symlinking for variants that share components
- **`CoreAIPackStore`** — stages, verifies and activates packs per model directory.
- **`ModelManagerService`** — registry of converted checkpoint artifacts (turbo / sft / base / xl-*)
- **`PlaybackDiagnosticsService`** — diagnostics capture for misbehaving outputs

### Models

SwiftData `@Model` types and request DTOs:

- **`GeneratedTrack`** — generated music metadata, parameters, file path, favorite flag
- **`Preset`** — saved generation configurations
- **`Tag`** — reusable tag library with usage tracking
- **`GenerationParameters`** — `Codable` request struct (prompt, lyrics, tags, duration, variance, seed, language, mode, numSteps, scheduleShift, cfgScale, source/refer audio, repaint mask)
- **`DiTVariant`** — `turbo` / `sft` / `base` / `xl-turbo` / `xl-sft` / `xl-base`; encodes display name, MLX directory name, default num steps and CFG scale, max steps, CFG-distillation flag, and "can download in app" flag
- **`GenerationMode`** — `text2music` / `text2musicLM` / `cover` / `repaint` / `extract`

### Components

- `StudioToolbarAction` — maps model and generation state to setup, progress, generate, retry, or cancel
- `TagChip`, `SliderControl`, `ProgressOverlay`, `AudioDropZone`

### Utilities

- `AppLogger` — `OSLog` wrapper with categories (`.app`, `.inference`, `.audio`, …)
- `AudioFFT` — vDSP FFT for the spectrum analyzer
- `Constants` — `AppConstants` (app name, window dimensions, suggested tags, model directory names, HF repo IDs)
- `FileUtilities` — Application Support path helpers

## Inference Engine

`Cantis/Inference/NativeInferenceEngine.swift` is the central coordinator. It is `@MainActor @Observable`, owns weights for the active `DiTVariant`, and exposes a single `generate(request:)` API that returns an `AsyncThrowingStream<GenerationProgress, Error>`.

### Generation components

| Component | Responsibility |
| --- | --- |
| `CoreAIMusicRenderer` | Tokenization, source/reference audio preparation, flow schedule, guidance, repainting and WAV output |
| `CoreAITextEncoder` | Full causal Qwen caption encoder and FP16 lyric embedding lookup |
| `CoreAIConditioner` | Lyric and timbre encoders, caption projection, unconditional embedding, cover pooling, quantization and detokenization |
| `CoreAIDecoder` | Graph execution against the active checkpoint’s FP16 decoder weights and optional trained LoRA factors |
| `CoreAIAudioVAE` | Overlapping encode/decode windows for the Oobleck stereo 48 kHz codec |

The Swift `MusicRenderer` boundary reports availability to the studio on either SDK. On a supported OS it resolves and loads a complete model pack. Generation requires all four components. The pack builder accepts a local Cantis checkpoint directory and emits the exact folder layout consumed by the importer. [Pack construction and checkpoint compatibility](../tools/coreai/README.md)

### Variants

| Variant | Steps | CFG-distilled | App download | Notes |
|---------|-------|---------------|--------------|-------|
| `turbo` | 8 (≤20) | yes | yes | Fast drafting and personal sounds. Default for new installations on the Mac. Includes DiT, VAE and text |
| `sft` | 60 (≤100) | no | yes | Default for new installations on iPhone and iPad. Symlinks `vae/` and `text/` from Turbo |
| `base` | 60 (≤100) | no | yes | DiT-only; symlinks shared components |
| `xl-turbo` / `xl-sft` / `xl-base` | — | — | no | Converter targets; not available in the standard model picker |

CFG-distilled variants (Turbo) ignore `cfgScale > 1`. Base / SFT use a twin-pass CFG sampler.

### Generation Modes

`GenerationMode` mirrors the upstream ACE-Step v1.5 feature matrix:

- `text2music` — pure text conditioning (default)
- `cover` — refer audio + source audio
- `repaint` — source audio + masked time ranges with crossfade and injection ratio
- `extract` — refer audio
- `text2musicLM` — reserved research path for 5 Hz audio-code hints

## Personal sound training

`SoundTrainingService` acquires the engine’s model-operation lease and launches `SoundTrainingRun` on a worker task. The MLX trainer uses the ACE-Step v1.5 Turbo checkpoint. The production Core AI decoder consumes the resulting adapter at generation time. Both paths use the SHA-256 digest of the decoder weights as the base identity.

Each example pairs up to 12 seconds of a training recording with its caption. Editing a long recording can move that passage to another start time. A nonzero start participates in the cache key and checkpoint recipe. The MLX VAE samples an audio posterior, and the frozen text and conditioning encoders prepare the caption and silence context. The cache key covers the source audio, caption, decoder, VAE, silence latent, tokenizer assets, text encoder, and preprocessing version. Holdout and excluded recordings stay outside the training dataset.

`TurboLoRATrainer` registers rank-8 factors on the Q, K, V and output projections in self-attention and cross-attention in all 24 decoder blocks. The base weights remain frozen. The rank-8 A and B matrices and AdamW moments use Float32. Training applies alpha 16, dropout 0.1, a learning rate of 0.0001 and global gradient norm clipping at 1. Each update takes one unpadded example, samples a point from the eight-step shifted Turbo schedule, interpolates its latent with Gaussian noise, and minimizes the mean squared error against the noise-minus-latent velocity. The objective follows the [upstream Turbo training implementation](https://github.com/ace-step/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/acestep/training/trainer.py).

Each `Sounds/<project UUID>/Adapter/Training/` workspace has a native file lock, prepared examples and one job marker. Checkpoints contain the factors, optimizer moments, completed update count and job seed. The update number and seed reproduce the noise, timestep and dropout after resuming. The worker writes a complete checkpoint before atomically advancing the marker, after the first update, every five updates, or on a clean pause. The last committed checkpoint survives a process exit. The combination of ordered example identities, recipe and target update count determines resume compatibility.

On completion, the worker atomically replaces `Adapter/adapter.safetensors`. The published file records the completed job ID, base identity, rank, alpha and factors. The Core AI decoder validates every target and shape, then applies `(alpha / rank) * (x @ Aᵀ) @ Bᵀ` alongside the frozen projection. The shared-seed comparison renders one base and one personalized take through the same generation path.

## Engine State Machine

`NativeInferenceEngine.modelState` drives model setup and the generation guard. `ContentView` presents the piano tour on first launch and remembers dismissal separately from the model state.

```
notDownloaded ──▶ downloading(progress) ──▶ downloaded ──▶ loading ──▶ ready
       ▲                                                                │
       └──────────────── error(message) ◀───────────────────────────────┘
```

| State | Meaning | UI Effect |
|-------|---------|-----------|
| `notDownloaded` | The active converted checkpoint is missing | Review the model download |
| `downloading(progress)` | `ModelDownloader` is fetching required files | View download progress |
| `downloaded` | Converted weights are available | Download the model's Core AI pack, or generate with an installed pack |
| `loading` | Opening the four Core AI components and verifying weights | View preparation progress |
| `ready` | The selected generator is resident | Generate or compare audio |
| `error(message)` | Download, validation or load failed | Read the cause and retry |

`ContentView` checks the active model at launch. The engine snapshots its model choice and load revision before awaiting Core AI initialization. It publishes a ready renderer only while that revision remains current. Changing the active model or adapter invalidates the previous renderer.

`isGenerating` is a separate `@Observable` flag tracked by the engine while a generation task is running.

## Concurrency Model

- **`@MainActor`** — ViewModels, `NativeInferenceEngine`
- **`actor`** — `ModelDownloader` (sequential file downloads with weighted progress callbacks)
- **`async/await`** — all async APIs use Swift structured concurrency
- **Core AI actors and worker tasks** — inference and streamed checkpoint hashing run off the UI actor
- **`AsyncThrowingStream`** — generation progress is streamed back to the ViewModel
- **No Combine**

## Generation Flow

1. User configures `GenerationParameters` in `GenerationView` (mode, prompt, tags, lyrics, duration, variance, seed, num steps, schedule shift, CFG scale, optional source/refer audio, repaint mask).
2. `GenerationViewModel` calls `NativeInferenceEngine.generate(request:)`.
3. The Swift orchestrator tokenizes the caption and lyrics, runs the text and condition graphs and prepares the source or reference latents for audio modes. It denoises `[1, frames, 64]` acoustic latents at 25 Hz with the Core AI DiT. Turbo uses distilled guidance. Base and SFT evaluate conditional and unconditional predictions. The Core AI VAE decodes the denoised latents to 48 kHz interleaved stereo samples.
4. Progress is streamed via `AsyncThrowingStream<GenerationProgress, Error>` (`preparing` → `step(current, total)` → `saving` → `completed(audioURL)`).
5. The output is written to `~/Library/Application Support/Cantis/Generated/` and persisted to SwiftData via `HistoryService`.
6. The track appears in history and can be played back in `PlayerView`.

## Model Storage and Downloads

- Root for terminal builds: `~/Library/Application Support/Cantis/Models/<variant-directory>/`. Sandboxed builds resolve Application Support inside the app container through `FileUtilities`; model settings display the actual path.
- Variant directory names come from `DiTVariant.mlxDirectoryName` (e.g. `ace-step-v1.5-mlx`, `ace-step-v1.5-sft-mlx`).
- Each variant must contain:
  ```
  dit/dit_weights.safetensors
  dit/silence_latent.safetensors
  vae/vae_weights.safetensors
  text/text_weights.safetensors
  text/text_vocab.json
  text/text_merges.txt
  ```
- `ModelDownloader.manifest(for:)` is the source of truth for files and approximate sizes (used to weight overall download progress).
- Non-turbo variants only ship `dit/` files in their HF repo. Their `vae/` and `text/` directories are created as symlinks pointing at the turbo directory after download.
- Downloads are sequential, file-level resumable (already-present files are skipped), and emit a single weighted progress value in `[0, 1]`.

Built-in models download their prebuilt pack from the `coreai/` folder of their Hugging Face repo after the model files, folded into the same progress value. `CoreAIPackCatalog` reads `Resources/CoreAIPacks.json`, written by `tools/coreai/publish_packs.py`, for the pinned commit and each file's size and SHA-256. Files collect in `CoreAIPackDownloads/` and land there only once their whole-file SHA-256 verifies. An interrupted file keeps its partial bytes and resumes with an HTTP Range request. The installed pack records its catalog revision, so a newer upload is offered as an update, and deleting a model removes its pack and partial downloads. A 404 marks the pack as not yet published and leaves the model installed. The finished download installs through `CoreAIPackStore.installDownload`, which reuses the folder installer below.

Installed Core AI packs live under Application Support in `CoreAIPacks/` with a separate selection for each weights directory. The installer copies the four components, validates them against the model, and atomically updates its active selection. Failure before publication preserves the previous pack. The three graphs containing learned parameters bind to the original checkpoint SHA-256. The decoder validates the architecture and reads the active model’s learned tensors at runtime.

## Persistence

SwiftData stores all structured data:

- **`GeneratedTrack`** — generated music metadata and audio file paths (relative for sandbox resilience)
- **`Preset`** — saved generation parameter configurations
- **`Tag`** — reusable tag library with usage counts

Audio files are stored in `~/Library/Application Support/Cantis/Generated/`. The `ModelContainer` is created once in `CantisApp.init()` and injected via `.modelContainer()`.

## App Entry Point

`CantisApp.swift` is the composition root:

1. Constructs `NativeInferenceEngine` and the ViewModels (`Generation`, `History`, `Player`, `Settings`, `Sidebar`).
2. Initializes the SwiftData `ModelContainer` for `GeneratedTrack`, `Preset`, `Tag`.
3. Injects everything into the SwiftUI environment.
4. Defines the main `WindowGroup` and the `Window("Cantis Logs", id: "log-viewer")` log viewer.
5. Includes an `AppDelegate` that promotes the SPM executable to a regular GUI application (menu bar, Dock icon) and forwards `applicationWillTerminate` to `engine.shutdown()` and the player service.

## Sandboxing and Distribution

- The app ships with the App Sandbox enabled (`com.apple.security.app-sandbox` = `true`).
- Required entitlements: `com.apple.security.network.client` (for HuggingFace downloads), `com.apple.security.files.user-selected.read-write` (for audio import / export panels), `com.apple.security.device.audio-input` (reserved for future capture features).
- Because there is no Python subprocess, sandbox compatibility is no longer an architectural blocker — Mac App Store distribution is feasible once code signing and packaging are in place. `Cantis.xcodeproj` provides the app-bundle project alongside the SPM development build. Verify signing, entitlements, and packaging for each release using [the release checklist](RELEASE_CHECKLIST.md); source entitlements alone do not sandbox a terminal-launched executable.
