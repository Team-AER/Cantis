# Architecture

## Overview

Cantis is a single-process SwiftUI app for Apple silicon. On macOS 27 or later, Apple Core AI runs the ACE-Step text encoder, conditioner, diffusion decoder and Oobleck audio codec. MLX tunes personal sounds on the Fast, Detailed or Exploratory checkpoint. All Mac features require macOS 27 or later. The Core AI implementation is enclosed in `#if canImport(CoreAI)` with macOS 27 availability checks at the entry points.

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
- **`SoundLibraryStore`** (`actor`) — personal sounds on disk, shared by the Mac and mobile apps; announces each commit for sync
- **`SoundSync`** — iCloud sync of personal sounds: status, per-file state and the UI's entry points (see [Sound sync](#sound-sync-icloud))

### Models

SwiftData `@Model` types and request DTOs:

- **`GeneratedTrack`** — generated music metadata, parameters, file path, favorite flag
- **`Preset`** — saved generation configurations
- **`Tag`** — reusable tag library with usage tracking
- **`GenerationParameters`** — `Codable` request struct (prompt, lyrics, tags, duration, variance, seed, language, mode, numSteps, scheduleShift, cfgScale, source/refer audio, repaint mask)
- **`DiTVariant`** — `flash` / `turbo` / `sft` / `base` / `xl-turbo` / `xl-sft` / `xl-base`; encodes display name, MLX directory name, default num steps and CFG scale, max steps, CFG-distillation flag, and "can download in app" flag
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

### ACE Music v1 Flash on Mac, iPhone and iPad

`FlashCheckpoint` pins the tokenizer, target language model, loop weights, diffusion model, decoder and license to one Hugging Face revision. The installer resumes partial files and verifies SHA-256. The renderer checks the files again before using the checkpoint. Cantis bundles five weight-free Core AI programs under `Cantis/FlashPrograms`. They read the original checkpoint directly, so Flash needs no separate pack download.

The offline exporter in `tools/coreai/flash` generates programs for the language model, its loop, both text encoders, diffusion and spectral decoding. Core AI custom Metal kernels handle packed projections and the recurrent scan. The renderer tiles sequences into 128 rows, preserves the entire key and value history for attention and masks padding out of the recurrent state. Single-token functions reuse independent caches for each logical pass through the shared layers. Mobile and low-memory Mac renders map the checkpoint for each layer. Other Mac renders cache the packed language model layers. Core AI runs the wide diffusion input and output projections on CPU to bound GPU scratch space. The spectral decoder shares a stem and processes the two channels in sequence. Accelerate reconstructs PCM from the predicted spectrum.

The Swift implementation in `Cantis/Inference/Flash/` adapts the [upstream MLX backend](https://github.com/ACE-Music/ACE-Music-V1-Flash/tree/f2a5da7254dd8721c67af88935448150e75cb853). The language model plans metadata and samples 25 codes per second directly from the target model. The requested duration determines the number of codes. A full-context diffusion pass and spectral decoder produce 48 kHz stereo PCM. The renderer loads each stage in turn, checks cancellation between tokens and steps, and writes the completed take through the regular audio encoder. This path supports text-to-music only. It omits speculative decoding, streaming, reference audio and personal sound adapters.

### Variants

| Variant | Steps | CFG-distilled | App download | Notes |
|---------|-------|---------------|--------------|-------|
| `flash` | 15 (≤100) | — | Mac and supported mobile devices | Default for new text drafts, independent checkpoint download |
| `turbo` | 8 (≤20) | yes | yes | Fast drafting. Includes DiT, VAE and text |
| `sft` | 60 (≤100) | no | yes | Default for new installations on iPhone and iPad. Symlinks `vae/` and `text/` from Turbo |
| `base` | 60 (≤100) | no | yes | DiT-only; symlinks shared components |
| `xl-turbo` | 8 (≤20) | yes | Mac with 24 GB or more | Fast XL shares Turbo's text and audio components. Its 32-layer generator downloads by range from a pinned revision and is verified before installation. |
| `xl-sft` / `xl-base` | — | — | no | Converter targets only |

CFG-distilled variants (Turbo and XL Turbo) ignore `cfgScale > 1`. Base / SFT use a twin-pass CFG sampler.

On macOS, Fast and Fast XL apply [ACE-Step differential correction in the wavelet domain](https://github.com/ACE-Music/ACE-Step-1.5/blob/2e59c9d00d62c86ddb3d3b779203a20663f001f7/docs/en/DCW.md) after each Euler update and before repaint injection. The single-level Haar transform pairs adjacent latent frames. Its low and high gains are `0.05 × t` and `0.02 × (1 − t)`. The last Euler update already equals the clean prediction. The change affects seeded renders and requires no new weights.

### Generation Modes

`GenerationMode` mirrors the upstream ACE-Step v1.5 feature matrix:

- `text2music` — pure text conditioning (default)
- `cover` — refer audio + source audio
- `repaint` — source audio + masked time ranges with crossfade and injection ratio
- `extract` — refer audio
- `text2musicLM` — reserved research path for 5 Hz audio-code hints

## Personal sound training

A sound is a set of the musician's recordings and is not tied to a model. Each training run tunes one built-in model on it (Fast, Detailed or Exploratory; not XL and not custom models) and presses a version for that model. `SoundTrainingService.start(_:store:)` takes a `Request` whose `model` names the model to tune; it acquires the engine's model-operation lease and launches `SoundTrainingRun` on a worker task with that model's weights folder. The MLX trainer loads that model's decoder, and the production Core AI decoder consumes the version at generation time. Both use the SHA-256 digest of that model's `dit/dit_weights.safetensors` as the base identity. `ModelIdentity` hashes a checkpoint once and remembers the digest by file size and modification date in the app's Caches folder, so neither a render nor a run rereads 4.8 GB. Entries are keyed by the path under the home folder, so an iPhone app update that moves the container doesn't force a rehash; entries for files that have gone are dropped, and one lock serialises the record's read-modify-write. Renderers call the `@concurrent` `identity(of:)`, so the first hash never runs on the main actor (with approachable concurrency a nonisolated async function would otherwise inherit it), and cancelling the render stops it between 4 MB reads.

Each example pairs up to 12 seconds of a training recording with its caption. Editing a long recording can move that passage to another start time. A nonzero start participates in the cache key and checkpoint recipe. The MLX VAE samples an audio posterior, and the tuned model's frozen text and conditioning encoders prepare the caption and silence context. The cache key covers the source audio, caption, decoder (so each model has its own examples), VAE, silence latent, tokenizer assets, text encoder, and preprocessing version. Holdout and excluded recordings stay outside the training dataset.

`SoundLoRATrainer` registers rank-8 factors on the Q, K, V and output projections in self-attention and cross-attention in all 24 decoder blocks. The base weights remain frozen. The rank-8 A and B matrices and AdamW moments use Float32. Training applies alpha 16, dropout 0.1, a learning rate of 0.0001 and global gradient norm clipping at 1. Each update takes one unpadded example, interpolates its latent `x0` with Gaussian noise `x1` at a timestep `t` as `t·x1 + (1−t)·x0`, and minimizes the mean squared error against the velocity `x1 − x0`, with `timestep_r = t`. How `t` and the conditioning are drawn follows upstream for each model (`SoundTrainingObjective`):

| Model | Timestep | Conditioning | Upstream source |
| --- | --- | --- | --- |
| Fast (Turbo, CFG-distilled) | One of the eight shift-3 inference timesteps `[1, 0.955, 0.9, 0.833, 0.75, 0.643, 0.5, 0.3]`, uniformly | Always the caption | [`acestep/training/trainer.py`](https://github.com/ace-step/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/acestep/training/trainer.py) `sample_discrete_timestep` |
| Detailed (SFT) and Exploratory (Base) | Logit-normal, `t = sigmoid(N(0,1)·1.0 − 0.4)` from the checkpoints' `timestep_mu` −0.4 and `timestep_sigma` 1.0 | Replaced as a whole by the learned `null_condition_emb` with probability 0.15 (classifier-free guidance dropout) | `sample_t_r` and `AceStepConditionGenerationModel.forward` (`use_meanflow=False`, `cfg_ratio=0.15`) in [`acestep/models/sft/modeling_acestep_v15_base.py`](https://github.com/ace-step/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/acestep/models/sft/modeling_acestep_v15_base.py) and `base/`, as reimplemented for adapters in `acestep/training_v2/timestep_sampling.py` and `fixed_lora_module.py` |

Each `Sounds/<project UUID>/Adapter/Training/` workspace has a native file lock, prepared examples and one job marker for one model. The marker records the model it tunes (a marker without one is a Fast run from an earlier build), and `SoundTrainingService.resume` always resumes on the paused job's model. Checkpoints (`cantis-lora-checkpoint-v2`, with a `model` key) contain the factors, optimizer moments, completed update count and job seed. The update number and seed reproduce the noise, timestep, guidance dropout and dropout after resuming. The worker writes a complete checkpoint before atomically advancing the marker, after the first update, every five updates, or on a clean pause. The last committed checkpoint survives a process exit. The model, the ordered example identities, the recipe and the target update count determine resume compatibility: Fast keeps its original recipe digest so runs paused by earlier builds still resume, while Detailed and Exploratory name their own objective. Starting a run while another is paused replaces the paused run.

On completion, the worker atomically publishes `Adapter/Versions/<job ID>.safetensors`. New versions use the format `cantis-lora-v2` and record their `model`, the completed job ID, base identity, rank, alpha and factors. Fast versions written before (`cantis-turbo-lora-v1`, no model key) keep loading as Fast. `SoundVersion.model` mirrors the header, and the header wins when a file is imported or rediscovered. A sound keeps an active version for each model (`SoundProject.activeVersion(for:)`, falling back to that model's newest version); `activeVersionID` stays the version made active most recently, and setting it also makes it its model's active version.

### Rendering with a version

The draft holds a `SoundSelection`: the sound with every version's file and model, and the version the musician picked. A render uses the picked version when it was made for the current model, otherwise the sound's active version for that model. If the sound has no version for the current model, the engine neither renders without it nor switches models: `NativeInferenceEngine.draftSoundIssue` reports `SoundAdapterError.notTuned` ("Tape keys isn't tuned for Detailed yet."), and `generate` throws it. Before the decoder loads, `SoundAdapterChoice.check` confirms the file is on this device (a synced version may not have arrived yet), is a version, was made for this model and on this checkpoint, each failure a typed `SoundAdapterError` with a plain message. A version whose header passes but whose tensors the decoder can't use (a missing, misshapen, non-FP32 or non-finite factor, or an alpha above the recipe's 16) fails as `SoundAdapterError.damaged`, never as a broken model pack: the engine stays usable for renders without the sound and offers no pack repair. A version recorded for a model this build doesn't know keeps that model name (`SoundVersion.modelName`, round-tripped unchanged through sync) and is never chosen for any model (`knownModel` is nil, `isForUnknownModel` is true). `SoundAdapter.declaredModelName(at:)` reads the model a version file's header declares.

The Core AI decoder validates every target and shape, then applies `(alpha / rank) * (x @ Aᵀ) @ Bᵀ` alongside the frozen projection through its `adapted` entry point. That entry point takes the block's weights as inputs, so with "Use less memory" (and on iPhone and iPad) it binds the memory-mapped checkpoint's weights and the small resident factors. Detailed and Exploratory guide each step with a second, unconditional pass through the same adapted blocks, as upstream applies the adapter to both branches; the mobile paired-guidance block has no adapter inputs, so iPhone and iPad take the unpaired path when a version is used. The shared-seed comparison renders one take without and one with the version on the version's own model, through the same generation path.

On iPhone and iPad, `MobileSFTRenderer` takes an optional `SoundAdapterChoice` and runs the same checks against the installed model's `dit/dit_weights.safetensors`. `tools/coreai/prepare_mobile_model.py` copies that file byte for byte from the Mac checkpoint (an APFS clone or plain copy) after checking it against the pack's `weightsSHA256`, and the mobile installer verifies the same digest, so a version made on the Mac has the same base identity on mobile when both use the published checkpoint.

## Sound sync (iCloud)

Personal sounds sync through the musician's own private CloudKit database to their other Macs, iPhones and iPads. Sync is off by default and is a per-device choice (`SoundSync.enabledKey` in that device's defaults). There is no Cantis server or account. Takes, Library recordings and mixes never sync. The code lives in `Cantis/Services/Sync/` and is compiled into both apps.

**Pieces.** `SoundLibraryStore` stays the source of truth on each device. It announces every manifest commit and sound deletion on `changes()`. `SoundSyncEngine` (an actor) compares each sound with `SoundSyncLedger` (record names, server change tags, payload hashes, tombstones, deferred changes and the transport state, in `Application Support/Cantis/Sync/Sounds/ledger.json`), queues saves and deletes on a `SoundSyncTransport`, builds records when the transport asks, and applies other devices' changes through the store's own staged commits. `CloudKitSoundTransport` wraps `CKSyncEngine`. On iPhone and iPad the engine syncs automatically. On the Mac it runs with `automaticallySync` off, because there an automatic engine's requested fetches returned nothing for as long as half an hour while another device's changes waited on the server (seen against real iCloud on 2026-12-10): the Mac fetches at launch, when it comes forward and on a push, and the transport sends queued changes a second after they're queued, doubling the wait up to five minutes while a send leaves changes behind. `CKSyncEngine` asks the server what changed only after a push or when its own scheduled sync runs, and on iPhone and iPad the system can hold that back for minutes after launch, so each sync (launch, coming forward, turning sync on) also reads the `Sounds` zone's changes since a token the ledger keeps (`libraryChanges(since:)`) and applies them like a fetch. Changes already applied are skipped by their change tag. Without it, what another device did while the app was closed or sync was off stayed unseen until the next push (seen on an iPad on 2026-12-10). The tests use an in-memory server shared by simulated devices (`CantisTests/Helpers/FakeSoundCloud.swift`). `SoundSync` (`@MainActor @Observable`) is what the UI sees. Local changes, transport events and the musician's requests run one at a time on the engine's queue. Calls that make the transport call back (send, fetch, download) are made outside that queue.

**Records.** The container is `iCloud.app.aer.cantis`, shared by both apps, and it has two custom zones in the private database:

| Zone | Record type, name | Fields |
| --- | --- | --- |
| `Sounds` | `Sound`, `sound-<UUID>` | `payload`: the `SoundProject` JSON without clips, versions and `updatedAt`; `editedAt`; `fieldEdits`; `updatedAt`; `schema` |
| `Sounds` | `SoundClip`, `clip-<UUID>` | `payload`: the `SoundSourceClip` JSON; `sound`; `size`; `editedAt`; `fieldEdits` |
| `Sounds` | `SoundVersion`, `version-<UUID>` | `payload`: the `SoundVersion` JSON; `sound`; `size`; `editedAt`; `fieldEdits` |
| `SoundFiles` | `SoundFile`, `clipfile-<UUID>` / `versionfile-<UUID>` | `asset` (the recording or version file); `sha256`; `size`; `sound` |

Payloads are the app's Codable values, so fields the models gain (such as `SoundVersion.model` and the per-model active versions) travel without schema work. A payload from a newer build is hashed after this build decodes it, so fields it doesn't know never read as a local edit. Every field is in `encryptedValues`. Nothing is queried, so nothing needs an index. `Adapter/Training/`, caches and `device.json` are never synced.

**Download on demand.** `CKSyncEngine` fetches only the `Sounds` zone (`nextFetchChangesOptions` and every requested fetch name it). A device learns about a recording or version from its small record, and fetches the `SoundFile` record, with its asset, by ID through `CKFetchRecordsOperation`, which reports progress. Macs download everything. iPhone and iPad download each sound's active versions (every model's active choice) and anything asked for (`SoundSync.download`). Downloads may use cellular data, on purpose: what an iPhone or iPad fetches by itself is bounded to the active versions, and waiting for Wi-Fi would leave a sound unplayable away from it. Downloads sync starts by itself run at utility priority, and one the musician asks for runs at once. A push only fetches records on iPhone and iPad; their files download when the app comes forward. Uploads go when `CKSyncEngine` sends (on the Mac, when the transport's scheduled send runs). There is no cellular setting. `SoundSync.evict` removes a file from the device and keeps it on the shelf and in iCloud. An evicted file isn't fetched again by itself. Each sound's `device.json` records which items' files are in iCloud, which were evicted and which were requested. `reconcileVersions` keeps a version whose file is missing when iCloud has it, so listing the library never drops a version that isn't downloaded yet. Downloads are staged in the sync folder, checked, and moved into place only if the item is still in the manifest, so a file deleted remotely while it downloads can't come back as an orphan.

**Someone else's data.** Record names are parsed back to a kind and a UUID or the record is ignored. File names come from UUIDs and the manifest, never from a record. Payloads are bounded: a clip's extension must be short and alphanumeric, durations and captions are bounded, and versions go through `SoundVersion.bounded`. A downloaded version must match its `sha256`, stay under `SoundVersionArchive.maximumFileSize`, pass `SoundVersionArchive.validate`, and be made for the model its record names (`SoundAdapter.model(in:)` of its header against `SoundVersion.modelName`). A version for a model this build doesn't know can't be validated as an adapter: it is kept as it is if its header names that same model. A downloaded recording must match the clip's own SHA-256, stay under 1 GB, decode, and be the length its clip says. A file that fails is discarded and shown as failed. Asking for it again retries.

**Conflicts.** Recordings and version files are immutable by UUID: a file goes up once and a conflict on a file record means the server already has it. The mutable records are the sound (name, active choices, press count), clips (caption, role, passage) and versions (name, note). Each record carries the server's change tag, as system fields kept in the ledger. A record changed on one side takes that side. A record changed on both is detected by the tag, either as `serverRecordChanged` on save or as a fetched change over a local edit not yet sent. Then it is merged field by field against the server copy this device last saw (the ledger keeps it): a top-level payload field changed on one side takes that side, so a rename on the iPhone and a new active version from training on the Mac both survive. A field changed on both takes the later edit (each record carries `fieldEdits`, the time each field last changed), and the server wins a tie. Wall-clock times only break that tie; the tags decide whether there is a conflict at all. A fetched record whose tag the device already has (its own save coming back) is ignored. A delete beats a concurrent edit: a locally deleted record is tombstoned, so a stale fetched copy is deleted again rather than applied. A save that finds its record gone (`unknownItem`) deletes nothing: the record waits (`SoundSyncLedger.unconfirmed`) for the next fetch, which carries the delete if another device made one, and the delete then wins. If no delete arrives, the server lost the record and it is saved again as new. Two Macs that train the same sound while apart both press the next number. Every device settles the tie the same way: the earlier version keeps the number and the later one takes the next free number and its default name.

**Deletes.** Deleting a sound, recording or version deletes its records and file records everywhere. A remote delete that meets a running training job on the same sound waits in the ledger and retries on the next sync. A sound deleted on another device while this one has recordings or versions whose file never reached iCloud (trained offline, not sent yet, refused as too large, or waiting on a full iCloud even though the item's record went up) is not destroyed: what iCloud had goes, the unsent work stays, and the sound is kept on this device with `SoundSyncSoundState.keptAfterDeleteElsewhere` for the UI to explain. Whether an item is protected is decided by its file (`device.json`'s `cloudFiles` and the file record), never by its record, and holds in any order the deletes arrive: item deletes before or after the sound's, in one fetch or split across several. A recording or version deleted elsewhere on its own, whose file never left this device, stays here too, on this device only (`SoundDeviceState.localOnlyItems`, shown in `itemsKeptAfterDeleteElsewhere` and as `.onThisDeviceOnly`), since no other device could have had its audio; the rest of the sound keeps syncing. "Keep only on this device" chosen on another device is a delete as far as this one is concerned, with the same protection; that device doesn't wait for a file its maker never uploaded before it withdraws. Letting it sync again uploads it, and its sound record carries `recreatedAt`, so the device that deleted it takes it back instead of deleting it again. A sound folder that disappears without a delete in Cantis isn't treated as a delete: its records are fetched again by ID.

**Keep only on this device.** `SoundSync.setKeepOnThisDevice(true, sound:)` takes the sound out of iCloud: its records are tombstoned and deleted, and other devices drop their copy. If this device lacks some of the sound's files, they download first, so removing the iCloud copy never loses a file only iCloud had. Letting it sync again uploads it as new.

**Accounts.** The ledger remembers a hash of the iCloud user record name. Signing out pauses sync with "not signed in", keeps every local sound and keeps the ledger, so signing back in to the same account carries on. A different account never merges silently. Sync pauses with `.accountChanged` until the musician calls `useCurrentAccount()`. Then every sound already on the device is held for the account it came from (`SoundDeviceState.heldForAccount`, shown as `SoundSyncSoundState.fromAnotherAccount`), the ledger is reset, and the new account's sounds download. A held sound is left alone: nothing of it is uploaded to the new account, and nothing of it is deleted anywhere. It is not "keep on this device", which would take it out of its own account. When the previous account signs in again, its held sounds rejoin it by themselves and catch up; the musician can also let a held sound sync into the current account with `setKeepOnThisDevice(false, sound:)`. Only this device's own decisions take anything out of iCloud: a delete made here, or "keep only on this device" for a sound this device has synced with the current account. If the musician deletes Cantis' iCloud data, sync turns off on each device with `.iCloudDataRemoved` and every local sound stays. Turning sync on again uploads them. After an encrypted-data reset, the device uploads its sounds again.

**Failures.** `CKSyncEngine` retries transient errors itself. When iCloud is full, the changes it refused are parked and offered again on the next sync (launch, foreground or push), not in a tight loop, and the status reads `.unavailable(.storageFull)`. A missing zone is recreated. A request iCloud refuses as too large (`limitExceeded`) is sent again in halves; a record that fails alone is too large for iCloud, stays on this device, shows `.failed(.tooLarge)` ("Too large for iCloud, so it stays on this device") and is never sent again (`SoundSyncLedger.refused`). Files over `Configuration.maximumUploadBytes` (250 MB) are never sent. Changes parked by a full iCloud are not queued again between syncs. Pending changes and the fetch position survive relaunches in the serialized engine state. Events a stopped `CKSyncEngine` still delivers, its last state update included, are dropped, so turning sync off mid-fetch can't save a fetch position past changes that were never applied. A downloaded asset is copied out of CloudKit's cache inside the per-record callback, before the operation completes and CloudKit may purge it. Saves are idempotent: a resend of a save whose reply was lost meets its own content on the server and is adopted.

**Entitlement gating.** `swift build` produces an unsigned binary without the iCloud entitlement, and touching `CKContainer` there stops the app. `CloudEntitlement.hasCloudKit(container:)` reads the running app's entitlements without CloudKit. The Mac uses `SecTaskCopyValueForEntitlement`. A simulator build reads the `__TEXT,__entitlements` section Xcode embeds. A device build reads its own code signature. Without the entitlement, `SoundSync.standard` creates no transport and the status reads `.unavailable(.notInThisBuild)`. Debug sessions with temporary stores (layout audit, sound demo, render check) never get a transport.

**Status for the UI.** `SoundSync.status` is `.off`, `.unavailable(reason)`, `.syncing(progress)` or `.upToDate(date)`. `items[id]` gives each recording's and version's `SoundSyncItemState`: only on this device, sending, in iCloud and on this device, in iCloud only (with size), downloading (bytes), or failed (reason). `CKSyncEngine` doesn't report upload progress for a record, so "sending" reads 0 bytes sent until the record is saved. `cloud` counts sounds, recordings, versions and bytes in iCloud. `arrivals` lists versions that came from another device for the UI to animate once (`consumeArrival`). `libraryRevision` bumps when a change from iCloud lands, and the Mac's Sounds page reloads on it.

**Wiring.** Both apps create `SoundSync.standard(store:)` at launch, put it in the environment, start it when the window appears, and register for remote notifications only in an entitled build. Becoming active or coming forward calls `refreshIfStale()`, which skips while a sync runs or within a minute of the last one (on iPhone and iPad `CKSyncEngine` also follows pushes by itself; on the Mac the push handler is what fetches). `refresh()` ("Try again") is coalesced: one sync runs and any number of further requests collapse into one more. A push calls `fetchForPush()` (`AppDelegate` on the Mac, `MobileAppDelegate` on iPhone and iPad), which fetches and sends nothing, and answers the system within 20 seconds. The iPhone and iPad app gets the sound library through `soundSync.store`. Training code stays Mac-only: the store takes the training lock only on macOS.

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

Built-in ACE-Step models download their prebuilt pack from the `coreai/` folder of their Hugging Face repo after the model files, folded into the same progress value. `CoreAIPackCatalog` reads `Resources/CoreAIPacks.json`, written by `tools/coreai/publish_packs.py`, for the pinned commit and each file's size and SHA-256. Files collect in `CoreAIPackDownloads/` and land there only once their whole-file SHA-256 verifies. An interrupted file keeps its partial bytes and resumes with an HTTP Range request. The installed pack records its catalog revision, so a newer upload is offered as an update, and deleting a model removes its pack and partial downloads. A 404 marks the pack as not yet published and leaves the model installed. The finished download installs through `CoreAIPackStore.installDownload`, which reuses the folder installer below.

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
- Required entitlements: `com.apple.security.network.client` (for HuggingFace downloads and iCloud), `com.apple.security.files.user-selected.read-write` (for audio import / export panels), `com.apple.security.device.audio-input` (for Record), and for sound sync `com.apple.developer.icloud-services` (CloudKit), `com.apple.developer.icloud-container-identifiers` (`iCloud.app.aer.cantis`) and `com.apple.developer.aps-environment`. The iPhone and iPad app has the same iCloud keys, `aps-environment`, and the `remote-notification` background mode.
- Because there is no Python subprocess, sandbox compatibility is no longer an architectural blocker — Mac App Store distribution is feasible once code signing and packaging are in place. `Cantis.xcodeproj` provides the app-bundle project alongside the SPM development build. Verify signing, entitlements, and packaging for each release using [the release checklist](RELEASE_CHECKLIST.md); source entitlements alone do not sandbox a terminal-launched executable.

### Mac treble restoration

The generation coordinator snapshots the local Restore treble preference when a job starts. Both Core AI and Flash pass 48 kHz interleaved stereo through the same step after decoding and before the storage encoder. Direct reference renders keep the original samples. A 100 Hz profile over up to 32 windows identifies a cutoff. Silence, full-band material and the opt-out path skip network inference.

The signed Mac app embeds the pinned SafeTensors model. MLX runs its seven-block latent bridge and temporal envelope predictors on CPU with per-render deterministic noise. A 1,024-point transform uses a 512-sample hop. Blocks have 32 frames of context and a one-hop crossfade. Only the synthesized residual is projected into the missing band. Peak protection can scale the mix. The desktop detector, random stream and bounded transforms differ from the research script, so their outputs need not be sample-identical.
