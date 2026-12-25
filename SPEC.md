# Cantis — product spec

This is the source of truth for what Cantis is, who it serves and how decisions get made. [AGENTS.md](AGENTS.md) explains how to work in the code. The [user guide](docs/USER_GUIDE.md) and [architecture](docs/ARCHITECTURE.md) explain how it behaves today. When a change disagrees with this spec, change the spec in the same pull request or don't make the change.

## What Cantis is

Cantis is an on-device music studio for Apple silicon. A musician describes a track in words, tags, lyrics or a clip of audio, and Cantis renders it locally with ACE-Step v1.5 or ACE Music v1 Flash on supported devices, then helps them listen, shape, mix and keep it. Nothing about the music leaves the device, except the personal sounds a musician chooses to sync to their own iCloud. The network is used to download models, to sync personal sounds through the musician's own private iCloud when they turn that on, and, in builds configured with a monitoring DSN, to send scrubbed crash reports.

It is a studio, not a prompt box. Generation is one instrument among the editor, the library and personal sounds, and every take can feed the next one.

**Who it's for:** musicians and producers who sketch ideas, want variations of their own material and care how their tools look and feel. They aren't ML engineers. The app speaks music, not model parameters.

**Where it runs**

| Surface | Role | Minimum |
| --- | --- | --- |
| Mac | The full studio: Compose, Record, Library, Mix editor, Sounds (personal-sound training), Models | macOS 27 |
| iPad | The studio in a smaller form, and a compact mixing desk | iPadOS 27 |
| iPhone | Sketch, audition variations, export a take | iOS 27 |

Personal sounds (their recordings and tuned versions) sync through the musician's own private iCloud to their other Macs, iPhones and iPads once they turn sync on, which is off by default and chosen per device. There is no Cantis account or server: the data sits in the musician's iCloud private database, which the developer can't read. Everything else stays on each device: takes, recordings in Library and mixes are not synced, and a shared audio file is the handoff for them.

## Principles

These settle most arguments. In priority order:

1. **On-device and private.** Rendering, training, lyrics and cover art all run locally. No accounts, no analytics. The one thing that leaves a device is a personal sound the musician chose to sync, and it goes only to their own private iCloud. Crash reporting exists only in builds given a DSN, and reports are stripped of content ([monitoring](docs/monitoring.md)).
2. **Real, not simulated.** Every feature either works or says plainly why it can't yet and what to do about it. No fake results, no substitute generators, no placeholder output dressed up as the real thing. Devices without Apple Intelligence are not a target.
3. **Design and motion are the product.** Visual quality, typography and animation come first. Don't flatten motion or detail to make a test pass or a diff smaller: fix the test.
4. **Apple first.** Build on Apple frameworks and system features (Core AI, Foundation Models, ImageCreator, AVFoundation, SwiftData, App Intents, Metal) before writing custom equivalents. Use them as building blocks inside Cantis' own interface. Generation UI stays inline in the desk or stage that started it, not in a stock sheet, popover or separate window.
5. **Speak music.** Show plain names (Fast, Detailed, Exploratory, Flash) and musical outcomes. Steps, CFG, SFT and Turbo belong in Model details and Advanced, not in primary UI.
6. **Respect the machine.** Compressed defaults for everything the app writes (AAC takes, Apple Lossless working audio, HEIC covers, capped caches), all adjustable in Settings ▸ Storage. Memory use is measured, not guessed. "Use less memory" really lowers the peak.
7. **One codebase, honest boundaries.** Mac and mobile share models, storage formats and inference code. When a platform can't do something yet, say so in the product and in this spec rather than shipping a weaker copy.

## The studio today

| Area | What a musician can do |
| --- | --- |
| **Compose** | Write a brief with tags and structured lyrics, choose a length and a model, and render. Four modes: start with words, reimagine a clip, change part of a clip, match a clip's sound. Easy by default; Advanced shows only the parameters inference actually uses. |
| **Record** | Record an idea with the microphone, trim it, describe what it should become and reimagine it on the same page, then compare the take with the recording. Up to 2 minutes on Mac, 30 seconds on iPhone and iPad. |
| **Lyrics and covers** | Foundation Models drafts and refines lyrics, and the "Write lyrics" App Intent works from Siri and Shortcuts. Image Playground, embedded inline on the cover desk, paints cover art the musician can steer. ImageCreator is used where the OS supports it. |
| **Library** | Search, favorite, play, reuse a brief, and export as WAV, AAC or ALAC. |
| **Mix** | Arrange takes and recordings on a timeline: trim, split, gain, pan, mute and solo, stem separation, Mix Check and tempo alignment. Generate a new lane or add an instrument (Exploratory model). Export a stereo mix or aligned tracks. |
| **Sounds** | Train a personal sound (a LoRA) from your own recordings with MLX on the Mac and tune it for Fast, Detailed or Exploratory: each run presses a version for one model, and each model has an active version. Compare a version with its model at the same seed. Compose and Record use the version that fits the chosen model and say so in place when the sound isn't tuned for it. With iCloud sync on (one switch on the Sounds page), sounds reach the musician's other devices: Macs download everything, iPhone and iPad download each sound's active versions and fetch the rest on request. |
| **Models** | Fast, Fast XL, Detailed and Exploratory download from Hugging Face with their Core AI packs. Flash has its own independent checkpoint download on Mac and supported mobile devices. Compatible custom repositories can be added. iPhone and iPad download Detailed, and Fast as an optional add-on, in the mobile layout, or import a folder prepared on a Mac. A Mac shares its installed Detailed or Fast model with an iPhone or iPad through AirDrop or another share destination, so the device needn't download it again. |
| **First run** | A piano tour that works before any model is installed. Editing and playback never wait for a download. |

## Models

- **Engine:** ACE-Step v1.5, about 2B parameters, compiled into four Core AI stages (text encoder, conditioner, DiT decoder, audio VAE). It renders 48 kHz stereo.
- **Variants:** Flash (15 steps) is the default for new word-based drafts on Mac and supported iPhone and iPad hardware. Fast (Turbo, 8 steps) is available for sketches and audio modes. Detailed (SFT, 60 steps) starts clip work and is the default on other mobile devices. Exploratory (Base, 60 steps) gives more variation.
- **Flash** is the starting model for Compose with words, tags and optional lyrics. [ACE Music](https://acemusic.ai) v1 Flash uses a 4-bit language model, a 15-step diffusion sampler by default and a 48 kHz stereo decoder in Core AI. Clip modes and personal sounds use ACE-Step.
- **ACE-Step weights and packs:** published under [Team-AER on Hugging Face](https://huggingface.co/Team-AER). Each repository holds MLX weights plus a `coreai/` pack. [`Cantis/Resources/CoreAIPacks.json`](Cantis/Resources/CoreAIPacks.json) pins every pack to a commit, with sizes and SHA-256 hashes. Pack building is offline Python tooling in [`tools/coreai/`](tools/coreai/README.md). No Python runs in the app.
- **Training:** MLX only, Mac only. A personal sound can be tuned on Fast, Detailed or Exploratory; each version belongs to one model. iPhone and iPad render with versions made on the Mac.
- **Fast XL** is an optional ACE-Step v1.5 XL Turbo download for Macs with at least 24 GB of unified memory. It uses eight steps, shares the text and audio files with Fast, and supports clip work. Personal sounds stay on the three regular ACE-Step models.
- **Not offered:** XL SFT and XL Base (converter only), LM-hint generation (`text2musicLM`), and quantized ACE-Step weights. Each needs real measurements before it ships.

## Direction

Where Cantis is heading, in rough order. Each item ships only when it meets the principles above.

1. **A dependable studio loop on Mac.** Brief → render → listen → cover → mix → export should feel immediate and never lose work. Keep render memory and time measured on Fast as the baseline. Move the Mix editor's generation sheet inline, the last generation UI still in a modal.
2. **Mobile parity where hardware allows.** Bring audio-conditioned modes, iPad inference and simultaneous studio activity to the same standard as text rendering, with measurements from physical devices. The open gaps are listed in the [mobile requirements](docs/MOBILE_PRD.md).
3. **Smaller, faster models.** Quantized or reduced-geometry packs, but only with measured quality, peak memory and speed on target devices. Never lower step counts silently or swap in a weaker model.
4. **Personal sound everywhere.** Adapters trained on Mac become usable in rendering on every device once the mobile training and inference stack is validated.
5. **Distribution.** The Mac App Store build stays sandboxed and signed. Direct downloads are notarized. Both follow [the release checklist](docs/RELEASE_CHECKLIST.md).

## Non-goals

- Cloud rendering, Cantis accounts, a Cantis-run sync service or any hosted backend. Sound sync uses only the musician's own private iCloud database.
- Syncing takes, Library recordings or mixes. Each device keeps its own.
- Supporting Intel Macs or devices without Apple Intelligence.
- Fallback or "lite" versions of features that a device can't run properly.
- Exposing ML internals as the main way to make music.
- Compatibility layers for old stored formats before a stable release. Prefer a clean break, but never destroy a musician's audio without asking.

## How decisions get made

- A feature is done when a musician can use it in the running app at a realistic window size, with its motion intact, and its docs match. Tests are a safety net, not the goal.
- Anything that uses more memory, storage or time is measured before and after the change, on the default model.
- A change to product scope, principles or direction updates this file in the same pull request.
