<p align="center">
  <img src="docs/AppIconSource.png" width="112" alt="Cantis app icon: a black record with a pink sound-wave label, centred on a cobalt square" />
</p>

# Cantis

**An on-device music studio for Apple silicon, maintained by Team AER.** Cantis turns text prompts, lyrics, tags and reference audio into music on macOS 27 or later. Flash runs in MLX and ACE-Step v1.5 runs in Apple Core AI. MLX tunes personal sounds locally on the Mac for Fast, Detailed and Exploratory.

**Flash for Mac, iPhone and iPad** uses [ACE Music](https://acemusic.ai) v1 Flash to turn a description, tags and optional lyrics into stereo music. Flash is the default for new word-based drafts on Mac and on supported iPhones and iPads with 8 GB or more RAM and Metal family Apple 7 or later. Cantis keeps your saved model choice on upgrade. Cantis runs the [upstream model](https://github.com/ACE-Music/ACE-Music-V1-Flash) locally in Swift and MLX. Its separate 7.72 GB download includes the [community license](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE).

Cantis for iPhone and iPad brings Compose, Library and the multitrack Mix editor to iOS and iPadOS 27. The mobile SFT pack renders 15- and 30-second takes with all 60 steps, mapped GPU weights and a timing and memory report saved with each take in Files. Open the **Cantis Mobile** scheme in Xcode. [Mobile guide](docs/USER_GUIDE.md#iphone-and-ipad) · [Model setup](tools/coreai/README.md#iphone-and-ipad) · [Product requirements](docs/MOBILE_PRD.md) · [Storyboard](docs/MOBILE_STORYBOARD.md)

[Product overview](https://aer.app/cantis/) · [Mac App Store](https://apps.apple.com/in/app/cantis/id6764599986?mt=12) · [User guide](docs/USER_GUIDE.md) · [Development](docs/DEVELOPMENT.md) · [Issues](https://github.com/Team-AER/Cantis/issues)

<p align="center">
  <img src="docs/marketing/sounds-iphone.jpg" width="880" alt="Cantis on iPhone: a sound arriving from the Mac, Compose rendering in that sound, the sound's versions for each model, and the Record room using the sound" />
</p>

**New in 1.2: your sounds on every device.** Tune a sound from your own recordings on the Mac, turn on iCloud in Sounds, and it arrives on your iPhone and iPad, where Compose and Record render in it. Sync uses only your private iCloud and is off until you turn it on. [Watch the demo](docs/marketing/cantis-sounds-demo.mp4) · [Marketing kit](docs/marketing/README.md)

Model weights download from Hugging Face during setup or when you add models. Each built-in ACE-Step model's Core AI pack downloads with it, so Cantis can render prompts, lyrics and audio on your Mac. See the [privacy policy](PRIVACY.md) for network and local-data details.

## Studio features

- **Compose:** describe a style, choose genre/instrument/mood tags, and write structured lyrics with a language hint.
- **Four Compose modes:** text-to-music, cover, repaint, and extract. Cover uses source audio and an optional reference clip; repaint uses source audio and a time-range mask; extract uses reference audio.
- **Creative controls:** duration, seed, steps, schedule shift, and guidance on SFT/Base models. On the Mac, Cantis starts with Flash (15 steps). Fast (Turbo, eight steps) is available for quick sketches. Choose Detailed (SFT, 60 steps) for finished takes or Exploratory (Base) for more variation. iPhone and iPad start with Detailed.
- **Mix:** layer generated tracks and imported recordings on a timeline. Trim, cut, split channels, separate sounds, and mix with live volume, pan, mute, and solo. Export a stereo mix or time-aligned tracks.
- **Listen and inspect:** playback, waveform visualization, and a live FFT spectrum analyzer.
- **Library:** search your takes, favorite them, and reuse saved presets and a tag library.
- **Sounds:** tune a personal sound from your own recordings for Fast, Detailed or Exploratory, compare a version with its model, and render in it from Compose and Record. With iCloud on, sounds sync to your other Macs, iPhones and iPads.
- **Export audio:** WAV, AAC, and ALAC (`.m4a` for the latter two). MP3 and FLAC are excluded from the supported-format picker.
- **Manage models:** in-app downloads for Flash, Turbo, SFT, and Base; compatible custom Hugging Face model repositories; low-memory settings and a built-in log viewer.

The landing page introduces this same studio workflow. This repository is the reference for implemented modes, supported formats, and current build requirements. LM-hint generation (`text2musicLM`) is not implemented; XL variants are conversion tooling targets and are not offered in the standard model picker. Generation speed depends on hardware, model, duration, and settings.

## How it works

```mermaid
flowchart LR
    User[Prompt, tags, lyrics, or audio] --> UI[SwiftUI studio]
    UI --> VM[ViewModels]
    VM --> Engine[NativeInferenceEngine]
    HF[Hugging Face model weights] --> Download[ModelDownloader]
    Download --> Files[Local model files]
    Files --> Engine
    Pack[Installed Core AI pack] --> Engine
    Engine --> Text[Core AI text and audio conditioning]
    Text --> DiT[ACE-Step DiT sampler]
    DiT --> VAE[Audio VAE]
    VAE --> Track[Local generated audio]
    Engine --> Flash[ACE Music Flash in MLX]
    Flash --> Track
    Track --> Player[Playback and FFT]
    Track --> Export[WAV, AAC, ALAC export]
    VM --> History[SwiftData history and presets]
    Track --> History
```

The engine, player, and persistence live in the same macOS app. Developers use Python offline to convert checkpoints and build Core AI packs. See [architecture](docs/ARCHITECTURE.md) for model storage, state transitions, and concurrency.

## Requirements

| Requirement | Current source build |
| --- | --- |
| Operating system | macOS 26+ for the library and MLX training. Music generation and comparison require macOS 27+. ACE-Step also needs a matching Core AI pack. |
| Hardware | Apple Silicon (M1 or later) |
| Memory | 16 GB unified memory recommended; smaller Macs may swap or run out of memory |
| Storage | Flash uses 7.72 GB. The first ACE-Step installation uses about 6.32 GB of weights, including the shared text and audio components. Each additional ACE-Step model adds about 4.79 GB. Allow additional space for the Core AI pack, temporary downloads and audio. |
| Toolchain | Xcode 27 with the macOS 27 SDK for a generation-capable build. The library and training also build with Xcode 26 and Swift 6.2. |
| Network | Initial model download and any later model additions/redownloads |

Storage figures are approximate manifest estimates, not guaranteed download sizes. Sandboxed app storage lives in its macOS container; terminal builds use the user Application Support directory.

## Build and make your first track

```bash
git clone https://github.com/Team-AER/Cantis.git
cd Cantis
swift run Cantis
```

Alternatively, open `Package.swift` in Xcode and run the `Cantis` executable target. `Cantis.xcodeproj` is also included for app-bundle, signing, and distribution work.

1. In the welcome tour, choose **Try a piano edit** to loop part of the sonata, then **Open in editor** to keep working on it. Choose **Download** on either tour page to install the music model in the background. You can also start the download later from the studio brief.
2. If the build needs a Core AI pack, choose **Install Core AI pack…** and select the matching folder. To produce one from local checkpoints, follow the [pack guide](tools/coreai/README.md).
3. In Easy, choose Start with words, enter a prompt and optionally add tags or lyrics. Advanced reveals sampling controls.
4. Generate, listen in the player, and export or favorite the result.

For audio modes, model switching, local storage, and troubleshooting, see the [user guide](docs/USER_GUIDE.md). Offline conversion instructions are in the [development guide](docs/DEVELOPMENT.md).

## Checks

```bash
tools/check.sh   # weight-free Swift tests and Python syntax, as CI runs them
```

Pull requests run `tools/check.sh` and a synthetic Core AI adapter probe on the Xcode 27 image. Pushes to `main` also run `tools/check.sh` on macOS 26 and build the iPhone and iPad app. Docs-only changes skip CI. Run the MLX integration suites on Apple silicon with Metal, and opt into real-weight render and training tests as described in the [development guide](docs/DEVELOPMENT.md).

## Repository and documentation

| Path | Purpose |
| --- | --- |
| `Cantis/Views/`, `ViewModels/`, `Components/` | SwiftUI studio and state |
| `Cantis/Inference/` | Native ACE-Step, text encoder, audio VAE, and LM components |
| `Cantis/Services/`, `Models/`, `Utilities/` | Audio, downloads, persistence, configuration |
| `CantisTests/` | Unit, Core AI generation and MLX training tests |
| `tools/convert_weights.py` | Offline weight converter |
| `tools/coreai/` | Offline pack builder, component exporters and parity checks |
| `Package.swift`, `Cantis.xcodeproj/` | Package build and bundled-app project |

- [Product spec](SPEC.md) and [agent guide](AGENTS.md)
- [User guide](docs/USER_GUIDE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Development guide](docs/DEVELOPMENT.md)
- [Pending plan](docs/PENDING_PLAN.md) and [release checklist](docs/RELEASE_CHECKLIST.md)
- [Contributing](CONTRIBUTING.md), [support](SUPPORT.md), [security](SECURITY.md), and [code of conduct](CODE_OF_CONDUCT.md)
- [Privacy](PRIVACY.md)

## Acknowledgements and license

Cantis builds on the music-generation work of [ACE-Step](https://github.com/ace-step/ACE-Step-1.5) and the on-device capabilities of [mlx-swift](https://github.com/ml-explore/mlx-swift). Thanks to those upstream contributors and the maintainers of [Swift Collections](https://github.com/apple/swift-collections) and [SwiftUI-Shimmer](https://github.com/markiv/SwiftUI-Shimmer).

The application is distributed under the [MIT License](LICENSE). Model checkpoints and third-party components retain their own licenses; check the corresponding model repository before using or redistributing weights.
