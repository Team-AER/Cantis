# Build and install a Cantis Core AI pack

Music generation in this version of Cantis requires Apple silicon, macOS 27 or later, and a compatible Apple Core AI pack. A pack contains its text, conditioning, denoising and audio-codec programs. The active Cantis model supplies the external checkpoints and tokenizer. Sound training uses MLX to learn a rank-eight LoRA adapter against the built-in Turbo checkpoint. The generator can load that adapter without rebuilding the pack.

## How Cantis gets a pack

Built-in models (Fast, Detailed and Exploratory) download their prebuilt pack from Hugging Face together with the model files, under the same progress bar. A model that is already installed without its pack shows **Download Core AI pack** in the model sheet, Settings ▸ Models, the welcome tour, the Sounds versions shelf and the studio toolbar. Each pack lives in a `coreai/` folder in its model's own repo, in the layout below. `Cantis/Resources/CoreAIPacks.json` pins the upload commit and lists every file's size and SHA-256, so the app shows the download size up front and rejects any file that differs. Until a pack is published and recorded there, Cantis says it isn't available to download yet and keeps the model installed.

Custom models have no hosted pack. For those, choose **Choose a pack folder…** and select the folder from `build_pack.py` that contains `dit`, `text` and `vae`.

Either way, Cantis copies all four components into Application Support, checks the checkpoint bindings and loads the functions. It changes the active installation only after verification succeeds. A failed or interrupted replacement leaves the previous selection usable. Each installed weights directory has its own selection. On macOS 26, the library and supported MLX training features remain available. To generate music on that system, use an earlier Cantis release with MLX generation. On macOS 27 or later, install a matching pack to enable generation for the selected model.

For a developer preview that includes packs in the app bundle, see [Package a local app preview](../../docs/DEVELOPMENT.md#package-a-local-app-preview).

## Build from local checkpoints

Use the full Cantis-format FP16 model folder for the selected variant. The converter reads `dit/dit_weights.safetensors`, `text/text_weights.safetensors` and `vae/vae_weights.safetensors`. Set up a development environment once on Apple silicon. The following versions were used for the production checkpoint checks on macOS 27.2.1 with Xcode 27.2.

```sh
uv venv --python 3.13 /tmp/cantis-pack-env
uv pip install --python /tmp/cantis-pack-env \
  torch==2.12.1 coreai-core==1.0.0 coreai-torch==0.4.4 safetensors==0.8.0
```

Run the builder from the repository root with local paths. It works offline after the dependencies and converted checkpoints are present. Cantis itself runs the resulting assets in Swift. The app does not need a Python installation.

```sh
/tmp/cantis-pack-env/bin/python -B tools/coreai/build_pack.py \
  '/path/to/converted/model' '/path/to/exports/Turbo Core AI'
```

The builder checks the external decoder’s weight names, shapes and types, selects its 2B or XL graph, exports the four stages and verifies each compiled program’s SHA-256. It writes the pack into a temporary sibling and publishes it with one rename. Choose a new output name for an update. Existing output directories are preserved. An abrupt process termination can leave a hidden `.cantis-coreai-*` staging directory in the output parent.

```text
dit/CoreAIConditioner/   Conditioner.aimodel, manifest.json, null.f32
dit/CoreAIDecoder/       Decoder.aimodel, manifest.json
text/CoreAITextEncoder/  Conditioning.aimodel, manifest.json
vae/CoreAIAudioVAE/      Codec.aimodel, manifest.json
```

A built-in 2B pack occupies approximately 3.17 GB of logical storage. It contains exported model parameters in its Core AI assets. Keep the original model installed for the decoder, tokenization, silence latent and checkpoint verification. Clips, prompts, training examples, adapter files, raw safetensors and the optional LM are separate from the pack.

## Publish the built-in packs

`publish_packs.py` builds each built-in pack, uploads it to `coreai/` in that model's repo with the `hf` CLI and records the commit, sizes and SHA-256s in `Cantis/Resources/CoreAIPacks.json`. It uses your existing Hugging Face login (`uvx --from huggingface_hub hf auth login`) and runs `hf` through `uvx` when it isn't installed. It never reads or prints a token. It uploads only the files the app installs, then checks the uploaded tree against the local files before recording anything. Commit the updated catalog so the app offers the packs.

```sh
hf auth login   # once, with write access to the Team-AER repos

/tmp/cantis-pack-env/bin/python -B tools/coreai/publish_packs.py --dry-run \
  --turbo '/path/to/converted/turbo' --sft '/path/to/converted/sft' --base '/path/to/converted/base' \
  --out '/path/to/new/packs'
```

Run the same command without `--dry-run` to build and publish. SFT and Base reuse compatible stages from the Turbo pack built in the same run. To publish packs you have already built, pass the folder that holds them instead:

```sh
python3 -B tools/coreai/publish_packs.py --from-packs '/path/to/packs'
```

The folder may hold `Turbo Core AI`, `SFT Core AI` and `Base Core AI`, or `turbo`, `sft` and `base`. Any subset works, and the catalog keeps entries for packs you don't republish. Each upload is equivalent to `hf upload Team-AER/<repo> <pack> coreai --repo-type model`.

## Share compatible stages across packs

Pass one or more trusted, previously exported pack roots with `--reuse-pack`. The builder clones matching stages on APFS and uses ordinary copies on filesystems without clone support. An incompatible stage is exported from the selected weights. A corrupt matching asset stops the build.

```sh
/tmp/cantis-pack-env/bin/python -B tools/coreai/build_pack.py \
  '/path/to/converted/sft' '/path/to/exports/SFT Core AI' \
  --reuse-pack '/path/to/exports/Turbo Core AI'
```

| Stage | What must match |
| --- | --- |
| Text encoder | SHA-256 of the entire `text_weights.safetensors` file |
| Audio VAE | SHA-256 of the entire `vae_weights.safetensors` file |
| Conditioner and learned unconditional embedding | SHA-256 of the entire `dit_weights.safetensors` file |
| DiT decoder | Exact supported architecture, projection names, FP16 weight shapes and graph interface. The Swift runner supplies learned weights from the selected checkpoint and optional FP32 adapter factors at load time. |

Byte-for-byte identity matters for the three weight-bound stages. Repacking numerically identical tensors into a different safetensors file changes the digest and requires a matching export. Turbo, Base and SFT can share the 2B decoder graph and any byte-identical shared checkpoints. Their different DiT files require separately bound conditioners. Use the standard model installation for tokenizer, silence latent and any additional files required by the app.

## Supported combinations and verification

- Text-to-music, cover, repaint and reference-audio extraction use the four generation components. The 5 Hz LM hint mode has no Core AI graph in this pack.
- Built-in 2B Turbo, Base and SFT checkpoints have real-weight exports. Turbo uses distilled guidance. Base and SFT use two-pass classifier-free guidance selected by the app’s model variant.
- A compatible full custom checkpoint must follow the same Cantis conversion conventions and ACE-Step architecture, including the Qwen text and Oobleck audio stages. Raw upstream checkpoints, quantized checkpoints, standalone LoRA files and arbitrary third-party architectures require separate conversion or implementation. The pack builder recognizes the 32-layer XL decoder geometry. XL has a reduced-size decoder test with its asymmetric projection dimensions. A complete real XL pack requires the corresponding full converted XL weights.
- Sound training is scoped to the built-in Turbo model. A trained adapter must belong to that same base identity and match the decoder’s rank, parameter names and tensor shapes.

The component tests compare actual Swift Core AI outputs against independent numeric references. See the [text encoder](text_encoder/README.md), [conditioner](conditioning/README.md) and [audio codec](audio_vae/README.md) instructions. The decoder has a [reference generator](dit/verify.py) and a [Swift verifier](dit/VerifyDecoder.swift). Apple documents conversion and native execution in the [PyTorch export guide](https://apple.github.io/coreai-torch/) and [Core AI framework reference](https://developer.apple.com/documentation/coreai/).

## iPhone and iPad

Open Cantis.xcodeproj, select the **Cantis Mobile** scheme and run on an iPhone or iPad with OS 27 or later. The scheme uses Release for on-device measurements. The simulator supports composing drafts, playback, library management and audio editing. Use physical hardware for inference.

The app downloads the model itself: **Download Detailed** in **Models** fetches the same files `prepare_mobile_model.py` assembles, straight from Hugging Face at the commits pinned in `Cantis/Resources/CoreAIPacks.json`. Detailed takes the conditioner, text encoder and audio codec stages from the SFT repo's `coreai/` pack plus its DiT weights and silence latent, and the text and codec weights and tokenizer from the Turbo repo, as on the Mac. The Fast add-on takes the Turbo pack's conditioner stage, DiT weights and silence latent. Every pack file is checked against its catalog SHA-256, every weight file against its stage manifest's `weightsSHA256`, and the rest by size, in a staging folder; the folder moves into Documents only once all of it passes. The download runs in a background `URLSession`, so it survives backgrounding, interruptions and relaunches. Publishing a new pack with `publish_packs.py` updates what the app downloads.

To install without the in-app download, for example on a device without a connection, prepare the external model folder on a Mac using the original 2B SFT weights and their matching exported Core AI pack. The output uses approximately 9.5 GB. It includes the tokenizer, silence latent, weights and three weight-bearing programs. The two fixed denoiser programs ship with the app.

    python3 tools/coreai/prepare_mobile_model.py --weights "/path/to/SFT weights" --pack "/path/to/SFT Core AI" --output "/path/to/SFT"

Drag the SFT folder into Cantis under Files in Finder, or copy it to On My iPhone or On My iPad → Cantis. For a connected development device with the app already installed, Xcode also supports the following command.

    xcrun devicectl device copy to --device "DEVICE" --domain-type appDataContainer --domain-identifier app.aer.cantis --source "/path/to/SFT" --destination Documents/SFT

The optional Turbo add-on uses approximately 6.4 GB and shares the installed SFT tokenizer, text encoder and audio codec. Prepare it with the original 2B Turbo weights and matching Turbo pack, then copy the resulting **Turbo** folder alongside **SFT**.

    python3 tools/coreai/prepare_mobile_model.py --turbo --weights "/path/to/Turbo weights" --pack "/path/to/Turbo Core AI" --output "/path/to/Turbo"

Cantis on a Mac can make the same folders itself: with the Detailed or Fast model and its Core AI pack installed, **Settings → Models → Share to iPhone or iPad** sends a `.cantismodel` package through the share menu, usually AirDrop. It holds exactly the layout above plus `Info.json`, which lists each file's size and SHA-256 (format version 1, `pack` is `sft` or `turbo`). Opening it on the device imports it through the same installer as a folder, which also checks the staged files against `Info.json` before activating them. The Mac checks each stage against its checkpoint first, as this script does.

In **Models**, tap **Download Detailed**, or choose **Import a folder**, or use **Check installed files** after copying a folder in Finder. Both the download and the import verify staged programs and weights before activating the pack. In **Compose**, enter a brief, choose a clip length, and tap **Generate music**. The optional model and denoiser choices are under **Advanced**. Leave Cantis in the foreground. Open a take in **Library** for playback, audio export and its JSON measurements. The app stores them in Renders inside its Files folder. An interrupted run retains its last recorded stage.

| Render profile | Sampling steps | Guidance |
| --- | ---: | --- |
| SFT | 60 | 15, with both guidance predictions computed within each block |
| Turbo | 8 | 1, using the separately distilled checkpoint |

The **Denoiser** picker controls the repeated decoder blocks. **CPU** requests CPU-only execution for those blocks. **Prefer GPU** asks Core AI to specialize them for the GPU. The other model stages use Core AI's default placement. Use the launch arguments `--decoder-compute cpu` or `--decoder-compute gpu` to reproduce a selection in a fresh process.

SFT defaults to GPU-preferred decoder blocks with memory-mapped weights. See the [iPhone 17 measurements](dit/README.md#iphone-17-render-measurements).

The 15-second graph uses two 94-row groups per guidance branch and the 30-second graph uses three 125-row groups. SFT processes corresponding rows from both branches in one matrix multiply and retains attention across each branch’s full clip. The device runner loads each stage in sequence. Each decoder block receives read-only FP16 weight views, and the next block consumes its output directly. The iOS target requests extended virtual addressing to map the 4.79 GB checkpoint. The audio codec decodes 25 frames per chunk. To regenerate a weight-independent program in the pack-builder Python environment, run the decoder exporter with a new output path.

    python3 tools/coreai/dit/export.py "/path/to/new/15s" --mobile-seconds 15
    python3 tools/coreai/dit/export.py "/path/to/new/30s" --mobile-seconds 30

Render time starts before model loading and ends after WAV export. The app records the kernel's process high-water mark and samples current physical footprint and available headroom. When a render sets a new process high-water mark, **Peak memory** shows that exact value. Otherwise **Peak memory (sampled)** shows the largest footprint observed during that render. The sampler requests cancellation if it observes a peak of 2.5 GB (2,500,000,000 bytes). Core AI finishes the active operation before cancellation takes effect.

For an independent process high-water mark for each preset, launch each in a fresh process. The Xcode launch arguments `--render-preset 15` or `--render-preset 30` start a render automatically. Choose `--render-profile sft` or `--render-profile turbo`.

The JSON records whether the default and selected decoder specializations were already cached and how long each lookup and load took. The first denoising step can also include input-shape preparation. Later step timestamps allow comparisons of sustained speed. [Apple's specialization and caching guide](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching)
