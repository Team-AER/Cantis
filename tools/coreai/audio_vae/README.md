# Core AI audio codec

Export both Oobleck functions from Cantis’s fused FP16 VAE checkpoint. The Swift wrapper runs either direction with Float32 data, validates the checkpoint digest, and trims overlapping slices at their actual lengths.

| Function | Input | Output |
| --- | --- | --- |
| `decode` | `[1, T, 64]` acoustic latents | `[1, T × 1920, 2]` interleaved stereo PCM at 48 kHz |
| `encode` | `[1, T × 1920, 2]` aligned stereo PCM | `[1, T, 64]` acoustic posterior mean |

The graph accepts variable-length temporal slices. The wrapper uses the existing MLX codec’s 50-frame processing chunks and up to 16 real context frames on each side, including shorter first and last windows. The audio loader pads source audio to complete 1920-sample units before calling the encoder.

## Export and verify

Use the Python environment described in [the text encoder instructions](../text_encoder/README.md). Set `vae_dir` to the active model’s `vae` directory. Export once into a new directory. The paired Core AI asset requires about 342 MB of additional storage.

```sh
/tmp/cantis-encoder-env/bin/python tools/coreai/audio_vae/export.py \
  "$vae_dir/vae_weights.safetensors" "$vae_dir/CoreAIAudioVAE"
work_dir="$(mktemp -d)"
/tmp/cantis-encoder-env/bin/python tools/coreai/audio_vae/make_cases.py \
  "$vae_dir/vae_weights.safetensors" "$work_dir/cases"
xcrun swiftc -swift-version 6 -O -parse-as-library -target arm64-apple-macos27.0 \
  Cantis/Inference/CoreAI/CoreAIModelPackage.swift Cantis/Inference/CoreAI/CoreAIAudioVAE.swift \
  tools/coreai/audio_vae/VerifyVAE.swift -o "$work_dir/verify"
"$work_dir/verify" "$vae_dir" "$work_dir/cases" 1 117
```

The independent MLX reference covers the shortest slice and a three-chunk clip with an 82-frame interior window and a partial final chunk. The 117-frame comparison on macOS 27.2.1 yielded peak absolute error of 0.00003686 for decoding and 0.00002242 for encoding. The verifier checks every output sample and fails if the maximum absolute error reaches 0.001 or relative RMS error reaches 0.0001. [Cantis checkpoint](https://huggingface.co/Team-AER/ace-step-v1.5-mlx/tree/75a8d3b1c857b89e838e184b14b6d58554e89741/vae)
