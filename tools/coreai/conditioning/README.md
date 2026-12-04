# Core AI music conditioning

The condition package consumes the two outputs of Cantis’s Qwen text encoder and a 750-frame acoustic reference. It projects caption states, runs all eight lyric layers and all four timbre layers, then packs the valid states in the decoder’s expected order. Swift uses the learned unconditional embedding when both text inputs are empty.

| Function | Input | Output |
| --- | --- | --- |
| `text` | FP32 `[1, T, 1024]`, up to 256 caption tokens | FP32 `[1, T, 2048]` |
| `lyrics` | FP16 `[1, L, 1024]`, up to 2048 lyric tokens, and Int32 positions | FP32 `[1, L, 2048]` after the model’s FP16 output cast |
| `timbre` | FP32 `[1, 750, 64]` and Int32 positions | FP32 `[1, 1, 2048]` |
| `cover` | FP32 `[1, 40, 64]`, eight independent five-frame groups | FP32 `[1, 40, 64]` acoustic hints |

The cover graph performs attention pooling, six-dimensional finite scalar quantization and acoustic detokenization. The Swift wrapper accepts any complete five-frame groups. It pads the final batch to eight groups, trims its output and discards source frames left over from a partial group. `condition` returns FP32 `[1, L + 1 + T, 2048]` in lyric, timbre, caption order for nonempty conditioning.

## Export and verify

Set `model_dir` to the full converted Cantis model directory. Use the environment in the [pack instructions](../README.md) and install `mlx==0.32.5` there for the independent reference. Run from the repository root.

```sh
/tmp/cantis-pack-env/bin/python tools/coreai/conditioning/export.py \
  "$model_dir/dit/dit_weights.safetensors" "$model_dir/dit/CoreAIConditioner"
work_dir="$(mktemp -d)"
/tmp/cantis-pack-env/bin/python tools/coreai/conditioning/make_cases.py \
  "$model_dir" "$work_dir/cases"
xcrun swiftc -swift-version 6 -O -parse-as-library -target arm64-apple-macos27.0 \
  Cantis/Inference/CoreAI/CoreAIModelPackage.swift \
  Cantis/Inference/CoreAI/CoreAIConditioner.swift tools/coreai/conditioning/VerifyConditioner.swift \
  -o "$work_dir/verify"
"$work_dir/verify" "$model_dir/dit" "$work_dir/cases"
```

The default fixture uses actual embedding-table values, a 134-token lyric that crosses the local-attention radius, the model’s silence-timbre input and nine complete cover groups plus two trailing frames. On the real 2B Turbo, Base and SFT checkpoints, relative RMS error stayed below 0.00022 for lyrics, 0.000001 for caption projection, timbre and cover. All three unconditional embeddings matched exactly. The real Turbo lyric branch also passed at the 1-token and 2048-token boundaries, with relative RMS error below 0.00022. Use `--lyric-length` on `make_cases.py` to check other sequence lengths.
