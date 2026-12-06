# Core AI text conditioning

The converter consumes the FP16 safetensors file produced by Cantis’s existing weight converter. It exports the entire 28-layer Qwen3 text encoder and the raw lyric embedding lookup into two named functions in one Core AI asset. Python runs offline during export. Swift loads the exported graph on macOS 27 or later.

| Function | Input | Output before trimming |
| --- | --- | --- |
| `encode` | `tokens` as Int32, shape `[1, 256]` | `hidden` as Float32, shape `[1, 256, 1024]` |
| `embed` | `tokens` as Int32, shape `[1, 2048]` | `hidden` as Float16, shape `[1, 2048, 1024]` |

The Swift wrapper accepts the tokenizer’s original IDs, pads on the right and returns only the requested hidden states. Causal attention keeps padding outside earlier tokens’ attention window. The embedding lookup has no cross-token interaction. The text projector, lyric encoder and subsequent music generation stages consume these states independently.

## Export the production package

Use an isolated Python environment on Apple silicon. The verified versions are Python 3.13, PyTorch 2.12.1, safetensors 0.8.0 and coreai-torch 0.4.4. Run from the Cantis repository root. Set `text_dir` to the active model’s `text` directory.

```sh
uv venv --python 3.13 /tmp/cantis-encoder-env
uv pip install --python /tmp/cantis-encoder-env torch==2.12.1 safetensors==0.8.0 coreai-torch==0.4.4
/tmp/cantis-encoder-env/bin/python tools/coreai/text_encoder/export.py \
  "$text_dir/text_weights.safetensors" "$text_dir/CoreAITextEncoder"
```

The exporter checks each tensor’s name, shape and type. It stages the output in a temporary sibling directory and publishes a new package on success. The package contains `Conditioning.aimodel` and `manifest.json`. The manifest binds the graph to the original checkpoint using SHA-256. The wrapper checks the digest during initialization. A built-in Turbo export takes about 1.2 GB of additional storage.

## Verify a checkpoint

The following commands compare Swift Core AI output with an independent MLX implementation. The first run uses a deterministic two-layer checkpoint and covers causal masking, group-query attention, split-half RoPE, RMSNorm and SwiGLU. It compares raw lyric embeddings exactly, verifies maximum sequence lengths, and checks that the runner rejects wrong weights and invalid input.

```sh
/tmp/cantis-encoder-env/bin/pip install mlx==0.32.5
work_dir="$(mktemp -d)"
/tmp/cantis-encoder-env/bin/python tools/coreai/text_encoder/make_test_package.py "$work_dir/mini"
xcrun swiftc -O -swift-version 6 -target arm64-apple-macos27.0 -parse-as-library \
  Cantis/Inference/CoreAI/CoreAIModelPackage.swift Cantis/Inference/CoreAI/CoreAITextEncoder.swift tools/coreai/text_encoder/VerifyTextEncoder.swift \
  -o "$work_dir/verify"
"$work_dir/verify" "$work_dir/mini"
```

To run against an exported production package and its original checkpoint, reuse the verifier.

```sh
/tmp/cantis-encoder-env/bin/python tools/coreai/text_encoder/make_test_package.py \
  --real-weights "$text_dir/text_weights.safetensors" "$work_dir/real"
"$work_dir/verify" "$work_dir/real" "$text_dir"
```

The production check exercises 1, 2 and 256 prompt tokens and lyric input up to 2048 tokens. The measured maximum absolute text error on the pinned Cantis Turbo checkpoint was 0.00036 on macOS 27.2.1 with Xcode 27.2. [Cantis checkpoint](https://huggingface.co/Team-AER/ace-step-v1.5-mlx/tree/75a8d3b1c857b89e838e184b14b6d58554e89741/text)

Apple documents graph export through PyTorch Extensions and native inference through the Core AI Swift framework. [Conversion workflow](https://apple.github.io/coreai-torch/) · [Core AI framework](https://developer.apple.com/documentation/coreai/)
