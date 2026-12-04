# Learned-layer parity probe

This standalone test exports Cantis’s first Qwen3 input RMSNorm with its learned FP16 scale. It compares Swift Core AI with MLX on four rows of 1024 FP16 activations. The inputs cover silence, near silence and two independent random rows. The full production text-conditioning stage and its verification commands are documented in [text_encoder/README.md](text_encoder/README.md).

Run from the Cantis repository root on Apple silicon with macOS 27 and its Swift SDK.

```sh
work_dir="$(mktemp -d)"
python3.13 -m venv "$work_dir/env"
"$work_dir/env/bin/pip" install coreai-core==1.0.0 mlx==0.32.5
"$work_dir/env/bin/python" tools/coreai/export_rmsnorm.py --fetch "$work_dir/graph"
xcrun swiftc -parse-as-library -target arm64-apple-macos27.0 \
  tools/coreai/VerifyRMSNorm.swift -o "$work_dir/verify"
"$work_dir/verify" "$work_dir/graph"
```

For a completely offline export after dependency installation, substitute `--weights /path/to/text/text_weights.safetensors` for `--fetch`. The network option reads three bounded byte ranges from the pinned checkpoint. The scale is 2048 bytes. [Cantis checkpoint](https://huggingface.co/Team-AER/ace-step-v1.5-mlx/tree/75a8d3b1c857b89e838e184b14b6d58554e89741/text)

The verified maximum absolute error was 0.0009765625 on macOS 27.2.1. Changing one expected output makes the verifier exit with a mismatch. Apple’s graph authoring and native inference documentation cover the two stages. [Core AI authoring](https://apple.github.io/coreai-torch/main/coreai-core/) · [Swift inference](https://developer.apple.com/videos/play/wwdc2026/324/)
