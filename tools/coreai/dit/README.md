# Core AI diffusion decoder

The decoder predicts one velocity field for a noisy ACE-Step latent. The caller supplies the timestep, context and conditioning tokens and owns the diffusion schedule and classifier-free guidance. The app reads the converted FP16 weights from the active model and supplies them to four Core AI functions in `Decoder.aimodel`. A single block function runs once per decoder layer. The adapted block accepts external Float32 LoRA factors on the self-attention and cross-attention Q, K, V and output projections.

The 2B graph uses 24 layers, 16 query heads and 8 key/value heads at 128 dimensions per head. The XL graph uses 32 layers, a 2,560-wide residual stream and 32 query heads with a 4,096-wide projection. Exact input lengths of 1–15,000 frames and 1–2,305 conditioning tokens are accepted. Odd frame counts receive one zero frame for patching, then the output is cropped. Long takes require substantially more memory for full self-attention.

The fixed mobile graphs include two additional SFT functions. `guidedPrepare` projects the prompt and the learned null token. `guidedBlock` stacks matching rows from the conditional and unconditional branches for each self-attention projection and feed-forward matrix multiply. Each branch attends to its own sequence. Every unconditional cross-attention value is identical, so the weighted sum equals the projected null value for every query. The sampler applies adaptive prompt guidance to the two velocity predictions at each of the 60 SFT steps.

For a complete installable pack and pinned environment, follow the [pack build instructions](../README.md).

## Verify a small adapted decoder

From the repository root, use the Python environment from the pack guide and Xcode 27 or later on Apple silicon. Choose an empty temporary directory for the generated files.

```sh
checkdir=$(mktemp -d)
python tools/coreai/dit/export.py "$checkdir/package" --tiny
python tools/coreai/dit/verify.py "$checkdir/fixture" --adapter --frames 9 --tokens 3
CANTIS_TEST_TINY_DECODER_PACKAGE="$checkdir/package" \
CANTIS_TEST_TINY_DECODER_FIXTURE="$checkdir/fixture" \
swift test --filter testCoreAIVelocityMatchesIndependentMLXDecoderWithExternalAdapter
```

The XCTest loads the same base weights and factors into the independent MLX model and the Swift Core AI decoder. It compares every output value for a complete prediction, including the odd-length patch, grouped query attention, sliding and full attention, and output projection.

The standalone verifier compares Core AI to the exported operators evaluated in PyTorch. Add `--weights /path/to/dit_weights.safetensors` to the reference generator and omit `--tiny` from the exporter to test a real 2B checkpoint. To test XL geometry, pass `--xl` to both Python tools.

```sh
swiftc -O -target arm64-apple-macos27 -parse-as-library \
  Cantis/Inference/CoreAI/SafetensorsReader.swift \
  Cantis/Inference/CoreAI/CoreAIDecoder.swift \
  tools/coreai/dit/VerifyDecoder.swift -o "$checkdir/verify"
"$checkdir/verify" "$checkdir/package" "$checkdir/fixture/tiny.safetensors" \
  "$checkdir/fixture/fixture.json" "$checkdir/fixture/adapter.safetensors"
```

## Verify the mobile SFT guidance branches

To check both branches against the ordinary PyTorch decoder, generate one conditional and one repeated-token fixture. Use 375 frames with the 15-second package or 750 frames with the 30-second package. The standalone verifier accepts either compute preference.

```sh
weights="/path/to/dit/dit_weights.safetensors"
python tools/coreai/dit/verify.py "$checkdir/conditional" --weights "$weights" --frames 375 --tokens 64
python tools/coreai/dit/verify.py "$checkdir/unconditional" --weights "$weights" --frames 375 --tokens 64 --repeat-condition
"$checkdir/verify" CantisMobile/Decoders/15s "$weights" "$checkdir/conditional/fixture.json" --paired "$checkdir/unconditional/fixture.json" gpu
```

## iPhone 17 render measurements

Cantis uses the grouped projections and reads all 24 layers' FP16 weights from the mapped SFT checkpoint. The grouped graph reduced mean render time by 6.6% for 15 seconds and 4.8% for 30 seconds in the paired comparison below.

Measurements were taken on December 4, 2026 on a physical iPhone 17 (A19, 8 GB) running iOS 27.2.1 (24B156). Each Release render started in a fresh process with the prompt “A warm plucked bass”, seed 44, 60 steps and guidance 15. Elapsed time covers prompt encoding through the completed stereo WAV. Each cell gives mean elapsed time, highest kernel-reported process footprint in decimal GB, and run count.

| Decoder configuration | 15-second clip | 30-second clip |
| --- | --- | --- |
| Separate projections, mapped weights | 188.36 s · 1.876 GB · 2 runs | 268.24 s · 1.944 GB · 2 runs |
| **Grouped projections, mapped weights** | **176.00 s · 1.854 GB · 2 runs** | **255.46 s · 1.854 GB · 2 runs** |
| Grouped projections, three layers cached in shared Metal buffers | 175.11 s · 2.234 GB · 1 run | 269.66 s · 2.257 GB · 1 run |
| Grouped projections, first layer’s feed-forward weights embedded | 240.68 s · 2.064 GB · 1 run | Untested |

Instruments found file-backed page-ins overlapping 7.37 of 14.60 seconds of profiled transformer work at the 15-second shape. About 61% of the matched page-ins involved the three feed-forward matrices. A separate 6.27-second Metal trace attributed 169 GPU compute intervals to Cantis. Its single Neural Engine interval was system-wide and had no process attribution.

In an isolated first-layer test, embedding those matrices reduced median GPU-preferred layer time from 49.61 to 42.50 ms at the 15-second shape and from 79.29 to 70.52 ms at the 30-second shape. Process peaks fell from 0.550 to 0.404 GB and from 0.579 to 0.438 GB, respectively. Each arm included 24 warm calls. Both guidance outputs matched byte-for-byte.

The full 15-second embedded run used that layer on all 60 steps and produced identical PCM to the mapped render. It took 64.68 seconds longer than the mapped mean and used 0.210 GB more peak memory. The mapped comparison runs reported serious thermal state during denoising. The embedded run began nominal and ended fair. The different thermal conditions and single embedded render limit conclusions about the cause of the slowdown.
