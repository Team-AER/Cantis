# Flash Core AI programs

The app ships five weight-free Core AI assets and binding maps. They use the existing checkpoint pinned by `FlashCheckpoint`. The exporter reads the safetensors headers. It never needs to read the trained values. The graphics kernels are embedded in the programs.

Regenerate into an empty scratch directory on Apple silicon with Xcode 27 and the verified Flash directory available.

```sh
uv run --no-project --python 3.13 --with torch==2.12.1 --with coreai-core==1.0.0 \
  --with coreai-torch==0.4.4 --with safetensors==0.8.0 python tools/coreai/flash/export.py \
  "$CANTIS_FLASH_DIRECTORY" "$OUTPUT"
```

Copy the five `.aimodel` directories and five JSON maps into `Cantis/FlashPrograms` together. The maps pair Core AI arguments with safetensors keys relative to a layer or a model. The two output heads use disjoint slices of the tied 4-bit embedding table. The decoder produces stereo spectra. Swift performs the inverse STFT with Accelerate.

Run `CANTIS_FLASH_DIRECTORY="$CANTIS_FLASH_DIRECTORY" swift test --filter FlashTests` on Apple silicon. The real-weight checks cover cached predictions, diffusion, waveform samples and a complete vocal render. Follow the [mobile checks](../../../docs/DEVELOPMENT.md#mobile-flash-checks) on physical devices before release.
