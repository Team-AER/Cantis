# Core AI adapter handoff probe

Run the probe on an Apple silicon Mac with the Core AI runtime, Python, NumPy and `coreai-core==1.0.0`. From the repository root run `python tools/coreai/adapter_probe/probe.py --full-width`.

The script creates a temporary model asset with one frozen linear weight. It loads the function once and invokes it with two different pairs of LoRA factors. Zero gain restores the initial output bit for bit. Each invocation is compared with a float64 NumPy calculation of `x @ (weight + gain * B @ A).T`. The runtime accepts strided NumPy inputs, with factors stored as `A[rank,input]` and `B[output,rank]`. When reading a trainer adapter use `gain = strength * alpha / rank`.

The small case uses a nonsquare projection with 13 inputs, 9 outputs and rank 3. The optional full-width cases use 2,048 inputs, 1,024 outputs and rank 8, matching one ACE-Step 2B decoder key or value projection. They use synthetic weights and seven input frames. On the tested M4 Pro the maximum absolute error against the merged reference was below 0.00001 for float32 input and 0.002 for float16 input. The float16 graph explicitly accumulates in float32 and casts its result back to float16. Direct half-precision accumulation exceeded 0.05 absolute error on this fixture.

The full-width float16 base tensor occupies 4 MiB and its two factors occupy 48 KiB. The JSON output reports tensor sizes, serialized asset size, and the macOS process high-water RSS through each case. RSS includes the runtime, compiler and NumPy reference calculation. These tests establish the factor handoff for one projection. Full-decoder execution, audio quality and training require separate validation.

Apple documents the model authoring and runtime interfaces in the [Core AI Python tutorials](https://github.com/apple/coreai-torch/tree/main/docs/coreai-core/tutorials). The upstream [decoder LoRA configuration](https://github.com/ace-step/ACE-Step-1.5/blob/ca1e85fe9430179831e6bc6be790c332190a3866/acestep/training/configs.py#L22-L28) identifies the attention projection targets.
