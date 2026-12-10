#!/bin/sh
# The fast checks CI runs on every pull request. They need no model weights,
# GPU or network beyond SwiftPM's package fetch. Needs uv for the Python step.
#
#   tools/check.sh
#
# MLX integration and real-weight suites are skipped here: run them on Apple
# silicon as described in docs/DEVELOPMENT.md.
set -eu
cd "$(dirname "$0")/.."

skip='ACEStepDiTTests|ACEStepLMTests|FeasibilityProbeTests|Qwen3ConditioningTests|Qwen3RealWeightsTests|SoundLoRATrainerTests'

swift build --build-tests
swift test --skip-build --skip "$skip"
# 3.11 is the oldest Python the tools support.
uv run --no-project --python 3.11 python -m compileall -q modeling_acestep_v15_turbo.py tools
