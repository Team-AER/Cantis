# Contributing to Cantis

Thanks for contributing.

## Ground Rules

- Be respectful and follow the [Code of Conduct](CODE_OF_CONDUCT.md).
- Prefer small pull requests with focused scope.
- Include tests for behavior changes where possible.
- Keep generated files and unrelated refactors out of feature PRs.

## Development Setup

1. Install the latest Xcode 27 with Swift 6.4 on macOS 27. Python 3.11+ is only needed if you intend to convert XL or custom weights via `tools/convert_weights.py`.
2. Clone the repository.
3. Build and run:
   ```bash
   swift run Cantis
   ```
   On first launch the in-app onboarding overlay downloads the active DiT variant's weights from HuggingFace into `~/Library/Application Support/Cantis/Models/`.
4. Run tests:
   ```bash
   tools/check.sh
   ```
   This is the slice CI runs on pull requests. It skips the MLX integration suites, which need local Metal: run those from Xcode when touching `Cantis/Inference/`.

You don't need the project's Apple Developer team. Builds without it run fully, except that iCloud sync of personal sounds reports it isn't available in this build ([building without the signing team](docs/DEVELOPMENT.md#without-the-projects-signing-team)).

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for the full development guide, troubleshooting, and project structure.

## Branch and Commit Conventions

- Branches: `feature/<short-name>`, `fix/<short-name>`, `docs/<short-name>`.
- Commits: imperative summary (`Add CFG twin-pass sampler`).
- Keep commits logically grouped.

## Pull Request Checklist

- [ ] Tests added/updated for changed behavior.
- [ ] `tools/check.sh` passes.
- [ ] If `Cantis/Inference/` was touched, MLX integration suites pass locally in Xcode against real weights.
- [ ] Docs updated for user-visible changes.
- [ ] No secrets, credentials, or personal paths are introduced.

## Coding Standards

- Follow Swift 6 concurrency patterns (`@Observable`, `actor`, `Sendable`, `async/await`).
- Use `AppLogger.shared` for logging (not `print()`).
- Constants go in `AppConstants` — avoid magic strings.
- No Combine — use Swift structured concurrency.
- See [AGENTS.md](AGENTS.md) for detailed coding conventions and patterns.

## Reporting Bugs and Requesting Features

Use GitHub Issues and include:

- Clear reproduction steps.
- Expected vs actual behavior.
- Environment details (macOS version, Swift version, chip model, RAM).
