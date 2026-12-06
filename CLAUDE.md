# CLAUDE.md

@SPEC.md
@AGENTS.md

## Notes for Claude Code

- **Running the app to check a change:** build with `swift build` and launch `.build/debug/Cantis` with `CFFIXED_USER_HOME` pointing at a throwaway folder. Never read or write the real `~/Library/Application Support/Cantis` or the app's container: that's someone's music library. For a real render, use a Debug build with `--ui-render-check --ui-demo-autorender`, with the models copied into the isolated home first. It picks Detailed unless the home's defaults already set `settings.ditVariant`: set it to `turbo` to measure Fast. Size the window with `--ui-demo-window-width` / `--ui-demo-window-height`.
- **Judge UI by looking at it.** Take screenshots at a realistic size and check motion as well as layout. Design and motion quality outrank closing a test gap.
- **Measure memory** with `footprint -p <pid>`, polled through a 15-second Fast take. Report the peak and the phase it happened in.
- **Keep the disk clean:** one derived-data folder per platform, put scratch in the session scratchpad, and delete isolated homes and build products when done.
- **Python:** `uv run --with …` or `uvx`; Hugging Face CLI as `uvx --from huggingface_hub hf`.
- **Before pushing:** run `tools/check.sh` when Swift changed (skip it for docs-only changes) and `gitleaks git` over the new commits.
