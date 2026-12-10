# uni-ocr

Local pipeline that turns handwritten and printed German math/CS course notes into searchable Typst.
Design and decisions: [docs/README.md](docs/README.md). Pilot harness: [docs/pilot.md](docs/pilot.md).
Runs on an Apple Silicon Mac, at least 16 GB unified memory (24 GB recommended).

## Rules

- **Never commit or push unless explicitly asked for that change.** An earlier "commit" or "push" does not
  carry over to later work. The repo is public (github.com/jneuendorf/uni-ocr): real scans, transcriptions
  and model outputs stay out of git (see `.gitignore`).
- **Work is only done when `just check` (ruff + ty) and `just test` (self-tests) both pass.** Run `just format`
  first if `check` reports formatting.

## Commands

`just` lists all recipes: `doctor` (smoke test, runs before `just run`), `format`, `check`, `typecheck`,
`test`, `run <model>`, `eval`, `synthetic`, `prepare <course>` (adds new scans to `course.toml`), `clean` (runs + cache,
asks first), `clean-models`.
`courses/_throwaway/` is a sample course (skipped by the pipeline, validated by `just check`); real courses are git-ignored.
