# uni-ocr

Local pipeline that turns handwritten and printed German math/CS course notes into searchable Typst.
Design and decisions: [docs/README.md](docs/README.md). Pilot harness: [docs/pilot.md](docs/pilot.md).
Runs on an Apple Silicon Mac, at least 16 GB unified memory (24 GB recommended).

## Rules

- **Never commit or push unless explicitly asked for that change.** An earlier "commit" or "push" does not
  carry over to later work. The repo is public (github.com/jneuendorf/uni-ocr): real scans, transcriptions
  and model outputs stay out of git (see `.gitignore`).
- **No personal information in anything that can become public**: tracked files (docs, code comments, test
  data), commit messages, branch names, PR text. That means no names, email addresses, user names or home
  paths, no machine models or specs (state requirements instead, e.g. "at least 16 GB"), no storage locations
  of the scans, and no content of the real notes. Check the staged diff and the message before every commit.
- **One branch per development phase**, not per change: all work of the current phase goes on its branch
  (now `pilot`), so `main` never needs a force push. Commits stay one topic each. Start a new branch from
  `main` only for a new phase or when asked. Unpushed branch commits may be amended, squashed or rebased
  freely; `main` and anything pushed are rewritten only when asked. Merge into `main` (fast-forward, rebase the branch first if needed) and push only when asked.
- **Work is only done when `just check` (ruff + ty) and `just test` (self-tests) both pass.** Run `just format`
  first if `check` reports formatting.

## Commands

`just` lists all recipes: `doctor` (smoke test, runs before `just run`), `format`, `check`, `typecheck`,
`test`, `run <model>`, `texteller <run>`, `truth-draft`, `truth-compare`, `eval`, `synthetic`, `prepare <course>` (adds new scans to `course.toml`), `clean` (runs + cache,
asks first), `clean-models`.
`courses/_throwaway/` is a sample course (skipped by the pipeline, validated by `just check`); real courses are git-ignored.
