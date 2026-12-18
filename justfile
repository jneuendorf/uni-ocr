# Pass recipe arguments as "$@", so quoted globs like --pages 'p*' reach Python unexpanded
set positional-arguments
# Local settings from a git-ignored .env, e.g. HF_HUB_CACHE (see docs/pilot.md, Disk space)
set dotenv-load

# List recipes
default:
    @just --list

# Format code and sort imports
format:
    uv run ruff format pilot pipeline
    uv run ruff check --select I --fix pilot pipeline

# Lint (ruff), typecheck (ty), and keep the sample course valid
check:
    uv run ruff format --check pilot pipeline
    uv run ruff check pilot pipeline
    uv run ty check pilot pipeline
    uv run python -m pipeline.course check _throwaway

# Typecheck only
typecheck:
    uv run ty check pilot pipeline

# Self-tests: scorer, orientation and blank-page detection, course.toml check, OTSL and HTML tables, DocLang fallback, draft suggestion, threshold calibration
test:
    uv run python -m pilot.eval --selftest
    uv run python -m pipeline.pages --selftest
    uv run python -m pipeline.course --selftest
    uv run python -m pilot.run --selftest
    uv run python -m pilot.doclang
    uv run python -m pilot.truth --selftest
    uv run python -m pilot.texteller --selftest
    uv run python -m pilot.quirks --selftest
    uv run python -m pilot.calibrate --selftest

# Smoke test: hardware, packages, GPU, Apple Vision, models, disk, course.toml files ("all systems green?")
doctor *args:
    uv run python -m pilot.doctor "$@"

# Run one pilot model over all inputs, e.g. `just run qwen3-vl-4b --force` (runs doctor first)
run model *args:
    uv run python -m pilot.doctor "$@"
    uv run {{ if model == "granite-docling" { "--group doclang" } else { "" } }} python -m pilot.run "$@"

# Re-read a layout run's formula blocks with TexTeller, e.g. `just texteller paddleocr-vl+layout`
texteller run *args:
    uv run --group texteller python -m pilot.texteller "$@"

# Ground truth: each page's image next to all reader outputs, best draft first (pilot/cache/compare.html)
truth-compare *args:
    uv run python -m pilot.truth compare "$@"

# Ground truth: copy the suggested draft for every page without truth; `--pick PAGE=READER` overrides one
truth-draft *args:
    uv run python -m pilot.truth draft "$@"

# Score all runs against the ground truth (`just eval -v` for per-page rows)
eval *args:
    uv run python -m pilot.eval "$@"

# Accept thresholds per block kind from a layout run's blocks, e.g. `just calibrate paddleocr-vl+layout --with glm-ocr+layout`
calibrate *args:
    uv run python -m pilot.calibrate "$@"

# Rebuild the synthetic test inputs from their Typst sources
synthetic:
    pilot/synthetic/build.sh

# Add a course's new scans to its course.toml with the default category, e.g. `just prepare 2014ws-analysis-1`
prepare course:
    uv run python -m pipeline.course prepare {{course}}

# Remove derived files: model outputs and the cache (asks first). Models stay, see clean-models.
clean: clean-runs clean-cache clean-py

# Remove all model outputs in pilot/runs (ground truth in pilot/truth is never touched)
[confirm("Delete all model outputs in pilot/runs? [y/N]")]
clean-runs:
    rm -rf pilot/runs

# Remove the cache: upright pages, PDF pages, dpi variants, layout boxes and crops (rebuilt on the next run)
clean-cache:
    rm -rf pilot/cache

# Remove Python and tool caches
clean-py:
    find pilot pipeline -name __pycache__ -type d -prune -exec rm -rf {} +
    rm -rf .ruff_cache

# Pick which of this project's models to delete from the Hugging Face cache (shows required/optional)
clean-models *args:
    uv run python -m pilot.clean_models "$@"
