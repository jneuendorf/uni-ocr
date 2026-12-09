# List recipes
default:
    @just --list

# Format code and sort imports
format:
    uv run ruff format pilot
    uv run ruff check --select I --fix pilot

# Lint (ruff) and typecheck (ty)
check:
    uv run ruff format --check pilot
    uv run ruff check pilot
    uv run ty check pilot

# Typecheck only
typecheck:
    uv run ty check pilot

# Self-tests of the scorer and the orientation detection
test:
    uv run pilot/eval.py --selftest
    uv run pilot/run.py --selftest

# Smoke test: hardware, packages, GPU, Apple Vision, models, disk ("all systems green?")
doctor:
    uv run python -m pilot.doctor

# Run one pilot model over all inputs, e.g. `just run qwen3-vl-4b --force` (runs doctor first)
run model *args: doctor
    uv run pilot/run.py {{model}} {{args}}

# Score all runs against the ground truth (`just eval -v` for per-page rows)
eval *args:
    uv run pilot/eval.py {{args}}

# Rebuild the synthetic test inputs from their Typst sources
synthetic:
    pilot/synthetic/build.sh
