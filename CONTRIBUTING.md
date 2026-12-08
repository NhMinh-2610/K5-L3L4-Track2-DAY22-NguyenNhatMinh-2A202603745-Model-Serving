# Repository Guidelines

## Project Structure & Module Organization
This Python 3.11+ lab measures Qwen3 model serving with llama.cpp. Runtime code uses only the standard library.

- `servekit/`: KV calculations, streaming client, load generation, server lifecycle, prompts, and SVG plotting.
- `steps/`: four numbered experiment scripts; `_common.py` handles shared paths and result metadata.
- `data/configs/` and `data/logix/`: model configurations and synthetic Vietnamese evaluation data.
- `tests/`: pytest tests for measurement helpers and deliverable verification.
- `results/` and `submission/`: measured JSON/SVG outputs, gate thresholds, and the report.
- `reference/`: instructor measurements and an example report; keep separate from your results.
- `guide/_src/`: editable guide fragments; `guide/index.html` is generated. `assets/` holds README illustrations.

## Build, Test, and Development Commands
Run commands from the repository root:

- `python -m pip install -r requirements.txt`: install pytest, the only listed dependency.
- `python -m pytest -q tests`: run tests without models or llama.cpp.
- `python steps/1_kv.py`: calculate KV memory for bundled configurations without a model.
- `python tools/get_models.py --tier 16gb`: download the main Qwen3-8B models; use `8gb` for smaller hardware.
- `python steps/2_prompt_order.py --model models/Qwen3-8B-Q4_K_M.gguf`: run the prompt-cache experiment.
- `python guide/_src/build.py`: rebuild the offline HTML guide after editing its fragments.
- `python verify.py`: check completed deliverables and report consistency; unfinished submissions intentionally fail.

## Coding Style & Naming Conventions
Use four-space indentation, `snake_case` functions/modules, and `PascalCase` classes. Follow existing type hints, module docstrings, and `pathlib.Path` usage. Keep runtime dependencies in the standard library. Preserve UTF-8 Vietnamese text and unit-bearing result keys such as `ttft_s` and `bytes_per_token_f16`. No formatter or linter configuration is committed.

## Testing Guidelines
Name tests `tests/test_*.py` and functions `test_*`. Cover changed calculations, parsing, streaming behavior, and verifier rules with deterministic fixtures or fake servers. Model downloads should remain unnecessary for unit tests. No numerical coverage threshold is configured.

## Commit & Pull Request Guidelines
Existing history includes `Initial commit` and `LAB 22: serve a model by measurement (#1)`; no strict convention is established. Use short, descriptive subjects. PRs should explain the change, list validation commands and outcomes, and link relevant issues. Include screenshots for guide changes and measurement evidence for benchmark changes.

## Measurement & Configuration
Set `LLAMA_BIN_DIR` for llama.cpp binaries and optionally `N22_MODELS` for model storage. Define `submission/gate.json` thresholds before measuring. Keep report claims consistent with `results/*.json`; disclose skipped experiments. Never commit model weights, KLD files, server logs, or personal absolute paths.
