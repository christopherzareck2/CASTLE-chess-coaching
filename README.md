# CASTLE: Concept-Adaptive Skill-Tuned Language Explanations for Chess Coaching

CASTLE is a final project for MIT 16.460 Algorithmic Human-Robot Interaction. It studies a post-game chess coaching pipeline that analyzes a player's games, estimates concept-level weaknesses, selects teachable mistakes, and optionally generates skill-conditioned natural-language explanations.

The project focuses on a Bayesian player model over five chess concepts:

- `king_safety`
- `tactical`
- `piece_activity`
- `pawn_structure`
- `development`

## Pipeline

```text
Lichess PGN
  -> Stockfish move analysis
  -> rule-based concept classifier
  -> Bayesian concept-level player model
  -> weakness-aware teaching-moment selection
  -> optional skill-conditioned LLM explanation
```

The current default teaching score uses posterior weakness:

```text
weakness_score = 1 - posterior_proficiency
teaching_score = weakness_score[concept] * log(1 + centipawn_loss)
```

The original uncertainty-weighted score is preserved in the code as `priority_v1` for ablation and comparison.

## Repository Structure

- `src/analysis/` - Stockfish analysis and rule-based concept classification.
- `src/model/` - Bayesian Beta-Binomial player model.
- `src/coaching/` - teaching-moment selection and optional LLM explanation generation.
- `src/evaluation/` - reusable helpers for Experiment 1 and Experiment 2.
- `src/utils/` - PGN parsing, Lichess fetching, and player profile utilities.
- `notebooks/02_pipeline.ipynb` - standard end-to-end demo.
- `notebooks/03_experiment_player_model_accuracy.ipynb` - Experiment 1: held-out weak-concept prediction.
- `notebooks/04_experiment_selection_quality.ipynb` - Experiment 2: teaching-moment selection quality.
- `tests/` - lightweight unit tests that avoid live Lichess and Stockfish dependencies where possible.
- `config/settings.yaml` - local Stockfish path and analysis settings.
- `results/` - saved experiment outputs used for reporting.

## Setup

Python 3.10+ is recommended.

```bash
git clone <repo-url>
cd 16.460-Zareck
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you use conda or another environment manager, install the same dependencies from `requirements.txt`.

The core modeling and experiment notebooks do not require LLM API keys. The `anthropic` and `openai` packages are included because the optional explanation module supports those providers.

## Stockfish

CASTLE requires a local Stockfish binary for engine analysis. Install Stockfish using your package manager or from the official site:

- macOS Homebrew: `brew install stockfish`
- Official builds: <https://stockfishchess.org/download/>

The repository includes `config/settings.yaml` and a safe reference file at `config/settings.example.yaml`. If you need to reset local settings:

```bash
cp config/settings.example.yaml config/settings.yaml
```

Then update the Stockfish path if needed:

```yaml
stockfish:
  path: "/path/to/stockfish"
```

If Stockfish is on your `PATH`, `path: "stockfish"` is sufficient. Otherwise use an absolute path such as `/opt/homebrew/bin/stockfish`.

## Lichess Data

The notebooks fetch public games through the Lichess public games API. No Lichess API token is required for the current experiments. Network access and public game availability can affect reproducibility.

## Optional LLM Explanations

The modeling and evaluation experiments do not require an LLM key. Explanation generation is optional and uses environment variables:

```bash
export ANTHROPIC_API_KEY=...
# or
export OPENAI_API_KEY=...
```

The provider/model are configured in `config/settings.yaml`. API keys should be stored in environment variables, not in config files. If no key is set, skip explanation-generation cells or run the demo with explanations disabled.

## Running the Demo

Open and run:

```text
notebooks/02_pipeline.ipynb
```

The demo fetches games, analyzes them, builds a player profile, selects teaching moments, and optionally generates explanations.

## Running Experiments

Experiment 1 evaluates whether the Bayesian model predicts recurring weak concepts in held-out games:

```text
notebooks/03_experiment_player_model_accuracy.ipynb
```

Experiment 2 evaluates whether weakness-aware teaching selection targets learned weaknesses better than a top-centipawn-loss baseline:

```text
notebooks/04_experiment_selection_quality.ipynb
```

Both notebooks save outputs under `results/`.



This starts a local browser UI. It is not required for reproducing the experiments.

## Tests

```bash
pytest tests/ -q
```

The test suite covers core pure logic, pipeline provenance, scoring behavior, and evaluation helper functions. It is designed to avoid expensive live engine/API work.

## Current Findings

On the small evaluation set used for the final project:

- Experiment 1 found that posterior weakness (`1 - proficiency`) predicted the held-out dominant weak concept well.
- The original uncertainty-weighted `priority_v1` score over-prioritized under-observed concepts, so CASTLE now separates predictive weakness from exploration priority.
- In the saved Experiment 2 run, weakness-aware selection matched the engine baseline on the current dataset, suggesting the held-out target games' largest mistakes already aligned with learned weaknesses.

These are small-scale project findings, not claims from a large user study.

## Known Limitations

- Small number of players and games.
- Public Lichess samples may change over time.
- Stockfish depth and local engine version affect centipawn-loss estimates.
- The concept classifier is rule-based and intentionally heuristic.
- The player model currently updates primarily from classified errors.
- No formal human-subject evaluation of explanation quality was conducted.
- LLM outputs, when enabled, may vary by provider/model.

## Acknowledgments

CASTLE uses Stockfish, python-chess, Lichess public game data, NumPy, pandas, matplotlib, and optional Anthropic/OpenAI APIs. This project was developed as a solo final project for MIT 16.460.
