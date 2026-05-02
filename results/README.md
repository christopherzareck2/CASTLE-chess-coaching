# Results

This directory contains saved outputs from the final-project experiment notebooks.

- `experiment_1_player_model_accuracy.csv` - per-player results from `notebooks/03_experiment_player_model_accuracy.ipynb`.
- `experiment_1_player_model_accuracy_summary.json` - aggregate Experiment 1 metrics.
- `experiment_2_selection_quality.csv` - per-player results from `notebooks/04_experiment_selection_quality.ipynb`.
- `experiment_2_selection_quality_summary.json` - aggregate Experiment 2 metrics.
- `experiment_2_selection_quality_targets.json` - per-target-game moment selections for Experiment 2.

These files are safe to regenerate by rerunning the corresponding notebooks, but
doing so will call the Lichess API and Stockfish and may produce slightly
different outputs if public games, engine versions, or analysis settings change.
