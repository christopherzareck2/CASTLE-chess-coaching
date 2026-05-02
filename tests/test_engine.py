"""Smoke tests for :class:`analysis.engine.EngineAnalyzer`."""

from __future__ import annotations

import os
from pathlib import Path

import chess
import pytest
import yaml

from analysis.engine import EngineAnalyzer
from utils.pgn import get_player_color, load_pgn_from_string

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "settings.yaml"

# Short game fragment for offline testing (no network).
SAMPLE_PGN = """[Event "SmokeTest"]
[White "TestWhite"]
[Black "TestBlack"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 *
"""


def _load_config() -> dict:
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_load_config_exists() -> None:
    assert CONFIG_PATH.is_file()


def test_load_pgn_from_string() -> None:
    games = load_pgn_from_string(SAMPLE_PGN)
    assert len(games) == 1
    assert games[0].headers["White"] == "TestWhite"


@pytest.mark.skipif(
    not os.path.isfile(_load_config().get("stockfish", {}).get("path", "")),
    reason="Stockfish binary not found at config path",
)
def test_analyze_starting_position() -> None:
    cfg = _load_config()
    board = chess.Board()
    with EngineAnalyzer(cfg) as eng:
        info = eng.analyze_position(board)
    assert "score_cp" in info
    assert "best_move" in info
    assert info["best_move"] is not None


@pytest.mark.skipif(
    not os.path.isfile(_load_config().get("stockfish", {}).get("path", "")),
    reason="Stockfish binary not found at config path",
)
def test_analyze_game_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    """Analyze sample PGN; print errors for manual inspection."""
    cfg = _load_config()
    games = load_pgn_from_string(SAMPLE_PGN)
    game = games[0]
    username = "TestWhite"
    color = get_player_color(game, username)

    with EngineAnalyzer(cfg) as eng:
        rows = eng.analyze_game(game, color)

    errors = [r for r in rows if r["is_error"] or r["is_blunder"]]
    print(f"Analyzed {len(rows)} player moves; {len(errors)} flagged as error/blunder")
    for r in rows:
        print(
            r["move_number"],
            r["move"],
            "cp_loss",
            r["cp_loss"],
            "error",
            r["is_error"],
            "blunder",
            r["is_blunder"],
        )
    captured = capsys.readouterr()
    assert "cp_loss" in captured.out
    assert len(rows) >= 1
