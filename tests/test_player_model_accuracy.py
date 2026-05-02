"""Tests for Experiment 1 player-model accuracy helpers and scoring."""

from __future__ import annotations

import math

import pytest

from src.coaching.selection import select_teaching_moments
from src.evaluation.player_model_accuracy import (
    aggregate_results,
    compute_prediction_metrics,
    count_concept_errors,
    evaluate_from_classified_games,
    rank_concepts,
    split_games,
)
from src.model.player import PlayerModel


def _move(concept: str | None, *, is_error: bool = True, cp_loss: int = 100) -> dict:
    return {
        "is_error": is_error,
        "concept": concept,
        "cp_loss": cp_loss,
        "move_number": 1,
        "move": "e2e4",
        "best_move": "d2d4",
        "board_fen": "start",
    }


def _game(name: str, concepts: list[str | None]) -> dict:
    return {
        "game_id": name,
        "classified_moves": [_move(concept) for concept in concepts],
    }


def test_weakness_scores_are_one_minus_proficiency() -> None:
    model = PlayerModel(player_rating=1500)
    model.update("tactical", correct=False)
    model.update("development", correct=True)

    proficiency = model.get_proficiency()
    weakness = model.get_weakness_scores()

    for concept, prof in proficiency.items():
        assert weakness[concept] == pytest.approx(1.0 - prof)


def test_priority_v1_formula_is_preserved() -> None:
    model = PlayerModel(player_rating=1500)
    model.update("tactical", correct=False)

    scores = model.get_priority_scores()
    alpha, beta = model.alpha_beta["tactical"]
    prof = alpha / (alpha + beta)
    variance = (alpha * beta) / (((alpha + beta) ** 2) * (alpha + beta + 1.0))
    expected = (1.0 - prof) * math.sqrt(variance) * (1.0 / math.sqrt(alpha + beta))

    assert scores["tactical"] == pytest.approx(expected)


def test_split_games_reverses_recent_first_order_for_temporal_holdout() -> None:
    games = [_game(f"g{i}", ["tactical"]) for i in range(15)]

    train, test = split_games(games, train_games=10, test_games=5, reverse_game_order=True)

    assert [g["game_id"] for g in train] == [f"g{i}" for i in range(14, 4, -1)]
    assert [g["game_id"] for g in test] == [f"g{i}" for i in range(4, -1, -1)]


def test_split_games_rejects_insufficient_games() -> None:
    with pytest.raises(ValueError):
        split_games([_game("g0", ["tactical"])], train_games=1, test_games=1)


def test_count_concept_errors_excludes_unknown_and_non_errors() -> None:
    games = [
        {
            "classified_moves": [
                _move("tactical"),
                _move("unknown"),
                _move(None),
                _move("development", is_error=False),
                _move("king_safety"),
            ]
        }
    ]

    assert count_concept_errors(games) == {"king_safety": 1, "tactical": 1}


def test_rank_concepts_uses_fixed_order_for_ties() -> None:
    values = {
        "development": 2,
        "king_safety": 2,
        "tactical": 2,
        "pawn_structure": 1,
    }

    assert rank_concepts(values)[:4] == [
        "king_safety",
        "tactical",
        "development",
        "pawn_structure",
    ]


def test_compute_prediction_metrics_top_1_top_2_and_rank() -> None:
    ranking = ["tactical", "development", "king_safety"]

    assert compute_prediction_metrics(ranking, "development") == {
        "top_1_match": False,
        "top_2_contains_heldout": True,
        "rank_of_heldout": 2,
    }


def test_selection_uses_provided_concept_scores() -> None:
    model = PlayerModel(player_rating=1500)
    classified = [
        _move("pawn_structure", cp_loss=200),
        _move("tactical", cp_loss=100),
    ]

    selected = select_teaching_moments(
        classified,
        model,
        max_moments=1,
        concept_scores={"pawn_structure": 0.1, "tactical": 1.0},
    )

    assert selected[0]["concept"] == "tactical"
    assert selected[0]["score_type"] == "custom"


def test_evaluate_from_classified_games_reports_priority_v1_and_weakness_metrics() -> None:
    games = []
    for i in range(10):
        games.append(_game(f"train-{i}", ["king_safety", "tactical", "tactical"]))
    for i in range(5):
        games.append(_game(f"test-{i}", ["tactical", "development"]))

    result = evaluate_from_classified_games(
        "alice",
        games,
        rating_used=1500,
        train_games=10,
        test_games=5,
        reverse_game_order=False,
    )

    assert result["status"] == "ok"
    assert result["heldout_top_1"] == "tactical"
    assert result["weakness_top_1"] == "tactical"
    assert result["weakness_top_1_match"] is True
    assert "priority_v1_scores" in result
    assert "weakness_scores" in result

    summary = aggregate_results([result])
    assert summary["weakness_top_1_accuracy"] == 1.0
    assert "priority_v1_top_1_accuracy" in summary


def test_evaluate_from_classified_games_handles_insufficient_heldout_errors() -> None:
    games = []
    for i in range(10):
        games.append(_game(f"train-{i}", ["tactical"]))
    for i in range(5):
        games.append(_game(f"test-{i}", ["unknown", None]))

    result = evaluate_from_classified_games(
        "alice",
        games,
        train_games=10,
        test_games=5,
        reverse_game_order=False,
    )

    assert result["status"] == "skipped"
    assert "insufficient held-out data" in result["skip_reason"]
    assert result["train_error_count"] == 10
    assert result["test_error_count"] == 0
