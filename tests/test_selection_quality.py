"""Pure-logic tests for Experiment 2 selection-quality helpers."""

from __future__ import annotations

from src.evaluation.selection_quality import (
    aggregate_player_results,
    evaluate_from_classified_games,
    evaluate_target_game_selection,
    score_selection,
    select_castle_moments,
    select_engine_baseline_moments,
)


def _move(concept: str, cp_loss: int, *, is_error: bool = True) -> dict:
    return {
        "is_error": is_error,
        "concept": concept,
        "cp_loss": cp_loss,
        "move_number": cp_loss,
        "move": "e2e4",
        "best_move": "d2d4",
    }


def _game(game_index: int, concepts: list[str]) -> dict:
    return {
        "game_index": game_index,
        "white": "alice",
        "black": "bob",
        "classified_moves": [_move(concept, 100 + i) for i, concept in enumerate(concepts)],
    }


def test_castle_selection_uses_weakness_not_just_cp_loss() -> None:
    moves = [
        _move("pawn_structure", 500),
        _move("tactical", 100),
        _move("king_safety", 90),
    ]
    weakness_scores = {
        "king_safety": 0.4,
        "tactical": 0.95,
        "piece_activity": 0.2,
        "pawn_structure": 0.1,
        "development": 0.3,
    }

    castle = select_castle_moments(moves, weakness_scores, max_moments=1)
    engine = select_engine_baseline_moments(moves, max_moments=1)

    assert castle[0]["concept"] == "tactical"
    assert engine[0]["concept"] == "pawn_structure"


def test_score_selection_measures_weakness_coverage() -> None:
    selected = [_move("tactical", 100), _move("king_safety", 80)]
    weakness_scores = {
        "king_safety": 0.7,
        "tactical": 0.9,
        "piece_activity": 0.2,
        "pawn_structure": 0.1,
        "development": 0.3,
    }

    metrics = score_selection(selected, weakness_scores, ["tactical", "king_safety"])

    assert metrics["top1_weakness_covered"] is True
    assert metrics["top2_weakness_coverage_count"] == 2
    assert metrics["mean_selected_weakness_score"] == 0.8


def test_evaluate_target_game_selection_compares_castle_and_engine() -> None:
    game = {
        "game_index": 7,
        "white": "alice",
        "black": "bob",
        "classified_moves": [
            _move("pawn_structure", 500),
            _move("tactical", 100),
            _move("unknown", 900),
        ],
    }
    weakness_scores = {
        "king_safety": 0.4,
        "tactical": 0.95,
        "piece_activity": 0.2,
        "pawn_structure": 0.1,
        "development": 0.3,
    }

    result = evaluate_target_game_selection(
        game,
        weakness_scores,
        max_moments=1,
        top_weaknesses=["tactical", "king_safety"],
    )

    assert result["target_game_index"] == 7
    assert result["castle_selected_concepts"] == ["tactical"]
    assert result["engine_selected_concepts"] == ["pawn_structure"]
    assert result["castle_top1_weakness_covered"] is True
    assert result["engine_top1_weakness_covered"] is False


def test_evaluate_from_classified_games_returns_player_level_metrics() -> None:
    games = []
    for i in range(10):
        games.append(_game(i, ["tactical", "tactical", "king_safety"]))
    for i in range(10, 15):
        games.append(
            {
                "game_index": i,
                "white": "alice",
                "black": "bob",
                "classified_moves": [
                    _move("pawn_structure", 500),
                    _move("tactical", 100),
                    _move("king_safety", 90),
                ],
            }
        )

    result = evaluate_from_classified_games(
        "alice",
        games,
        train_games=10,
        test_games=5,
        max_moments=1,
        reverse_game_order=False,
    )

    assert result["status"] == "ok"
    assert result["target_games_evaluated"] == 5
    assert result["top_weaknesses"][0] == "tactical"
    assert result["castle_top1_coverage_rate"] == 1.0
    assert result["engine_top1_coverage_rate"] == 0.0


def test_aggregate_player_results_handles_skips() -> None:
    summary = aggregate_player_results(
        [
            {
                "status": "ok",
                "castle_top1_coverage_rate": 1.0,
                "engine_top1_coverage_rate": 0.0,
                "castle_mean_top2_coverage": 1.0,
                "engine_mean_top2_coverage": 0.5,
                "castle_mean_selected_weakness_score": 0.9,
                "engine_mean_selected_weakness_score": 0.2,
                "castle_mean_cp_loss": 100,
                "engine_mean_cp_loss": 500,
            },
            {"status": "skipped", "skip_reason": "no data"},
        ]
    )

    assert summary["evaluable_players"] == 1
    assert summary["skipped_players"] == 1
    assert summary["castle_top1_coverage_rate"] == 1.0
    assert summary["engine_top1_coverage_rate"] == 0.0
