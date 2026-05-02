"""Experiment 2 helpers for evaluating teaching-moment selection quality.

Experiment 2 compares CASTLE's weakness-aware selection against a naive engine
baseline that selects the largest centipawn-loss mistakes. The live wrapper uses
the same Lichess, Stockfish, concept-classification, and PlayerModel components
as the main pipeline, while the pure helpers operate on classified game dicts.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Sequence

from src.analysis.concepts import ConceptClassifier
from src.analysis.engine import EngineAnalyzer
from src.evaluation.player_model_accuracy import (
    CONCEPT_ORDER,
    count_concept_errors,
    ordered_games,
    rank_concepts,
    split_games,
)
from src.model.player import PlayerModel
from src.utils.pgn import fetch_lichess_games, get_player_color, get_player_rating

ProgressCallback = Callable[[str], None]


def error_moves(classified_moves: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return classified non-unknown error moves."""
    valid = set(CONCEPT_ORDER)
    return [
        dict(row)
        for row in classified_moves
        if bool(row.get("is_error")) and row.get("concept") in valid
    ]


def select_castle_moments(
    classified_moves: Sequence[dict[str, Any]],
    weakness_scores: dict[str, float],
    *,
    max_moments: int = 3,
) -> list[dict[str, Any]]:
    """Select moments by posterior weakness score times log centipawn loss.

    This mirrors the project selector's current default scoring while keeping the
    helper pure for Experiment 2 tests.
    """
    scored: list[dict[str, Any]] = []
    for row in error_moves(classified_moves):
        concept = str(row["concept"])
        cp_loss = float(row.get("cp_loss", 0) or 0)
        concept_score = float(weakness_scores.get(concept, 0.0))
        teaching_score = concept_score * math.log(1.0 + max(0.0, cp_loss))
        out = dict(row)
        out["concept_score"] = concept_score
        out["score_type"] = "weakness"
        out["teaching_score"] = float(teaching_score)
        scored.append(out)

    scored.sort(key=lambda row: float(row.get("teaching_score", 0.0)), reverse=True)
    return _deduplicate_then_fill(scored, max_moments=max_moments)


def select_engine_baseline_moments(
    classified_moves: Sequence[dict[str, Any]],
    *,
    max_moments: int = 3,
) -> list[dict[str, Any]]:
    """Naive baseline: select largest centipawn-loss classified mistakes."""
    scored: list[dict[str, Any]] = []
    for row in error_moves(classified_moves):
        out = dict(row)
        out["baseline_score"] = float(out.get("cp_loss", 0) or 0)
        out["score_type"] = "engine_cp_loss"
        scored.append(out)
    scored.sort(key=lambda row: float(row.get("baseline_score", 0.0)), reverse=True)
    return _deduplicate_then_fill(scored, max_moments=max_moments)


def score_selection(
    selected: Sequence[dict[str, Any]],
    weakness_scores: dict[str, float],
    top_weaknesses: Sequence[str],
) -> dict[str, Any]:
    """Compute pedagogical relevance metrics for one selected moment set."""
    selected_concepts = [
        str(row["concept"])
        for row in selected
        if isinstance(row.get("concept"), str) and row.get("concept") in CONCEPT_ORDER
    ]
    selected_set = set(selected_concepts)
    top_weaknesses = list(top_weaknesses)
    top1 = top_weaknesses[0] if top_weaknesses else None
    top2 = top_weaknesses[:2]
    top3 = top_weaknesses[:3]

    weakness_values = [float(weakness_scores.get(concept, 0.0)) for concept in selected_concepts]
    cp_losses = [float(row.get("cp_loss", 0) or 0) for row in selected]

    return {
        "selected_count": len(selected_concepts),
        "selected_concepts": selected_concepts,
        "unique_selected_concepts": sorted(selected_set, key=CONCEPT_ORDER.index),
        "top1_weakness_covered": bool(top1 is not None and top1 in selected_set),
        "top2_weakness_coverage_count": sum(1 for concept in top2 if concept in selected_set),
        "top3_weakness_coverage_count": sum(1 for concept in top3 if concept in selected_set),
        "mean_selected_weakness_score": (
            sum(weakness_values) / len(weakness_values) if weakness_values else 0.0
        ),
        "total_selected_weakness_score": sum(weakness_values),
        "mean_cp_loss": sum(cp_losses) / len(cp_losses) if cp_losses else 0.0,
        "total_cp_loss": sum(cp_losses),
    }


def evaluate_target_game_selection(
    target_game: dict[str, Any],
    weakness_scores: dict[str, float],
    *,
    max_moments: int = 3,
    top_weaknesses: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compare CASTLE and engine baseline selections for one target game."""
    moves = _classified_moves(target_game)
    top_weaknesses = list(top_weaknesses or rank_concepts(weakness_scores))
    castle = select_castle_moments(moves, weakness_scores, max_moments=max_moments)
    engine = select_engine_baseline_moments(moves, max_moments=max_moments)
    castle_metrics = score_selection(castle, weakness_scores, top_weaknesses)
    engine_metrics = score_selection(engine, weakness_scores, top_weaknesses)

    return {
        "target_game_index": target_game.get("game_index"),
        "target_game_label": _game_label(target_game),
        "target_error_count": len(error_moves(moves)),
        "top_weaknesses": list(top_weaknesses[:3]),
        "castle_selected_moments": _moment_summary(castle),
        "engine_selected_moments": _moment_summary(engine),
        "castle_selected_concepts": castle_metrics["selected_concepts"],
        "engine_selected_concepts": engine_metrics["selected_concepts"],
        "castle_top1_weakness_covered": castle_metrics["top1_weakness_covered"],
        "engine_top1_weakness_covered": engine_metrics["top1_weakness_covered"],
        "castle_top2_weakness_coverage_count": castle_metrics[
            "top2_weakness_coverage_count"
        ],
        "engine_top2_weakness_coverage_count": engine_metrics[
            "top2_weakness_coverage_count"
        ],
        "castle_mean_selected_weakness_score": castle_metrics[
            "mean_selected_weakness_score"
        ],
        "engine_mean_selected_weakness_score": engine_metrics[
            "mean_selected_weakness_score"
        ],
        "castle_total_selected_weakness_score": castle_metrics[
            "total_selected_weakness_score"
        ],
        "engine_total_selected_weakness_score": engine_metrics[
            "total_selected_weakness_score"
        ],
        "castle_mean_cp_loss": castle_metrics["mean_cp_loss"],
        "engine_mean_cp_loss": engine_metrics["mean_cp_loss"],
        "castle_total_cp_loss": castle_metrics["total_cp_loss"],
        "engine_total_cp_loss": engine_metrics["total_cp_loss"],
        "castle_beats_engine_on_top1_coverage": (
            castle_metrics["top1_weakness_covered"]
            and not engine_metrics["top1_weakness_covered"]
        ),
        "castle_beats_engine_on_mean_weakness": (
            castle_metrics["mean_selected_weakness_score"]
            > engine_metrics["mean_selected_weakness_score"]
        ),
    }


def evaluate_from_classified_games(
    player: str,
    classified_games: Sequence[dict[str, Any]],
    *,
    rating_used: int = 1500,
    rating_fallback_used: bool = False,
    train_games: int = 10,
    test_games: int = 5,
    target_test_games: int | None = None,
    max_moments: int = 3,
    reverse_game_order: bool = True,
) -> dict[str, Any]:
    """Evaluate teaching-moment selection quality from classified games."""
    required = train_games + test_games
    base = {
        "player": player,
        "rating_used": int(rating_used),
        "rating_fallback_used": bool(rating_fallback_used),
        "games_fetched": len(classified_games),
        "train_games": train_games,
        "test_games": test_games,
        "max_moments": max_moments,
    }
    if len(classified_games) < required:
        return {
            **base,
            "status": "skipped",
            "skip_reason": f"insufficient analyzed games: need {required}, got {len(classified_games)}",
        }

    train, test = split_games(
        classified_games,
        train_games=train_games,
        test_games=test_games,
        reverse_game_order=reverse_game_order,
    )
    training_error_counts = count_concept_errors(train)
    train_error_count = sum(training_error_counts.values())
    if train_error_count == 0:
        return {
            **base,
            "status": "skipped",
            "skip_reason": "insufficient training data: no non-unknown classified errors",
            "training_error_counts": training_error_counts,
            "train_error_count": train_error_count,
        }

    model = PlayerModel(player_rating=rating_used)
    for game in train:
        model.update_from_game(_classified_moves(game))

    weakness_scores = model.get_weakness_scores()
    top_weaknesses = rank_concepts(weakness_scores)
    target_games = test[: target_test_games or len(test)]
    target_rows = [
        evaluate_target_game_selection(
            game,
            weakness_scores,
            max_moments=max_moments,
            top_weaknesses=top_weaknesses,
        )
        for game in target_games
    ]
    evaluable_targets = [row for row in target_rows if int(row["target_error_count"]) > 0]
    if not evaluable_targets:
        return {
            **base,
            "status": "skipped",
            "skip_reason": "insufficient held-out data: no non-unknown target-game errors",
            "training_error_counts": training_error_counts,
            "train_error_count": train_error_count,
            "weakness_scores": weakness_scores,
            "top_weaknesses": top_weaknesses[:3],
            "target_game_results": target_rows,
        }

    aggregate = aggregate_target_results(evaluable_targets)
    return {
        **base,
        "status": "ok",
        "skip_reason": None,
        "train_error_count": train_error_count,
        "training_error_counts": training_error_counts,
        "weakness_scores": weakness_scores,
        "top_weaknesses": top_weaknesses[:3],
        "target_games_evaluated": len(evaluable_targets),
        "target_game_results": target_rows,
        **aggregate,
    }


def aggregate_target_results(target_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate target-game selection metrics for one player."""
    if not target_rows:
        return {
            "castle_top1_coverage_rate": None,
            "engine_top1_coverage_rate": None,
            "castle_mean_top2_coverage": None,
            "engine_mean_top2_coverage": None,
            "castle_mean_selected_weakness_score": None,
            "engine_mean_selected_weakness_score": None,
        }

    n = len(target_rows)

    def _mean(field: str) -> float:
        return sum(float(row.get(field, 0.0) or 0.0) for row in target_rows) / n

    return {
        "castle_top1_coverage_rate": _mean("castle_top1_weakness_covered"),
        "engine_top1_coverage_rate": _mean("engine_top1_weakness_covered"),
        "castle_mean_top2_coverage": _mean("castle_top2_weakness_coverage_count"),
        "engine_mean_top2_coverage": _mean("engine_top2_weakness_coverage_count"),
        "castle_mean_selected_weakness_score": _mean(
            "castle_mean_selected_weakness_score"
        ),
        "engine_mean_selected_weakness_score": _mean(
            "engine_mean_selected_weakness_score"
        ),
        "castle_mean_cp_loss": _mean("castle_mean_cp_loss"),
        "engine_mean_cp_loss": _mean("engine_mean_cp_loss"),
        "castle_beats_engine_top1_count": sum(
            1 for row in target_rows if row.get("castle_beats_engine_on_top1_coverage")
        ),
        "castle_beats_engine_mean_weakness_count": sum(
            1 for row in target_rows if row.get("castle_beats_engine_on_mean_weakness")
        ),
    }


def aggregate_player_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Experiment 2 metrics across players."""
    evaluable = [row for row in results if row.get("status") == "ok"]
    skipped = [row for row in results if row.get("status") != "ok"]
    skipped_reasons = Counter(str(row.get("skip_reason", "unknown")) for row in skipped)
    if not evaluable:
        return {
            "evaluable_players": 0,
            "skipped_players": len(skipped),
            "skipped_reasons": dict(skipped_reasons),
        }

    def _mean(field: str) -> float:
        vals = [float(row[field]) for row in evaluable if row.get(field) is not None]
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "evaluable_players": len(evaluable),
        "skipped_players": len(skipped),
        "skipped_reasons": dict(skipped_reasons),
        "castle_top1_coverage_rate": _mean("castle_top1_coverage_rate"),
        "engine_top1_coverage_rate": _mean("engine_top1_coverage_rate"),
        "castle_mean_top2_coverage": _mean("castle_mean_top2_coverage"),
        "engine_mean_top2_coverage": _mean("engine_mean_top2_coverage"),
        "castle_mean_selected_weakness_score": _mean(
            "castle_mean_selected_weakness_score"
        ),
        "engine_mean_selected_weakness_score": _mean(
            "engine_mean_selected_weakness_score"
        ),
        "castle_mean_cp_loss": _mean("castle_mean_cp_loss"),
        "engine_mean_cp_loss": _mean("engine_mean_cp_loss"),
    }


def evaluate_player_from_lichess(
    player: str,
    config: dict[str, Any],
    *,
    max_games: int = 15,
    train_games: int = 10,
    test_games: int = 5,
    target_test_games: int | None = None,
    max_moments: int = 3,
    reverse_game_order: bool = True,
    fallback_rating: int = 1500,
    perf_type: str | None = "blitz",
    progress: ProgressCallback | None = print,
) -> dict[str, Any]:
    """Fetch, analyze, classify, and evaluate one Lichess player."""
    required = train_games + test_games
    try:
        _emit(progress, f"Fetching up to {max_games} games for {player}...")
        games = fetch_lichess_games(player, max_games=max_games, perf_type=perf_type)
    except Exception as exc:
        return _skipped_live_result(
            player, fallback_rating, True, 0, train_games, test_games, str(exc)
        )

    if len(games) < required:
        return _skipped_live_result(
            player,
            fallback_rating,
            True,
            len(games),
            train_games,
            test_games,
            f"insufficient fetched games: need {required}, got {len(games)}",
        )

    classifier = ConceptClassifier()
    classified_games: list[dict[str, Any]] = []
    first_rating: int | None = None
    try:
        with EngineAnalyzer(config) as analyzer:
            for i, game in enumerate(games, start=1):
                try:
                    color = get_player_color(game, player)
                    rating = get_player_rating(game, player)
                    if first_rating is None and rating is not None:
                        first_rating = rating
                    white = game.headers.get("White", "?")
                    black = game.headers.get("Black", "?")
                    _emit(progress, f"  Game {i}/{len(games)}: {white} vs {black}")
                    analysis = analyzer.analyze_game(game, color)
                    classified = classifier.classify_game(analysis)
                    classified_games.append(
                        {
                            "game_index": i - 1,
                            "white": white,
                            "black": black,
                            "player_color": "white" if color else "black",
                            "player_rating": rating,
                            "result": game.headers.get("Result", "?"),
                            "event": game.headers.get("Event", "?"),
                            "date": game.headers.get("Date", "?"),
                            "utc_date": game.headers.get("UTCDate", "?"),
                            "utc_time": game.headers.get("UTCTime", "?"),
                            "classified_moves": classified,
                        }
                    )
                except Exception as exc:
                    _emit(progress, f"  Skipping game {i}: {exc}")
    except Exception as exc:
        return _skipped_live_result(
            player,
            fallback_rating,
            True,
            len(games),
            train_games,
            test_games,
            f"Stockfish analysis failed: {exc}",
        )

    rating_fallback_used = first_rating is None
    rating_used = int(first_rating if first_rating is not None else fallback_rating)
    result = evaluate_from_classified_games(
        player,
        classified_games,
        rating_used=rating_used,
        rating_fallback_used=rating_fallback_used,
        train_games=train_games,
        test_games=test_games,
        target_test_games=target_test_games,
        max_moments=max_moments,
        reverse_game_order=reverse_game_order,
    )
    result["games_fetched"] = len(games)
    result["games_analyzed"] = len(classified_games)
    return result


def _deduplicate_then_fill(
    scored: Sequence[dict[str, Any]], *, max_moments: int
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for row in scored:
        if len(selected) >= int(max_moments):
            break
        concept = str(row["concept"])
        if concept in used:
            continue
        used.add(concept)
        selected.append(dict(row))

    if len(selected) < int(max_moments):
        for row in scored:
            if len(selected) >= int(max_moments):
                break
            if row in selected:
                continue
            selected.append(dict(row))

    for i, row in enumerate(selected, start=1):
        row["teaching_rank"] = i
    return selected


def _classified_moves(game: dict[str, Any]) -> list[dict[str, Any]]:
    moves = game.get("classified_moves", [])
    if isinstance(moves, list):
        return [row for row in moves if isinstance(row, dict)]
    return []


def _game_label(game: dict[str, Any]) -> str:
    white = game.get("white", "?")
    black = game.get("black", "?")
    return f"{white} vs {black}"


def _moment_summary(moments: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "teaching_rank": row.get("teaching_rank"),
            "move_number": row.get("move_number"),
            "move": row.get("move"),
            "best_move": row.get("best_move"),
            "concept": row.get("concept"),
            "cp_loss": row.get("cp_loss"),
            "concept_score": row.get("concept_score"),
            "teaching_score": row.get("teaching_score"),
            "baseline_score": row.get("baseline_score"),
        }
        for row in moments
    ]


def _skipped_live_result(
    player: str,
    rating_used: int,
    rating_fallback_used: bool,
    games_fetched: int,
    train_games: int,
    test_games: int,
    reason: str,
) -> dict[str, Any]:
    return {
        "player": player,
        "rating_used": int(rating_used),
        "rating_fallback_used": bool(rating_fallback_used),
        "games_fetched": int(games_fetched),
        "games_analyzed": 0,
        "train_games": int(train_games),
        "test_games": int(test_games),
        "status": "skipped",
        "skip_reason": reason,
    }


def _emit(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)
