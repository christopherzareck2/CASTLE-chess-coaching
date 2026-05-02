"""Experiment 1 helpers for evaluating player model concept prediction.

This module preserves the original uncertainty-weighted CASTLE priority score as
``priority_v1`` and adds posterior weakness, ``1 - proficiency``, as the default
predictive score for recurring weaknesses.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Sequence

from src.analysis.concepts import ConceptClassifier
from src.analysis.engine import EngineAnalyzer
from src.model.player import PlayerModel
from src.utils.pgn import fetch_lichess_games, get_player_color, get_player_rating

CONCEPT_ORDER = [
    "king_safety",
    "tactical",
    "piece_activity",
    "pawn_structure",
    "development",
]

ProgressCallback = Callable[[str], None]


def ordered_games(
    games: Sequence[dict[str, Any]], *, reverse_game_order: bool = True
) -> list[dict[str, Any]]:
    """Return games in the order used for train/test splitting."""
    out = list(games)
    if reverse_game_order:
        out.reverse()
    return out


def split_games(
    games: Sequence[dict[str, Any]],
    train_games: int = 10,
    test_games: int = 5,
    *,
    reverse_game_order: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split classified games into training and held-out subsets."""
    if train_games < 0 or test_games < 0:
        raise ValueError("train_games and test_games must be non-negative.")
    required = train_games + test_games
    if len(games) < required:
        raise ValueError(f"Need at least {required} games, got {len(games)}.")
    ordered = ordered_games(games, reverse_game_order=reverse_game_order)
    return ordered[:train_games], ordered[train_games:required]


def count_concept_errors(
    classified_games: Sequence[dict[str, Any]],
    *,
    concept_order: Sequence[str] = CONCEPT_ORDER,
) -> dict[str, int]:
    """Count non-unknown classified errors across games."""
    valid = set(concept_order)
    counts: Counter[str] = Counter()
    for game in classified_games:
        for row in _classified_moves(game):
            if not bool(row.get("is_error")):
                continue
            concept = row.get("concept")
            if concept in valid:
                counts[str(concept)] += 1
    return {concept: counts[concept] for concept in concept_order if counts[concept] > 0}


def rank_concepts(
    values: dict[str, float | int],
    *,
    concept_order: Sequence[str] = CONCEPT_ORDER,
) -> list[str]:
    """Rank concepts by descending value with deterministic fixed-order ties."""
    order_index = {concept: i for i, concept in enumerate(concept_order)}
    return sorted(
        concept_order,
        key=lambda concept: (-float(values.get(concept, 0.0)), order_index[concept]),
    )


def compute_prediction_metrics(
    predicted_ranking: Sequence[str], heldout_top_1: str | None
) -> dict[str, Any]:
    """Compute top-1, top-2, and rank metrics for one prediction ranking."""
    if heldout_top_1 is None:
        return {
            "top_1_match": False,
            "top_2_contains_heldout": False,
            "rank_of_heldout": None,
        }

    ranking = list(predicted_ranking)
    try:
        rank = ranking.index(heldout_top_1) + 1
    except ValueError:
        rank = None

    return {
        "top_1_match": bool(ranking[:1] == [heldout_top_1]),
        "top_2_contains_heldout": heldout_top_1 in ranking[:2],
        "rank_of_heldout": rank,
    }


def evaluate_from_classified_games(
    player: str,
    classified_games: Sequence[dict[str, Any]],
    *,
    rating_used: int = 1500,
    rating_fallback_used: bool = False,
    train_games: int = 10,
    test_games: int = 5,
    reverse_game_order: bool = True,
) -> dict[str, Any]:
    """Evaluate priority_v1, posterior weakness, and baselines."""
    required = train_games + test_games
    base = {
        "player": player,
        "rating_used": int(rating_used),
        "rating_fallback_used": bool(rating_fallback_used),
        "games_fetched": len(classified_games),
        "train_games": train_games,
        "test_games": test_games,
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
    heldout_error_counts = count_concept_errors(test)
    train_error_count = sum(training_error_counts.values())
    test_error_count = sum(heldout_error_counts.values())

    if train_error_count == 0:
        return {
            **base,
            "status": "skipped",
            "skip_reason": "insufficient training data: no non-unknown classified errors",
            "training_error_counts": training_error_counts,
            "heldout_error_counts": heldout_error_counts,
            "train_error_count": train_error_count,
            "test_error_count": test_error_count,
        }
    if test_error_count == 0:
        return {
            **base,
            "status": "skipped",
            "skip_reason": "insufficient held-out data: no non-unknown classified errors",
            "training_error_counts": training_error_counts,
            "heldout_error_counts": heldout_error_counts,
            "train_error_count": train_error_count,
            "test_error_count": test_error_count,
        }

    model = PlayerModel(player_rating=rating_used)
    for game in train:
        model.update_from_game(_classified_moves(game))

    castle_proficiency = model.get_proficiency()
    castle_uncertainty = model.get_uncertainty()
    priority_v1_scores = model.get_priority_scores()
    weakness_scores = model.get_weakness_scores()

    priority_v1_ranking = rank_concepts(priority_v1_scores)
    weakness_ranking = rank_concepts(weakness_scores)
    heldout_ranking = rank_concepts(heldout_error_counts)
    frequency_ranking = rank_concepts(training_error_counts)
    heldout_top_1 = heldout_ranking[0]

    priority_v1_metrics = compute_prediction_metrics(priority_v1_ranking, heldout_top_1)
    weakness_metrics = compute_prediction_metrics(weakness_ranking, heldout_top_1)
    freq_metrics = compute_prediction_metrics(frequency_ranking, heldout_top_1)

    return {
        **base,
        "status": "ok",
        "skip_reason": None,
        "train_error_count": train_error_count,
        "test_error_count": test_error_count,
        "heldout_top_1": heldout_top_1,
        # Legacy CASTLE fields preserve the v1 exploration-priority result.
        "castle_top_1": priority_v1_ranking[0],
        "castle_top_2": priority_v1_ranking[:2],
        "top_1_match": priority_v1_metrics["top_1_match"],
        "top_2_contains_heldout": priority_v1_metrics["top_2_contains_heldout"],
        "rank_of_heldout_in_castle": priority_v1_metrics["rank_of_heldout"],
        "castle_priority_scores": priority_v1_scores,
        "priority_v1_top_1": priority_v1_ranking[0],
        "priority_v1_top_2": priority_v1_ranking[:2],
        "priority_v1_top_1_match": priority_v1_metrics["top_1_match"],
        "priority_v1_top_2_contains_heldout": priority_v1_metrics[
            "top_2_contains_heldout"
        ],
        "priority_v1_rank_of_heldout": priority_v1_metrics["rank_of_heldout"],
        "priority_v1_scores": priority_v1_scores,
        "weakness_top_1": weakness_ranking[0],
        "weakness_top_2": weakness_ranking[:2],
        "weakness_top_1_match": weakness_metrics["top_1_match"],
        "weakness_top_2_contains_heldout": weakness_metrics["top_2_contains_heldout"],
        "weakness_rank_of_heldout": weakness_metrics["rank_of_heldout"],
        "weakness_scores": weakness_scores,
        "heldout_error_counts": heldout_error_counts,
        "training_error_counts": training_error_counts,
        "castle_proficiency": castle_proficiency,
        "castle_uncertainty": castle_uncertainty,
        "freq_baseline_top_1": frequency_ranking[0],
        "freq_baseline_top_2": frequency_ranking[:2],
        "freq_top_1_match": freq_metrics["top_1_match"],
        "freq_top_2_contains_heldout": freq_metrics["top_2_contains_heldout"],
        "rank_of_heldout_in_freq": freq_metrics["rank_of_heldout"],
    }


def aggregate_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-player Experiment 1 results."""
    evaluable = [row for row in results if row.get("status") == "ok"]
    skipped = [row for row in results if row.get("status") != "ok"]
    skipped_reasons = Counter(str(row.get("skip_reason", "unknown")) for row in skipped)

    def _mean_bool(field: str) -> float | None:
        if not evaluable:
            return None
        return sum(1 for row in evaluable if bool(row.get(field))) / len(evaluable)

    def _mean_rank(field: str) -> float | None:
        ranks = [
            int(row[field])
            for row in evaluable
            if row.get(field) is not None
        ]
        return sum(ranks) / len(ranks) if ranks else None

    return {
        "castle_top_1_accuracy": _mean_bool("top_1_match"),
        "castle_top_2_inclusion": _mean_bool("top_2_contains_heldout"),
        "priority_v1_top_1_accuracy": _mean_bool("priority_v1_top_1_match"),
        "priority_v1_top_2_inclusion": _mean_bool(
            "priority_v1_top_2_contains_heldout"
        ),
        "weakness_top_1_accuracy": _mean_bool("weakness_top_1_match"),
        "weakness_top_2_inclusion": _mean_bool("weakness_top_2_contains_heldout"),
        "frequency_baseline_top_1_accuracy": _mean_bool("freq_top_1_match"),
        "frequency_baseline_top_2_inclusion": _mean_bool("freq_top_2_contains_heldout"),
        "random_expected_accuracy": 1.0 / len(CONCEPT_ORDER),
        "mean_rank_of_heldout_weakness": _mean_rank("rank_of_heldout_in_castle"),
        "priority_v1_mean_rank_of_heldout": _mean_rank("priority_v1_rank_of_heldout"),
        "weakness_mean_rank_of_heldout": _mean_rank("weakness_rank_of_heldout"),
        "evaluable_players": len(evaluable),
        "skipped_players": len(skipped),
        "skipped_reasons": dict(skipped_reasons),
    }


def evaluate_player_from_lichess(
    player: str,
    config: dict[str, Any],
    *,
    max_games: int = 15,
    train_games: int = 10,
    test_games: int = 5,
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
            player,
            rating_used=fallback_rating,
            rating_fallback_used=True,
            games_fetched=0,
            train_games=train_games,
            test_games=test_games,
            reason=f"Lichess fetch failed: {exc}",
        )

    if len(games) < required:
        return _skipped_live_result(
            player,
            rating_used=fallback_rating,
            rating_fallback_used=True,
            games_fetched=len(games),
            train_games=train_games,
            test_games=test_games,
            reason=f"insufficient fetched games: need {required}, got {len(games)}",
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
            rating_used=fallback_rating,
            rating_fallback_used=True,
            games_fetched=len(games),
            train_games=train_games,
            test_games=test_games,
            reason=f"Stockfish analysis failed: {exc}",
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
        reverse_game_order=reverse_game_order,
    )
    result["games_fetched"] = len(games)
    result["games_analyzed"] = len(classified_games)
    return result


def _classified_moves(game: dict[str, Any]) -> list[dict[str, Any]]:
    moves = game.get("classified_moves", [])
    if isinstance(moves, list):
        return [row for row in moves if isinstance(row, dict)]
    return []


def _skipped_live_result(
    player: str,
    *,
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
