"""End-to-end CASTLE pipeline: Lichess -> engine -> classifier -> model -> teaching -> LLM."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chess
import yaml

from src.analysis.concepts import ConceptClassifier
from src.analysis.engine import EngineAnalyzer
from src.coaching.explain import generate_explanation
from src.coaching.selection import select_teaching_moments
from src.model.player import PlayerModel
from src.utils.pgn import fetch_lichess_games, get_player_color, get_player_rating


def load_config(config_path: str | Path = "config/settings.yaml") -> dict:
    path = Path(config_path)
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pipeline(
    username: str,
    max_games: int = 10,
    max_teaching_moments: int = 3,
    target_game_index: int | None = None,
    generate_explanations: bool = True,
    save_results: bool = True,
    output_dir: str = "data/results",
    fallback_rating: int = 1500,
):
    """
    Full CASTLE pipeline:
    1. Fetch games from Lichess
    2. Analyze each game with Stockfish
    3. Classify errors by concept
    4. Build/update player model across all games
    5. Select teaching moments from an explicit target game
    6. Generate skill-conditioned explanations

    Returns a dict with all intermediate and final results.
    """
    config = load_config()

    # Step 1: Fetch games
    print(f"Fetching up to {max_games} games for {username}...")
    games = fetch_lichess_games(username, max_games=max_games)
    if not games:
        raise ValueError(f"No games found for {username}")
    print(f"Got {len(games)} games.")

    # Step 2 + 3: Analyze and classify each game
    classifier = ConceptClassifier()
    all_classified: list[dict] = []

    with EngineAnalyzer(config) as analyzer:
        for i, game in enumerate(games):
            try:
                color = get_player_color(game, username)
            except ValueError:
                print(f"  Game {i + 1}: could not determine player color, skipping.")
                continue

            white = game.headers.get("White", "?")
            black = game.headers.get("Black", "?")
            print(f"  Game {i + 1}/{len(games)}: {white} vs {black}")

            # Engine analysis
            analysis = analyzer.analyze_game(game, color)

            # Concept classification
            classified = classifier.classify_game(analysis)

            # Attach metadata
            rating = get_player_rating(game, username)
            game_meta = {
                "game_index": i,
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
            all_classified.append(game_meta)

            errors = [m for m in classified if m.get("is_error")]
            concepts = [
                m.get("concept")
                for m in errors
                if m.get("concept") and m.get("concept") != "unknown"
            ]
            print(
                f"    Moves analyzed: {len(classified)}, Errors: {len(errors)}, "
                f"Classified: {len(concepts)}"
            )

    if not all_classified:
        raise ValueError(f"No games could be analyzed for {username!r} (all skipped).")

    # Resolve target teaching game and rating provenance first.
    resolved_target_idx = resolve_target_game_index(
        len(all_classified), target_game_index
    )
    target_game_meta = all_classified[resolved_target_idx]
    rating_used, rating_source, rating_fallback_used = resolve_rating_for_target_game(
        target_game_meta["player_rating"], fallback_rating=fallback_rating
    )

    # Step 4: Build player model from ALL games using target-game-conditioned prior.
    print(
        f"\nBuilding player model (baseline rating: {rating_used}, "
        f"source: {rating_source})..."
    )
    model = PlayerModel(player_rating=rating_used)

    for g in all_classified:
        model.update_from_game(g["classified_moves"])

    proficiency = model.get_proficiency()
    uncertainty = model.get_uncertainty()
    weakness_scores = model.get_weakness_scores()
    priority_v1_scores = model.get_priority_scores()
    top_weaknesses = model.get_top_weakness(n=3)

    print(f"  Proficiency: {_fmt_dict(proficiency)}")
    print(f"  Weakness:    {_fmt_dict(weakness_scores)}")
    print(f"  Priority v1: {_fmt_dict(priority_v1_scores)}")
    print(f"  Top weaknesses: {top_weaknesses}")

    # Step 5: Select teaching moments from explicit target game.
    target_classified = target_game_meta["classified_moves"]
    moments = select_teaching_moments(
        target_classified,
        model,
        max_moments=max_teaching_moments,
        concept_scores=weakness_scores,
        score_type="weakness",
    )

    print(
        f"\nSelected {len(moments)} teaching moments from target game "
        f"{resolved_target_idx + 1}: {target_game_meta['white']} vs {target_game_meta['black']}"
    )
    for j, m in enumerate(moments):
        ts = m.get("teaching_score")
        score_str = f"{float(ts):.4f}" if isinstance(ts, (int, float)) else "?"
        print(
            f"  {j + 1}. Move {m['move_number']}: {m['move']} "
            f"(concept: {m.get('concept')}, cp_loss: {m.get('cp_loss')}, "
            f"score: {score_str})"
        )

    # Step 6: Generate explanations
    explanations: list[dict] = []
    if generate_explanations:
        print("\nGenerating explanations...")
        for j, m in enumerate(moments):
            print(f"  Generating explanation {j + 1}/{len(moments)}...")
            try:
                explanation = generate_explanation(
                    position_fen=m["board_fen"],
                    engine_eval={
                        "move": m["move"],
                        "best_move": m["best_move"],
                        "cp_loss": m["cp_loss"],
                        "eval_before_cp": m.get("eval_before_cp"),
                        "eval_after_cp": m.get("eval_after_cp"),
                        "pv": m.get("pv", []),
                    },
                    concept_category=m["concept"],
                    player_rating=rating_used,
                    player_weaknesses=proficiency,
                    config=config,
                )
                explanations.append(
                    {
                        "moment_index": j,
                        "move_number": m["move_number"],
                        "concept": m["concept"],
                        "source_game_index": resolved_target_idx,
                        "explanation": explanation,
                    }
                )
                print("    Done.")
            except Exception as e:
                print(f"    Failed: {e}")
                explanations.append(
                    {
                        "moment_index": j,
                        "move_number": m["move_number"],
                        "concept": m["concept"],
                        "source_game_index": resolved_target_idx,
                        "explanation": f"ERROR: {e}",
                    }
                )

    # Backward-compatible alias for the default concept score used downstream.
    concept_priorities = dict(weakness_scores)
    player_profile = {
        "proficiency": dict(proficiency),
        "uncertainty": dict(uncertainty),
        "weakness_scores": dict(weakness_scores),
        # Backward-compatible alias: "priority" now refers to the default
        # teaching-selection score, which is posterior weakness.
        "priority": dict(weakness_scores),
        "priority_v1_scores": dict(priority_v1_scores),
        "priority_v1": dict(priority_v1_scores),
        "top_weaknesses": list(top_weaknesses),
    }
    games_metadata = [
        {
            "index": int(g["game_index"]),
            "white": g["white"],
            "black": g["black"],
            "event": g.get("event", "?"),
            "date": g.get("date", "?"),
            "utc_date": g.get("utc_date", "?"),
            "utc_time": g.get("utc_time", "?"),
            "result": g.get("result", "?"),
            "detected_player_color": g["player_color"],
            "detected_player_rating": g["player_rating"],
            "player_move_count": len(g["classified_moves"]),
            "error_count": sum(1 for m in g["classified_moves"] if m.get("is_error")),
            "blunder_count": sum(
                1 for m in g["classified_moves"] if m.get("is_blunder")
            ),
        }
        for g in all_classified
    ]
    target_game_headers = {
        "event": target_game_meta.get("event", "?"),
        "date": target_game_meta.get("date", "?"),
        "utc_date": target_game_meta.get("utc_date", "?"),
        "utc_time": target_game_meta.get("utc_time", "?"),
        "result": target_game_meta.get("result", "?"),
    }
    target_game_players = {
        "white": target_game_meta["white"],
        "black": target_game_meta["black"],
    }

    # Compile results
    results = {
        "username": username,
        "games_analyzed_count": len(all_classified),
        "games_metadata": games_metadata,
        "target_game_index": resolved_target_idx,
        "target_game_headers": target_game_headers,
        "target_game_players": target_game_players,
        "rating_used": rating_used,
        "rating_source": rating_source,
        "rating_fallback_used": rating_fallback_used,
        "concept_priorities": concept_priorities,
        "concept_priority_score_type": "weakness",
        "weakness_scores": weakness_scores,
        "priority_v1_scores": priority_v1_scores,
        "player_profile": player_profile,
        "num_games": len(all_classified),
        "player_rating": rating_used,
        "proficiency": proficiency,
        "uncertainty": uncertainty,
        "priority": weakness_scores,
        "priority_v1": priority_v1_scores,
        "top_weaknesses": top_weaknesses,
        "teaching_moments": [
            {
                "source_game_index": resolved_target_idx,
                "move_number": m["move_number"],
                "move": m["move"],
                "best_move": m["best_move"],
                "concept": m.get("concept"),
                "cp_loss": m.get("cp_loss"),
                "concept_score": m.get("concept_score"),
                "score_type": m.get("score_type"),
                "teaching_score": m.get("teaching_score"),
                "board_fen": m["board_fen"],
            }
            for m in moments
        ],
        "explanations": explanations,
        "model_state": model.to_dict(),
    }

    if save_results:
        out_path = Path(output_dir) / f"{username}_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\nResults saved to {out_path}")

    return results


def _fmt_dict(d: dict, decimals: int = 3) -> dict:
    return {k: round(v, decimals) for k, v in d.items()}


def resolve_target_game_index(num_games: int, target_game_index: int | None) -> int:
    """Resolve a user-provided target index to a non-negative index.

    Args:
        num_games: Number of analyzed games.
        target_game_index: None for default-most-recent, non-negative for absolute
            index, negative for Python-style indexing from the end.
    """
    if num_games <= 0:
        raise ValueError("Cannot resolve target game index with no games.")
    if target_game_index is None:
        return num_games - 1
    idx = target_game_index if target_game_index >= 0 else num_games + target_game_index
    if idx < 0 or idx >= num_games:
        raise IndexError(
            f"target_game_index={target_game_index} out of bounds for {num_games} games."
        )
    return idx


def resolve_rating_for_target_game(
    detected_rating: int | None, fallback_rating: int = 1500
) -> tuple[int, str, bool]:
    """Resolve rating provenance from target game metadata.

    Returns:
        (rating_used, rating_source, rating_fallback_used)
    """
    if detected_rating is not None:
        return int(detected_rating), "target_game_header", False
    return int(fallback_rating), "fallback_default", True


def summarize_game_headers(
    game: chess.pgn.Game, username: str, game_index: int, detected_color: str
) -> dict:
    """Build reproducible game-level metadata for provenance tracking."""
    return {
        "index": int(game_index),
        "white": game.headers.get("White", "?"),
        "black": game.headers.get("Black", "?"),
        "event": game.headers.get("Event", "?"),
        "date": game.headers.get("Date", "?"),
        "utc_date": game.headers.get("UTCDate", "?"),
        "utc_time": game.headers.get("UTCTime", "?"),
        "result": game.headers.get("Result", "?"),
        "detected_player_color": detected_color,
        "detected_player_rating": get_player_rating(game, username),
    }


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not str(a).startswith("--")]
    flags = {a for a in sys.argv[1:] if str(a).startswith("--")}
    username = args[0] if len(args) > 0 else "DrNykterstein"
    max_games = int(args[1]) if len(args) > 1 else 5
    no_explain = "--no-explain" in flags
    run_pipeline(username, max_games=max_games, generate_explanations=not no_explain)
    print("\n=== CASTLE Pipeline Complete ===")
