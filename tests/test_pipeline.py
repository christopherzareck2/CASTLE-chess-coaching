"""Pipeline provenance and target-game semantics tests."""

from __future__ import annotations

import chess
import chess.pgn
import pipeline as pipeline_module


def _make_game(
    *,
    event: str,
    white: str,
    black: str,
    white_elo: str = "?",
    black_elo: str = "?",
    utc_date: str = "2026.01.01",
    utc_time: str = "12:00:00",
) -> chess.pgn.Game:
    game = chess.pgn.Game()
    game.headers["Event"] = event
    game.headers["White"] = white
    game.headers["Black"] = black
    game.headers["WhiteElo"] = white_elo
    game.headers["BlackElo"] = black_elo
    game.headers["UTCDate"] = utc_date
    game.headers["UTCTime"] = utc_time
    game.headers["Date"] = utc_date
    game.headers["Result"] = "*"
    return game


def _row(
    *,
    move_number: int,
    move: str,
    best_move: str,
    cp_loss: int,
    concept: str,
) -> dict:
    return {
        "move_number": move_number,
        "move": move,
        "best_move": best_move,
        "cp_loss": cp_loss,
        "is_error": True,
        "is_blunder": cp_loss >= 200,
        "concept": concept,
        "board_fen": chess.STARTING_FEN,
    }


class _FakeEngineAnalyzer:
    def __init__(self, _config: dict, by_event: dict[str, list[dict]]) -> None:
        self._by_event = by_event

    def __enter__(self) -> _FakeEngineAnalyzer:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        return None

    def analyze_game(self, game: chess.pgn.Game, _color: chess.Color) -> list[dict]:
        return [dict(r) for r in self._by_event[game.headers["Event"]]]


class _FakeClassifier:
    def classify_game(self, rows: list[dict]) -> list[dict]:
        # Rows already contain test concepts.
        return [dict(r) for r in rows]


def _fake_select_moments(
    classified_analysis: list[dict],
    _player_model,
    max_moments: int = 3,
    concept_scores: dict[str, float] | None = None,
    score_type: str = "weakness",
) -> list[dict]:
    out: list[dict] = []
    for i, row in enumerate(classified_analysis[:max_moments], start=1):
        rr = dict(row)
        rr["teaching_score"] = float(row.get("cp_loss", 0))
        rr["score_type"] = score_type
        if concept_scores is not None:
            rr["concept_score"] = concept_scores.get(str(row.get("concept")), 0.0)
        rr["teaching_rank"] = i
        out.append(rr)
    return out


def test_target_game_consistency_and_provenance(monkeypatch) -> None:
    g0 = _make_game(
        event="G0", white="alice", black="bob", white_elo="1200", black_elo="1400"
    )
    g1 = _make_game(
        event="G1", white="carol", black="alice", white_elo="1500", black_elo="1300"
    )
    by_event = {
        "G0": [_row(move_number=5, move="e2e4", best_move="d2d4", cp_loss=110, concept="development")],
        "G1": [_row(move_number=9, move="g8f6", best_move="d7d5", cp_loss=260, concept="tactical")],
    }

    monkeypatch.setattr(pipeline_module, "load_config", lambda: {"llm": {}})
    monkeypatch.setattr(pipeline_module, "fetch_lichess_games", lambda username, max_games: [g0, g1])
    monkeypatch.setattr(
        pipeline_module,
        "EngineAnalyzer",
        lambda config: _FakeEngineAnalyzer(config, by_event),
    )
    monkeypatch.setattr(pipeline_module, "ConceptClassifier", _FakeClassifier)
    monkeypatch.setattr(pipeline_module, "select_teaching_moments", _fake_select_moments)
    monkeypatch.setattr(
        pipeline_module,
        "generate_explanation",
        lambda **kwargs: f"ok:{kwargs['engine_eval']['move']}",
    )

    results = pipeline_module.run_pipeline(
        username="alice",
        max_games=2,
        target_game_index=0,
        max_teaching_moments=1,
        generate_explanations=True,
        save_results=False,
    )

    assert results["games_analyzed_count"] == 2
    assert [g["index"] for g in results["games_metadata"]] == [0, 1]
    assert results["target_game_index"] == 0
    assert results["target_game_players"] == {"white": "alice", "black": "bob"}
    assert results["rating_used"] == 1200
    assert results["rating_source"] == "target_game_header"
    assert results["rating_fallback_used"] is False
    assert "concept_priorities" in results and results["concept_priorities"]
    assert results["concept_priority_score_type"] == "weakness"
    assert "weakness_scores" in results and results["weakness_scores"]
    assert "priority_v1_scores" in results and results["priority_v1_scores"]
    assert "player_profile" in results and "proficiency" in results["player_profile"]
    assert "weakness_scores" in results["player_profile"]
    assert "priority_v1_scores" in results["player_profile"]
    assert results["teaching_moments"][0]["move_number"] == 5
    assert results["teaching_moments"][0]["score_type"] == "weakness"
    assert results["teaching_moments"][0]["source_game_index"] == 0
    assert results["explanations"][0]["source_game_index"] == 0


def test_target_game_rating_fallback_is_explicit(monkeypatch) -> None:
    g0 = _make_game(
        event="G0",
        white="alice",
        black="bob",
        white_elo="?",
        black_elo="1550",
    )
    g1 = _make_game(
        event="G1",
        white="alice",
        black="dave",
        white_elo="1800",
        black_elo="1700",
    )
    by_event = {
        "G0": [_row(move_number=7, move="d2d4", best_move="g1f3", cp_loss=70, concept="king_safety")],
        "G1": [_row(move_number=8, move="f2f4", best_move="e2e4", cp_loss=90, concept="piece_activity")],
    }

    monkeypatch.setattr(pipeline_module, "load_config", lambda: {"llm": {}})
    monkeypatch.setattr(pipeline_module, "fetch_lichess_games", lambda username, max_games: [g0, g1])
    monkeypatch.setattr(
        pipeline_module,
        "EngineAnalyzer",
        lambda config: _FakeEngineAnalyzer(config, by_event),
    )
    monkeypatch.setattr(pipeline_module, "ConceptClassifier", _FakeClassifier)
    monkeypatch.setattr(pipeline_module, "select_teaching_moments", _fake_select_moments)

    results = pipeline_module.run_pipeline(
        username="alice",
        max_games=2,
        target_game_index=0,
        max_teaching_moments=1,
        generate_explanations=False,
        save_results=False,
        fallback_rating=1500,
    )

    assert results["target_game_index"] == 0
    assert results["rating_used"] == 1500
    assert results["rating_source"] == "fallback_default"
    assert results["rating_fallback_used"] is True
    assert results["player_rating"] == 1500
    assert results["model_state"]["player_rating"] == 1500


def test_output_contains_required_provenance_fields(monkeypatch) -> None:
    g0 = _make_game(
        event="G0", white="alice", black="bob", white_elo="1450", black_elo="1500"
    )
    by_event = {
        "G0": [_row(move_number=4, move="b1c3", best_move="g1f3", cp_loss=55, concept="development")],
    }

    monkeypatch.setattr(pipeline_module, "load_config", lambda: {"llm": {}})
    monkeypatch.setattr(pipeline_module, "fetch_lichess_games", lambda username, max_games: [g0])
    monkeypatch.setattr(
        pipeline_module,
        "EngineAnalyzer",
        lambda config: _FakeEngineAnalyzer(config, by_event),
    )
    monkeypatch.setattr(pipeline_module, "ConceptClassifier", _FakeClassifier)
    monkeypatch.setattr(pipeline_module, "select_teaching_moments", _fake_select_moments)

    results = pipeline_module.run_pipeline(
        username="alice",
        max_games=1,
        target_game_index=0,
        max_teaching_moments=1,
        generate_explanations=False,
        save_results=False,
    )

    required_fields = {
        "games_analyzed_count",
        "games_metadata",
        "target_game_index",
        "target_game_headers",
        "target_game_players",
        "rating_used",
        "rating_source",
        "rating_fallback_used",
        "concept_priorities",
        "concept_priority_score_type",
        "weakness_scores",
        "priority_v1_scores",
        "player_profile",
    }
    assert required_fields.issubset(results.keys())
    assert results["games_metadata"][0]["event"] == "G0"
    assert "utc_date" in results["target_game_headers"]
    assert "priority" in results["player_profile"]
    assert "priority_v1_scores" in results["player_profile"]
    assert "weakness_scores" in results["player_profile"]
