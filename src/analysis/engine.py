"""Stockfish-based engine analysis for CASTLE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chess
import chess.engine
import chess.pgn


def _pov_centipawns(pov: chess.engine.PovScore) -> int:
    """Convert a POV score to a single integer (centipawns), mate as large magnitude."""
    if pov.is_mate():
        m = pov.mate()
        if m is None:
            return 0
        # Positive mate score: winning side's mate distance encoded for comparison
        return 32000 - abs(m) if m > 0 else -(32000 - abs(m))
    sc = pov.score()
    return int(sc) if sc is not None else 0


@dataclass
class _EngineConfig:
    path: str
    depth: int
    threads: int
    hash_mb: int
    error_threshold_cp: int
    blunder_threshold_cp: int


class EngineAnalyzer:
    """Run Stockfish on positions and full games (target player only)."""

    def __init__(self, config: dict[str, Any]) -> None:
        sf = config.get("stockfish", {})
        an = config.get("analysis", {})
        self._cfg = _EngineConfig(
            path=str(sf["path"]),
            depth=int(sf.get("depth", 18)),
            threads=int(sf.get("threads", 4)),
            hash_mb=int(sf.get("hash_mb", 256)),
            error_threshold_cp=int(an.get("error_threshold_cp", 50)),
            blunder_threshold_cp=int(an.get("blunder_threshold_cp", 200)),
        )
        self._engine: chess.engine.SimpleEngine | None = None

    def __enter__(self) -> EngineAnalyzer:
        self._engine = chess.engine.SimpleEngine.popen_uci(self._cfg.path)
        self._engine.configure(
            {
                "Threads": self._cfg.threads,
                "Hash": self._cfg.hash_mb,
            }
        )
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    def _limit(self) -> chess.engine.Limit:
        return chess.engine.Limit(depth=self._cfg.depth)

    def analyze_position(self, board: chess.Board) -> dict[str, Any]:
        """Evaluate a single position.

        Args:
            board: Position to analyze (side to move is whoever is on move).

        Returns:
            Dict with ``score_cp`` (centipawns from the side-to-move's perspective;
            mate encoded as large magnitude), ``is_mate``, ``mate_in`` (signed plies
            until mate for side to move, or ``None``), ``best_move`` (UCI),
            ``pv`` (list of UCI strings for principal variation).
        """
        if self._engine is None:
            raise RuntimeError("EngineAnalyzer must be used as a context manager")
        info = self._engine.analyse(board, self._limit())
        # Use .pov() for compatibility; .relative_to() exists only in newer python-chess.
        rel = info["score"].pov(board.turn)
        is_mate = rel.is_mate()
        mate_in: int | None = rel.mate() if is_mate else None
        cp_side = _pov_centipawns(rel)
        best_pv = info.get("pv", [])
        best_move = best_pv[0] if best_pv else None
        return {
            "score_cp": cp_side,
            "is_mate": is_mate,
            "mate_in": mate_in,
            "best_move": best_move.uci() if best_move else None,
            "pv": [m.uci() for m in best_pv[:16]],
        }

    def analyze_game(
        self,
        game: chess.pgn.Game,
        player_color: chess.Color,
    ) -> list[dict[str, Any]]:
        """Analyze only moves by ``player_color`` on the mainline.

        For each player move, compares the played move to the engine best move
        and estimates centipawn loss from the player's perspective.

        Args:
            game: Parsed game.
            player_color: Color the target player played.

        Returns:
            List of per-move dicts with keys: ``move_number`` (full-move index),
            ``move`` (UCI played), ``best_move`` (UCI), ``played_best`` (bool),
            ``eval_before_cp``, ``eval_after_cp``, ``eval_after_best_cp``,
            ``cp_loss``, ``is_error``, ``is_blunder``, ``board_fen`` (before move),
            ``pv`` (UCI list from root before move).
        """
        if self._engine is None:
            raise RuntimeError("EngineAnalyzer must be used as a context manager")

        out: list[dict[str, Any]] = []
        board = game.board()
        move_number = 0

        for move in game.mainline_moves():
            if board.turn == player_color:
                move_number = board.fullmove_number
                fen_before = board.fen()
                info_root = self._engine.analyse(board, self._limit())
                pv = info_root.get("pv", [])
                best_move = pv[0] if pv else None
                eval_before = info_root["score"].pov(player_color)
                eval_before_cp = _pov_centipawns(eval_before)

                played_best = best_move is not None and move == best_move

                board_best = board.copy()
                if best_move is not None and best_move in board_best.legal_moves:
                    board_best.push(best_move)
                    info_best = self._engine.analyse(board_best, self._limit())
                    eval_after_best_cp = _pov_centipawns(
                        info_best["score"].pov(player_color)
                    )
                else:
                    eval_after_best_cp = eval_before_cp

                board_played = board.copy()
                board_played.push(move)
                info_played = self._engine.analyse(board_played, self._limit())
                eval_after_cp = _pov_centipawns(
                    info_played["score"].pov(player_color)
                )

                if played_best:
                    cp_loss = 0
                else:
                    cp_loss = max(0, eval_after_best_cp - eval_after_cp)

                is_error = cp_loss >= self._cfg.error_threshold_cp
                is_blunder = cp_loss >= self._cfg.blunder_threshold_cp

                out.append(
                    {
                        "move_number": move_number,
                        "move": move.uci(),
                        "best_move": best_move.uci() if best_move else None,
                        "played_best": played_best,
                        "eval_before_cp": eval_before_cp,
                        "eval_after_cp": eval_after_cp,
                        "eval_after_best_cp": eval_after_best_cp,
                        "cp_loss": cp_loss,
                        "is_error": is_error,
                        "is_blunder": is_blunder,
                        "board_fen": fen_before,
                        "pv": [m.uci() for m in pv[:16]],
                    }
                )

            board.push(move)

        return out
