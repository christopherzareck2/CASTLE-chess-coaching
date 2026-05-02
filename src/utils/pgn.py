"""PGN loading and Lichess public API helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import chess
import chess.pgn
import requests
from urllib.parse import quote

LICHESS_API_GAMES = "https://lichess.org/api/games/user/"


def load_pgn_from_file(filepath: str | Path) -> list[chess.pgn.Game]:
    """Parse a PGN file that may contain multiple games.

    Args:
        filepath: Path to a ``.pgn`` file.

    Returns:
        List of ``chess.pgn.Game`` objects (may be empty if file is empty).
    """
    path = Path(filepath)
    text = path.read_text(encoding="utf-8", errors="replace")
    return load_pgn_from_string(text)


def load_pgn_from_string(pgn_string: str) -> list[chess.pgn.Game]:
    """Parse a PGN string that may contain multiple games.

    Args:
        pgn_string: Full PGN text (one or more games).

    Returns:
        List of parsed games.
    """
    games: list[chess.pgn.Game] = []
    stream = io.StringIO(pgn_string)
    while True:
        game = chess.pgn.read_game(stream)
        if game is None:
            break
        games.append(game)
    return games


def fetch_lichess_games(
    username: str,
    max_games: int = 10,
    perf_type: str | None = "blitz",
) -> list[chess.pgn.Game]:
    """Download recent public games for a Lichess user.

    Uses the Lichess public API (no token required for public games).

    Args:
        username: Lichess username (case-insensitive).
        max_games: Maximum number of games to fetch.
        perf_type: Single Lichess perf type (``blitz``, ``rapid``, ``classical``,
            ``bullet``, etc.). If ``None``, no perf filter is applied.

    Returns:
        Parsed games from the returned PGN.

    Raises:
        requests.HTTPError: If the API returns an error status.
    """
    url = f"{LICHESS_API_GAMES}{quote(username, safe='')}"
    params: dict[str, Any] = {"max": max_games}
    if perf_type:
        params["perfType"] = perf_type
    headers = {"Accept": "application/x-chess-pgn"}
    resp = requests.get(url, params=params, headers=headers, timeout=60)
    resp.raise_for_status()
    return load_pgn_from_string(resp.text)


def get_player_rating(game: chess.pgn.Game, username: str) -> int | None:
    """Return the Elo rating for ``username`` from game headers, if present.

    Args:
        game: A parsed game with standard Lichess/chess headers.
        username: Player name to match (case-insensitive).

    Returns:
        Integer rating, or ``None`` if headers are missing or name not found.
    """
    user_lower = username.strip().lower()
    w = (game.headers.get("White") or "").strip().lower()
    b = (game.headers.get("Black") or "").strip().lower()
    if user_lower == w:
        elo = game.headers.get("WhiteElo")
    elif user_lower == b:
        elo = game.headers.get("BlackElo")
    else:
        return None
    if elo is None or elo in ("?", ""):
        return None
    try:
        return int(elo)
    except ValueError:
        return None


def get_player_color(game: chess.pgn.Game, username: str) -> chess.Color:
    """Return which color ``username`` played.

    Args:
        game: Parsed game.
        username: Player name (case-insensitive).

    Returns:
        ``chess.WHITE`` or ``chess.BLACK``.

    Raises:
        ValueError: If the username does not match White or Black headers.
    """
    user_lower = username.strip().lower()
    w = (game.headers.get("White") or "").strip().lower()
    b = (game.headers.get("Black") or "").strip().lower()
    if user_lower == w:
        return chess.WHITE
    if user_lower == b:
        return chess.BLACK
    raise ValueError(f"Username {username!r} not found in White/Black headers")
