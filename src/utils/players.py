"""Player profiles and on-disk layout under ``data/players`` (+ legacy ``data/lichess``)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SLUG_RE = re.compile(r"[^a-z0-9]+")


def repo_root_from_here(here: Path | None = None) -> Path:
    """Return repository root (directory containing ``config/settings.yaml``)."""
    p = (here or Path(__file__)).resolve()
    for parent in [p.parent, *p.parents]:
        if (parent / "config" / "settings.yaml").is_file():
            return parent
    # Fallback: ``src/<pkg>/this_file`` -> parents[2] == repo
    return p.parents[2]


def slugify(display_name: str) -> str:
    """Filesystem-safe slug: lowercase, spaces to hyphens."""
    s = display_name.strip().lower()
    s = _SLUG_RE.sub("-", s)
    return s.strip("-") or "player"


@dataclass(frozen=True)
class PlayerInfo:
    """A discoverable player folder (profile-based or legacy)."""

    slug: str
    display_name: str
    games_dir: Path
    source: str  # "profile" | "folder" | "legacy"


def _load_profile(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def list_players(repo_root: Path | None = None) -> list[PlayerInfo]:
    """List players from ``data/players/`` (profiles + loose folders) and ``data/lichess/*``."""
    root = repo_root or repo_root_from_here()
    seen_slugs: set[str] = set()
    out: list[PlayerInfo] = []

    players_root = root / "data" / "players"
    if players_root.is_dir():
        for d in sorted(players_root.iterdir()):
            if not d.is_dir():
                continue
            if d.name.startswith("."):
                continue
            prof_path = d / "profile.json"
            data = _load_profile(prof_path)
            if data:
                slug = str(data.get("slug", d.name))
                display_name = str(data.get("display_name", slug))
                games_dir = d / "games"
                if not games_dir.is_dir():
                    games_dir.mkdir(parents=True, exist_ok=True)
                seen_slugs.add(slug)
                out.append(
                    PlayerInfo(
                        slug=slug,
                        display_name=display_name,
                        games_dir=games_dir,
                        source="profile",
                    )
                )
                continue
            # Folder without profile.json, e.g. "chris Z games" or "Chris Z Games"
            display = _folder_name_to_display(d.name)
            slug = slugify(display)
            if slug in seen_slugs:
                continue
            seen_slugs.add(slug)
            games_dir = _games_dir_for_loose_folder(d)
            out.append(
                PlayerInfo(
                    slug=slug,
                    display_name=display,
                    games_dir=games_dir,
                    source="folder",
                )
            )

    lichess_root = root / "data" / "lichess"
    if lichess_root.is_dir():
        for d in sorted(lichess_root.iterdir()):
            if not d.is_dir():
                continue
            name = d.name
            if name.endswith(" Games"):
                display = name[: -len(" Games")].strip()
            else:
                display = name.strip()
            slug = slugify(display)
            if slug in seen_slugs:
                continue
            seen_slugs.add(slug)
            out.append(
                PlayerInfo(
                    slug=slug,
                    display_name=display,
                    games_dir=d,
                    source="legacy",
                )
            )

    return sorted(out, key=lambda p: p.display_name.lower())


def create_player(display_name: str, repo_root: Path | None = None) -> PlayerInfo:
    """Create ``data/players/<slug>/profile.json`` and ``games/``."""
    root = repo_root or repo_root_from_here()
    slug = slugify(display_name)
    base = root / "data" / "players" / slug
    if (base / "profile.json").exists():
        data = _load_profile(base / "profile.json") or {}
        return PlayerInfo(
            slug=slug,
            display_name=str(data.get("display_name", display_name)),
            games_dir=base / "games",
            source="profile",
        )

    base.mkdir(parents=True, exist_ok=True)
    games_dir = base / "games"
    games_dir.mkdir(exist_ok=True)
    profile = {
        "slug": slug,
        "display_name": display_name.strip(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (base / "profile.json").write_text(
        json.dumps(profile, indent=2), encoding="utf-8"
    )
    return PlayerInfo(
        slug=slug,
        display_name=profile["display_name"],
        games_dir=games_dir,
        source="profile",
    )


def resolve_player(slug: str, repo_root: Path | None = None) -> PlayerInfo | None:
    """Return :class:`PlayerInfo` for ``slug`` if it exists."""
    for p in list_players(repo_root):
        if p.slug == slug:
            return p
    return None


def save_game_pgn(
    player: PlayerInfo,
    pgn_text: str,
    repo_root: Path | None = None,
) -> Path:
    """Write a PGN file under the player's games directory."""
    root = repo_root or repo_root_from_here()
    player.games_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = player.games_dir / f"castle_gui_{ts}.pgn"
    path.write_text(pgn_text, encoding="utf-8")
    return path


def count_pgns(games_dir: Path) -> int:
    """Number of ``*.pgn`` files under ``games_dir`` (recursive)."""
    if not games_dir.is_dir():
        return 0
    return sum(1 for f in games_dir.rglob("*.pgn"))


def _folder_name_to_display(folder_name: str) -> str:
    """Strip trailing `` Games`` (any case) from folder names like ``Chris Z Games``."""
    lower = folder_name.lower()
    if lower.endswith(" games"):
        return folder_name[: -len(" games")].strip()
    return folder_name.strip()


def _games_dir_for_loose_folder(d: Path) -> Path:
    """Prefer ``<folder>/games`` if present; otherwise use the folder itself."""
    g = d / "games"
    if g.is_dir():
        return g
    return d
