"""Tests for player profile discovery."""

from __future__ import annotations

from pathlib import Path

from utils.players import list_players, repo_root_from_here, slugify


def test_slugify() -> None:
    assert slugify("Chris Z") == "chris-z"
    assert slugify("  Foo Bar  ") == "foo-bar"


def test_repo_root_contains_config() -> None:
    root = repo_root_from_here(Path(__file__))
    assert (root / "config" / "settings.yaml").is_file()


def test_list_players_finds_repo() -> None:
    root = repo_root_from_here(Path(__file__))
    players = list_players(root)
    assert isinstance(players, list)


def test_list_players_loose_folder_without_profile(tmp_path: Path) -> None:
    """Folders like ``data/players/chris Z games`` without profile.json are players."""
    d = tmp_path / "data" / "players" / "chris Z games"
    d.mkdir(parents=True)
    (d / "x.pgn").write_text('[Event "x"]\n', encoding="utf-8")
    players = list_players(tmp_path)
    by_slug = {p.slug: p for p in players}
    assert "chris-z" in by_slug
    assert by_slug["chris-z"].display_name == "chris Z"
    assert by_slug["chris-z"].source == "folder"
    assert by_slug["chris-z"].games_dir == d
