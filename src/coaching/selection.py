"""Teaching-moment selection from classified chess mistakes."""

from __future__ import annotations

import math
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from src.model.player import PlayerModel


def select_teaching_moments(
    classified_analysis: list[dict[str, Any]],
    player_model: "PlayerModel",
    max_moments: int = 3,
    concept_scores: dict[str, float] | None = None,
    score_type: str = "weakness",
) -> list[dict[str, Any]]:
    """Select the best positions to teach from a classified game.

    Algorithm:
        1. Filter to error moves (is_error=True)
        2. teaching_score = concept_score[concept] * log(1 + cp_loss)
        3. Sort desc by teaching_score
        4. Deduplicate concepts unless necessary
        5. Return top max_moments

    Args:
        classified_analysis: Classified move rows from one game.
        player_model: Trained player model.
        max_moments: Maximum number of moments to return.
        concept_scores: Optional explicit concept scores. If omitted, scores are
            read from ``player_model`` according to ``score_type``.
        score_type: ``"weakness"`` for posterior weakness (default) or
            ``"priority_v1"`` for the original exploration priority ablation.
    """
    if concept_scores is not None:
        scores = concept_scores
    elif score_type in {"weakness", "posterior_weakness"}:
        scores = player_model.get_weakness_scores()
    elif score_type in {"priority_v1", "priority"}:
        scores = player_model.get_priority_scores()
    else:
        raise ValueError(f"Unknown score_type: {score_type!r}")

    errors = []
    for r in classified_analysis:
        if not bool(r.get("is_error")):
            continue
        concept = r.get("concept")
        if not isinstance(concept, str):
            continue
        if concept == "unknown":
            continue
        errors.append(r)

    scored: list[dict[str, Any]] = []
    for r in errors:
        concept = str(r["concept"])
        cp_loss = float(r.get("cp_loss", 0) or 0)
        base = float(scores.get(concept, 0.0))
        teaching_score = base * math.log(1.0 + max(0.0, cp_loss))
        rr = dict(r)
        rr["concept_score"] = base
        rr["score_type"] = score_type if concept_scores is None else "custom"
        rr["teaching_score"] = float(teaching_score)
        scored.append(rr)

    scored.sort(key=lambda d: float(d.get("teaching_score", 0.0)), reverse=True)

    # First pass: unique concepts.
    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    for r in scored:
        if len(selected) >= int(max_moments):
            break
        c = str(r["concept"])
        if c in used:
            continue
        used.add(c)
        selected.append(r)

    # Second pass: if we still need more, allow duplicates.
    if len(selected) < int(max_moments):
        for r in scored:
            if len(selected) >= int(max_moments):
                break
            if r in selected:
                continue
            selected.append(r)

    for i, r in enumerate(selected, start=1):
        r["teaching_rank"] = i

    return selected
