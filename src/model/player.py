"""Bayesian (Beta-Binomial) player proficiency model.

We maintain a Beta posterior per chess concept category. Observations are treated as
Bernoulli outcomes: correct/incorrect concept application.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

class PlayerModel:
    """Per-concept Beta posteriors over chess concept proficiency."""

    CONCEPT_CATEGORIES = [
        "king_safety",
        "tactical",
        "piece_activity",
        "pawn_structure",
        "development",
    ]

    def __init__(self, player_rating: int = 1500):
        """Initialize Beta priors for each concept category.

        Priors are linearly interpolated between anchor ratings 1000, 1500, 2000.

        Args:
            player_rating: Approximate Elo rating used to set prior expectations.
        """
        self.player_rating = int(player_rating)
        self.history: list[tuple[str, bool, str]] = []

        anchors = {
            1000: {
                "king_safety": (2.0, 5.0),
                "tactical": (2.0, 6.0),
                "piece_activity": (3.0, 4.0),
                "pawn_structure": (2.0, 4.0),
                "development": (4.0, 3.0),
            },
            1500: {
                "king_safety": (4.0, 4.0),
                "tactical": (3.0, 4.0),
                "piece_activity": (4.0, 3.0),
                "pawn_structure": (3.0, 4.0),
                "development": (5.0, 3.0),
            },
            2000: {
                "king_safety": (5.0, 3.0),
                "tactical": (5.0, 3.0),
                "piece_activity": (5.0, 2.0),
                "pawn_structure": (5.0, 3.0),
                "development": (6.0, 2.0),
            },
        }

        self.alpha_beta: dict[str, list[float]] = {}
        for cat in self.CONCEPT_CATEGORIES:
            a, b = self._interpolate_prior(self.player_rating, anchors, cat)
            self.alpha_beta[cat] = [float(a), float(b)]

    @staticmethod
    def _interpolate_prior(
        rating: int,
        anchors: dict[int, dict[str, tuple[float, float]]],
        category: str,
    ) -> tuple[float, float]:
        r = float(rating)
        if r <= 1000:
            return anchors[1000][category]
        if r >= 2000:
            return anchors[2000][category]
        if r <= 1500:
            r0, r1 = 1000.0, 1500.0
            w = (r - r0) / (r1 - r0)
            a0, b0 = anchors[1000][category]
            a1, b1 = anchors[1500][category]
        else:
            r0, r1 = 1500.0, 2000.0
            w = (r - r0) / (r1 - r0)
            a0, b0 = anchors[1500][category]
            a1, b1 = anchors[2000][category]
        a = (1.0 - w) * a0 + w * a1
        b = (1.0 - w) * b0 + w * b1
        return float(a), float(b)

    def update(self, concept_category: str, correct: bool) -> None:
        """Bayesian update for a single observation.

        Args:
            concept_category: One of :attr:`CONCEPT_CATEGORIES`.
            correct: True if player demonstrated correct understanding; else False.
        """
        if concept_category not in self.alpha_beta:
            raise ValueError(f"Unknown concept category: {concept_category!r}")
        a, b = self.alpha_beta[concept_category]
        if bool(correct):
            a += 1.0
        else:
            b += 1.0
        self.alpha_beta[concept_category] = [a, b]
        ts = datetime.now(timezone.utc).isoformat()
        self.history.append((concept_category, bool(correct), ts))

    def get_proficiency(self) -> dict[str, float]:
        """Posterior mean proficiency per category."""
        out: dict[str, float] = {}
        for cat, (a, b) in self.alpha_beta.items():
            out[cat] = float(a / (a + b))
        return out

    def get_uncertainty(self) -> dict[str, float]:
        """Posterior variance per category."""
        out: dict[str, float] = {}
        for cat, (a, b) in self.alpha_beta.items():
            denom = (a + b) ** 2 * (a + b + 1.0)
            out[cat] = float((a * b) / denom)
        return out

    def get_weakness_scores(self) -> dict[str, float]:
        """Predictive weakness score per category: ``1 - posterior proficiency``.

        This score is intended for ranking recurring weak concepts. Higher values
        mean lower estimated proficiency under the Beta posterior.
        """
        prof = self.get_proficiency()
        return {cat: float(1.0 - prof[cat]) for cat in self.CONCEPT_CATEGORIES}

    def get_priority_scores(self) -> dict[str, float]:
        """v1 exploration priority score per category.

        This original CASTLE score combines posterior weakness, uncertainty, and
        an observation-count weight. It is preserved for ablations and exploration
        analysis, but ``get_weakness_scores`` is the default predictive score for
        recurring weakness ranking.
        """
        prof = self.get_proficiency()
        unc = self.get_uncertainty()
        out: dict[str, float] = {}
        for cat, (a, b) in self.alpha_beta.items():
            observation_weight = 1.0 / float(np.sqrt(a + b))
            out[cat] = float((1.0 - prof[cat]) * np.sqrt(unc[cat]) * observation_weight)
        return out

    def get_top_weakness(self, n: int = 1, score_type: str = "weakness") -> list[str]:
        """Return top n weak concepts by the requested score.

        Args:
            n: Number of concepts to return.
            score_type: ``"weakness"`` for posterior weakness (default), or
                ``"priority_v1"`` for the original exploration priority.
        """
        if score_type in {"weakness", "posterior_weakness"}:
            scores = self.get_weakness_scores()
        elif score_type in {"priority_v1", "priority"}:
            scores = self.get_priority_scores()
        else:
            raise ValueError(f"Unknown score_type: {score_type!r}")
        return [k for k, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[: int(n)]]

    def update_from_game(self, classified_analysis: list[dict]) -> None:
        """Update model from a classified game analysis.

        Current modeling choice: update only on classified error moves and mark
        the associated concept as incorrect. Non-error moves are not treated as
        positive observations.
        """
        for row in classified_analysis:
            if not bool(row.get("is_error")):
                continue
            concept = row.get("concept")
            if isinstance(concept, str) and concept in self.alpha_beta:
                self.update(concept, correct=False)

    def to_dict(self) -> dict:
        """Serialize to a JSON-safe dict."""
        return {
            "player_rating": int(self.player_rating),
            "alpha_beta": {k: [float(v[0]), float(v[1])] for k, v in self.alpha_beta.items()},
            "history": list(self.history),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PlayerModel":
        """Deserialize from a dict."""
        m = cls(int(data.get("player_rating", 1500)))
        ab = data.get("alpha_beta", {})
        if isinstance(ab, dict):
            for cat in m.CONCEPT_CATEGORIES:
                if cat in ab and isinstance(ab[cat], (list, tuple)) and len(ab[cat]) == 2:
                    m.alpha_beta[cat] = [float(ab[cat][0]), float(ab[cat][1])]
        hist = data.get("history", [])
        if isinstance(hist, list):
            m.history = [(str(c), bool(ok), str(ts)) for (c, ok, ts) in hist]
        return m

    def save(self, filepath: str) -> None:
        """Save model to JSON file."""
        path = Path(filepath)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, filepath: str) -> "PlayerModel":
        """Load model from JSON file."""
        path = Path(filepath)
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Invalid PlayerModel JSON")
        return cls.from_dict(data)
