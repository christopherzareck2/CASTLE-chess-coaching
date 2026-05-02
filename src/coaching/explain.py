"""LLM prompt construction and optional explanation API calls."""

from __future__ import annotations

import os
from typing import Any


def generate_explanation(
    position_fen: str,
    engine_eval: dict[str, Any],
    concept_category: str,
    player_rating: int,
    player_weaknesses: dict[str, float],
    config: dict[str, Any],
) -> str:
    """Produce a skill-conditioned explanation.

    Args:
        position_fen: FEN for the position before the player's mistake.
        engine_eval: Dict that should include at least ``move`` (played UCI), ``best_move``,
            and ``cp_loss`` if available.
        concept_category: Concept label for the mistake.
        player_rating: Estimated player rating.
        player_weaknesses: Mapping concept -> weakness score (higher means weaker).
        config: Full config dict; uses config["llm"]["provider"] and config["llm"]["model"].

    Returns:
        A short explanation (<= ~150 words).
    """
    provider = str(config.get("llm", {}).get("provider", "")).strip().lower()
    model = str(config.get("llm", {}).get("model", "")).strip()
    if not provider or not model:
        raise ValueError("LLM provider/model not set in config['llm']")

    tier = _skill_tier(int(player_rating))
    top_3 = _top_concepts(player_weaknesses, n=3)

    played = engine_eval.get("move") or engine_eval.get("played_move") or "?"
    best = engine_eval.get("best_move") or "?"
    cp_loss = engine_eval.get("cp_loss")
    cp_loss_str = str(cp_loss) if cp_loss is not None else "?"

    system_prompt = (
        "You are an adaptive chess coach. You explain chess mistakes in a way that's "
        "appropriate for the player's skill level. You focus on the specific concept "
        "that caused the mistake, not just what the best move was."
    )

    user_prompt = f"""[POSITION]
FEN: {position_fen}
Player's move: {played}
Best move: {best}
Evaluation change: {cp_loss_str} centipawns

[PLAYER PROFILE]
Estimated rating: {int(player_rating)}
Skill tier: {tier}
Weakest concepts: {", ".join(top_3) if top_3 else "unknown"}

[CONCEPT]
This mistake falls under: {concept_category}

[INSTRUCTIONS]
Explain why the played move was a mistake and why the best move is better, focusing specifically on the {concept_category} concept.

Adapt your explanation to the player's level:
- If beginner (under 1200): Use simple language. Name specific pieces and squares. Explain what could happen in 1-2 moves. Avoid jargon.
- If intermediate (1200-1600): Use standard chess terms. Explain the positional idea behind the best move. Show 2-3 move consequences.
- If advanced (1600-2000): Discuss strategic themes. Compare candidate moves. Reference typical plans.
- If expert (2000+): Be concise. Focus on the nuance they likely missed. Assume they understand tactics and basic positional ideas.

Keep the explanation under 150 words.
"""

    if provider == "anthropic":
        from anthropic import Anthropic

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY to enable Anthropic explanations.")
        client = Anthropic(api_key=api_key)
        message = client.messages.create(
            model=model,
            max_tokens=300,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return message.content[0].text

    if provider == "openai":
        from openai import OpenAI

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY to enable OpenAI explanations.")
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=300,
        )
        return response.choices[0].message.content

    raise ValueError(f"Unsupported LLM provider: {provider!r}")


def _skill_tier(player_rating: int) -> str:
    if player_rating < 1200:
        return "beginner"
    if player_rating < 1600:
        return "intermediate"
    if player_rating < 2000:
        return "advanced"
    return "expert"


def _top_concepts(player_weaknesses: dict[str, float], n: int = 3) -> list[str]:
    if not player_weaknesses:
        return []
    # Weakness scores are ranked high-to-low; callers should pass
    # PlayerModel.get_weakness_scores() or another same-direction score.
    items = [(str(k), float(v)) for k, v in player_weaknesses.items()]
    items.sort(key=lambda kv: kv[1], reverse=True)
    return [k for k, _ in items[: int(n)]]
