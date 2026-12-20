"""Build prompt text for the semantic LLM steps."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "hyperparameters.json"
DEFAULT_CONCEPT_TEMPLATE = Path(__file__).resolve().parents[1] / "prompts" / "concept_proposal_prompt_v1.txt"
DEFAULT_CAPTION_TEMPLATE = Path(__file__).resolve().parents[1] / "prompts" / "caption_synthesis_prompt_v1.txt"


def load_hyperparameters(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def select_active_attributes(
    attributes: list[dict[str, Any]],
    *,
    score_threshold: float,
    attribute_number_limit: int,
    fallback_attribute_number: int,
) -> list[dict[str, Any]]:
    """Select active attributes by threshold and rank, with a top-k fallback."""
    ranked = sorted(
        attributes,
        key=lambda item: (-float(item.get("score", 0.0)), str(item.get("description", ""))),
    )
    selected = [item for item in ranked if float(item.get("score", 0.0)) >= score_threshold]
    if not selected:
        selected = ranked[:fallback_attribute_number]
    return selected[:attribute_number_limit]


def render_attribute_evidence(
    attributes: list[dict[str, Any]],
    *,
    include_scores: bool,
    include_examples: bool,
) -> str:
    lines: list[str] = []
    for idx, item in enumerate(attributes, start=1):
        parts = [f"Description: {item['description']}"]
        if include_scores and "score" in item:
            parts.append(f"score={float(item['score']):.3f}")
        examples = str(item.get("representative_examples", "")).strip()
        if include_examples and examples:
            parts.append(f"example anchors={examples}")
        lines.append(f"{idx}. " + "; ".join(parts))
    return "\n".join(lines)


def build_concept_proposal_prompt(
    attributes: list[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    template_path: Path = DEFAULT_CONCEPT_TEMPLATE,
) -> str:
    """Render the first LLM prompt: EEG attribute evidence to concept guesses."""
    cfg = (config or load_hyperparameters())["concept_proposal"]
    selected = select_active_attributes(
        attributes,
        score_threshold=float(cfg["attribute_score_threshold"]),
        attribute_number_limit=int(cfg["attribute_number_limit"]),
        fallback_attribute_number=int(cfg["fallback_attribute_number"]),
    )
    block = render_attribute_evidence(
        selected,
        include_scores=bool(cfg["include_attribute_scores"]),
        include_examples=bool(cfg["include_representative_examples"]),
    )
    template = template_path.read_text(encoding="utf-8")
    return template.format(
        candidate_count=int(cfg["candidate_count_per_call"]),
        attribute_evidence_block=block,
    )


def render_caption_clues(
    *,
    selected_wordnet_path: list[dict[str, Any]],
    feature_attributes: list[dict[str, Any]],
    max_feature_clues: int,
    include_parent_node: bool,
) -> str:
    clues: list[str] = []
    if selected_wordnet_path:
        deepest = selected_wordnet_path[-1]
        label = str(deepest.get("label", "")).strip()
        parent_label = ""
        if include_parent_node and len(selected_wordnet_path) >= 2:
            parent_label = str(selected_wordnet_path[-2].get("label", "")).strip()
        if label and parent_label and label != parent_label:
            clues.append(f"The main subject of the picture is {label}/{parent_label}.")
        elif label:
            clues.append(f"The main subject of the picture is {label}.")
    for item in feature_attributes[:max_feature_clues]:
        description = str(item.get("description", "")).strip()
        if description:
            clues.append(description)
    return "\n".join(f"{idx}. {clue}" for idx, clue in enumerate(clues, start=1))


def build_caption_synthesis_prompt(
    *,
    selected_wordnet_path: list[dict[str, Any]],
    feature_attributes: list[dict[str, Any]],
    config: dict[str, Any] | None = None,
    template_path: Path = DEFAULT_CAPTION_TEMPLATE,
) -> str:
    """Render the second LLM prompt: consensus hierarchy plus features to caption."""
    cfg = (config or load_hyperparameters())["caption_synthesis"]
    clues = render_caption_clues(
        selected_wordnet_path=selected_wordnet_path,
        feature_attributes=feature_attributes,
        max_feature_clues=int(cfg["max_feature_clues"]),
        include_parent_node=bool(cfg["include_parent_node"]),
    )
    return template_path.read_text(encoding="utf-8").format(clues=clues)
