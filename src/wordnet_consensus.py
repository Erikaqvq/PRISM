"""Ground LLM concept guesses to WordNet and build a consensus path."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Any


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    value = value.lower().replace("_", " ")
    value = re.sub(r"[^a-z0-9\s-]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def singular_forms(term: str) -> list[str]:
    tokens = term.split()
    if not tokens:
        return []
    forms = [term]
    last = tokens[-1]
    endings = []
    if last.endswith("ies") and len(last) > 4:
        endings.append(last[:-3] + "y")
    if last.endswith("es") and len(last) > 4:
        endings.append(last[:-2])
    if last.endswith("s") and not last.endswith("ss") and len(last) > 3:
        endings.append(last[:-1])
    for ending in endings:
        forms.append(" ".join([*tokens[:-1], ending]))
    return list(dict.fromkeys(forms))


def candidate_terms(raw_guess: str, *, max_terms: int) -> list[str]:
    norm = normalize_text(raw_guess)
    if not norm:
        return []
    terms: list[str] = []

    def add(term: str) -> None:
        for form in singular_forms(normalize_text(term)):
            if form and form not in terms:
                terms.append(form)

    add(norm)
    add(norm.replace("-", " "))
    tokens = [tok for tok in norm.split() if tok not in {"a", "an", "the", "of", "with", "and"}]
    for size in range(min(4, len(tokens)), 0, -1):
        add(" ".join(tokens[-size:]))
    for token in reversed(tokens):
        add(token)
    return terms[:max_terms]


def synset_label(synset: Any) -> str:
    lemmas = synset.lemmas()
    return str(lemmas[0]).replace("_", " ") if lemmas else str(synset.id)


def choose_first_noun_synset(wordnet: Any, term: str, *, pos: str) -> Any | None:
    synsets = wordnet.synsets(term, pos=pos)
    return synsets[0] if synsets else None


def ground_guess(
    raw_guess: str,
    wordnet: Any,
    *,
    pos: str,
    max_terms: int,
) -> dict[str, Any]:
    """Map one raw guess to the first available noun synset."""
    norm = normalize_text(raw_guess)
    for term in candidate_terms(norm, max_terms=max_terms):
        synset = choose_first_noun_synset(wordnet, term, pos=pos)
        if synset is not None:
            return {
                "guess": raw_guess,
                "normalized_guess": norm,
                "matched_term": term,
                "mapped": True,
                "synset": synset.id,
                "label": synset_label(synset),
            }
    return {
        "guess": raw_guess,
        "normalized_guess": norm,
        "matched_term": "",
        "mapped": False,
        "synset": "",
        "label": "",
    }


def ground_guesses(
    guesses: list[str],
    wordnet: Any,
    *,
    pos: str = "n",
    max_terms: int = 10,
) -> list[dict[str, Any]]:
    return [ground_guess(guess, wordnet, pos=pos, max_terms=max_terms) for guess in guesses]


def merge_synsets_by_frequency(
    grounded: list[dict[str, Any]],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    counts = Counter(row["synset"] for row in grounded if row.get("mapped") and row.get("synset"))
    examples: dict[str, dict[str, Any]] = {}
    for row in grounded:
        sid = row.get("synset")
        if sid and sid not in examples:
            examples[sid] = row
    ranked = sorted(counts.items(), key=lambda item: (-item[1], examples[item[0]].get("label", ""), item[0]))
    return [
        {
            "synset": sid,
            "label": examples[sid].get("label", ""),
            "frequency": freq,
            "supporting_guesses": [row["guess"] for row in grounded if row.get("synset") == sid],
        }
        for sid, freq in ranked[:top_k]
    ]


def longest_hypernym_path(wordnet: Any, synset_id: str) -> list[dict[str, Any]]:
    synset = wordnet.synset(synset_id)
    paths = []
    for path in synset.hypernym_paths():
        root_to_leaf = list(reversed(path)) + [synset]
        paths.append(root_to_leaf)
    if not paths:
        paths = [[synset]]
    best = max(paths, key=lambda nodes: (len(nodes), [node.id for node in nodes]))
    return [
        {"depth": depth, "synset": node.id, "label": synset_label(node)}
        for depth, node in enumerate(best)
    ]


def build_consensus_path(
    candidate_synsets: list[dict[str, Any]],
    wordnet: Any,
    *,
    threshold: float,
    fallback_to_root: bool,
) -> dict[str, Any]:
    """Build the node-wise majority path and retain its reliable prefix."""
    paths = [
        longest_hypernym_path(wordnet, row["synset"])
        for row in candidate_synsets
        if row.get("synset")
    ]
    denominator = max(len(paths), 1)
    consensus: list[dict[str, Any]] = []
    active = list(range(len(paths)))
    depth_idx = 0
    while active:
        counts: Counter[tuple[str, str]] = Counter()
        for idx in active:
            path = paths[idx]
            if depth_idx < len(path):
                node = path[depth_idx]
                counts[(node["synset"], node["label"])] += 1
        if not counts:
            break
        (sid, label), votes = max(counts.items(), key=lambda item: (item[1], item[0][1], item[0][0]))
        consensus.append(
            {
                "depth": depth_idx,
                "synset": sid,
                "label": label,
                "votes": votes,
                "confidence": votes / denominator,
                "vote_detail": [
                    {"synset": node_sid, "label": node_label, "votes": node_votes, "confidence": node_votes / denominator}
                    for (node_sid, node_label), node_votes in counts.most_common()
                ],
            }
        )
        active = [
            idx
            for idx in active
            if depth_idx < len(paths[idx]) and paths[idx][depth_idx]["synset"] == sid
        ]
        depth_idx += 1

    selected = []
    for node in consensus:
        if float(node["confidence"]) >= threshold:
            selected.append(node)
        else:
            break
    if not selected and fallback_to_root and consensus:
        selected = [consensus[0]]
    return {
        "consensus_path": consensus,
        "selected_path": selected,
        "selected_synset": selected[-1]["synset"] if selected else "",
        "selected_label": selected[-1]["label"] if selected else "",
        "selected_depth": selected[-1]["depth"] if selected else "",
        "threshold": threshold,
        "n_candidate_paths": len(paths),
    }
