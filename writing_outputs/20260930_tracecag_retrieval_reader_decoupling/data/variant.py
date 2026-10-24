"""Experimental TRACE-CAG graph ranker. Reuses the production helpers so only
the graph_score definition and its weight differ from the shipped ranker."""
from __future__ import annotations
from typing import Any, Dict

from api.services.trace_cag.benchmark.ranking import (
    _anchor_coverage_score, _anchor_title_exact_score, _build_candidate_graph,
    _extract_query_anchors, _lexical_overlap_score, _normalize_score_map,
    _question_title_phrase_score, _title_token_recall_score, _token_overlap_count,
)


def base_scores_of(question: str, candidates: list[Dict[str, Any]]) -> dict[str, float]:
    anchors = _extract_query_anchors(question)
    out: dict[str, float] = {}
    for candidate in candidates:
        item_id = str(candidate["item_id"])
        title = str(candidate.get("title") or item_id)
        text = str(candidate.get("text") or "")
        title_score = _lexical_overlap_score(question, title)
        body_score = _lexical_overlap_score(question, text)
        title_overlap = _token_overlap_count(question, title)
        title_prior = min(1.0, title_score + (0.12 * min(title_overlap, 3)))
        anchor_coverage = _anchor_coverage_score(anchors, title, text)
        anchor_title_exact = _anchor_title_exact_score(anchors, title)
        title_token_recall = _title_token_recall_score(question, title)
        title_phrase = _question_title_phrase_score(question, title)
        out[item_id] = max(
            body_score,
            (0.55 * body_score) + (0.45 * title_score),
            (0.70 * title_prior) + (0.30 * body_score),
            (0.65 * body_score) + (0.20 * title_prior) + (0.15 * anchor_coverage),
            (0.55 * body_score) + (0.20 * title_prior) + (0.10 * anchor_coverage) + (0.15 * anchor_title_exact),
            (0.46 * body_score) + (0.16 * title_prior) + (0.14 * anchor_coverage) + (0.14 * title_token_recall) + (0.10 * title_phrase),
            (0.34 * body_score) + (0.14 * title_prior) + (0.20 * title_token_recall) + (0.18 * anchor_title_exact) + (0.14 * title_phrase),
            (0.30 * body_score) + (0.18 * title_prior) + (0.22 * title_phrase) + (0.16 * title_token_recall) + (0.14 * anchor_coverage),
        )
    return out


def multihop_graph_scores(candidates, base, adjacency, *, hops: int, decay: float,
                          n_seeds: int, degree_weight: float) -> dict[str, float]:
    """Bridge reachability over `hops` edges instead of one.

    The shipped graph_score only inspects direct adjacency from the top-2
    lexical seeds, so it can express a 1-hop bridge and nothing further. MuSiQue
    questions are 2-4 hops, which is where it loses to the memory ranker's
    2-round diffusion. Propagation keeps max (best path), not sum, so the value
    stays "strength of the best bridge" rather than becoming a degree count.
    """
    degree = {i: (sum(n.values()) / max(len(candidates) - 1, 1)) for i, n in adjacency.items()}
    seeds = sorted(base, key=lambda i: base[i], reverse=True)[:n_seeds]

    reach = {i: 0.0 for i in base}
    frontier = {s: base.get(s, 0.0) for s in seeds}
    for i, v in frontier.items():
        reach[i] = max(reach[i], v)
    for _ in range(hops):
        nxt: dict[str, float] = {}
        for src, weight in frontier.items():
            for dst, edge in adjacency.get(src, {}).items():
                value = weight * edge * decay
                if value > nxt.get(dst, 0.0):
                    nxt[dst] = value
        frontier = {i: v for i, v in nxt.items() if v > reach.get(i, 0.0)}
        for i, v in frontier.items():
            reach[i] = v
    return {i: ((1 - degree_weight) * reach.get(i, 0.0)) + (degree_weight * degree.get(i, 0.0)) for i in base}


def rank(question: str, candidates: list[Dict[str, Any]], *, hops: int, decay: float,
         n_seeds: int, degree_weight: float, graph_weight: float,
         memory_weight: float) -> list[Dict[str, Any]]:
    if not candidates:
        return []
    anchors = _extract_query_anchors(question)
    base = base_scores_of(question, candidates)
    adjacency = _build_candidate_graph(candidates)
    graph = multihop_graph_scores(candidates, base, adjacency, hops=hops, decay=decay,
                                  n_seeds=n_seeds, degree_weight=degree_weight)

    memory = _normalize_score_map(base)
    for _ in range(2):
        prop = {i: 0.15 * memory.get(i, 0.0) for i in memory}
        for src, neighbours in adjacency.items():
            if not neighbours:
                continue
            total = sum(neighbours.values()) or 1.0
            shared = 0.85 * memory.get(src, 0.0)
            for dst, edge in neighbours.items():
                prop[dst] = prop.get(dst, 0.0) + shared * (edge / total)
        memory = _normalize_score_map(prop)

    out = []
    for candidate in candidates:
        item_id = str(candidate["item_id"])
        title = str(candidate.get("title") or item_id)
        text = str(candidate.get("text") or "")
        title_overlap = _token_overlap_count(question, title)
        final = (
            base[item_id]
            + (graph_weight * graph.get(item_id, 0.0))
            + (memory_weight * memory.get(item_id, 0.0))
            + (0.06 * min(1.0, title_overlap / 3.0))
            + (0.05 * _anchor_coverage_score(anchors, title, text))
            + (0.03 * _anchor_title_exact_score(anchors, title))
            + (0.03 * _title_token_recall_score(question, title))
        )
        phrase = _question_title_phrase_score(question, title)
        final += 0.04 if phrase >= 0.9 else (0.03 if phrase >= 0.6 else 0.01 * phrase)
        if title_overlap >= 2:
            final += 0.08
        if title_overlap >= 3:
            final += 0.05
        enriched = dict(candidate)
        enriched.update(vec_sim=base[item_id], graph_score=graph.get(item_id, 0.0),
                        memory_score=memory.get(item_id, 0.0), fusion_score=final)
        out.append(enriched)
    return out


def rank_memory(question: str, candidates: list[Dict[str, Any]], *, rounds: int,
                restart: float, base_weight: float, memory_weight: float) -> list[Dict[str, Any]]:
    """Tunable HippoRAG proxy. The baseline gets the same tuning budget as the
    method under test — otherwise a win is just unequal effort."""
    if not candidates:
        return []
    anchors = _extract_query_anchors(question)
    base = base_scores_of(question, candidates)
    adjacency = _build_candidate_graph(candidates)
    memory = _normalize_score_map(base)
    for _ in range(rounds):
        prop = {i: restart * memory.get(i, 0.0) for i in memory}
        for src, neighbours in adjacency.items():
            if not neighbours:
                continue
            total = sum(neighbours.values()) or 1.0
            shared = (1.0 - restart) * memory.get(src, 0.0)
            for dst, edge in neighbours.items():
                prop[dst] = prop.get(dst, 0.0) + shared * (edge / total)
        memory = _normalize_score_map(prop)
    out = []
    for candidate in candidates:
        item_id = str(candidate["item_id"])
        title = str(candidate.get("title") or item_id)
        text = str(candidate.get("text") or "")
        final = ((base_weight * base[item_id]) + (memory_weight * memory.get(item_id, 0.0))
                 + (0.10 * min(1.0, _token_overlap_count(question, title) / 3.0))
                 + (0.08 * _anchor_coverage_score(anchors, title, text)))
        if _token_overlap_count(question, title) >= 2:
            final += 0.08
        if _token_overlap_count(question, title) >= 3:
            final += 0.05
        enriched = dict(candidate)
        enriched.update(vec_sim=base[item_id], memory_score=memory.get(item_id, 0.0), fusion_score=final)
        out.append(enriched)
    return out
