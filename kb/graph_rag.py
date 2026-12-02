"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import Counter, deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import ENTITY_TYPES, canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


@lru_cache(maxsize=1)
def _retriever():
    """get_retriever() rebuilds every chunk and the BM25 index on each call, so build it once."""
    return get_retriever()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    # 1) entity / symbol labels named in the question, longest label first. A matched span is blanked
    #    out so that "map" does not also match inside "map mode".
    text = " " + re.sub(r"\s+", " ", question.lower()) + " "
    labels = []
    for n, d in g.nodes(data=True):
        if d.get("type") != "Symbol" and d.get("type") not in ENTITY_TYPES:
            continue
        key = canon(d.get("label", ""))
        if not key or (" " not in key and "." not in key and len(key) < 4):
            continue
        labels.append((len(key), key, n))

    found: list[str] = []
    for _, key, n in sorted(labels, reverse=True):
        pattern = r"(?<![\w.])" + re.escape(key) + r"(?![\w])"
        match = re.search(pattern, text)
        if match:
            text = text[:match.start()] + " " * (match.end() - match.start()) + text[match.end():]
            if n not in found:
                found.append(n)

    # 2) pages that BM25 ranks highest for the question
    for hit in _retriever().search(question, k_pages):
        page_id = f"page:{hit['slug']}"
        if page_id in g and page_id not in found:
            found.append(page_id)
    return found


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seed_set = {n for n in start if n in g}
    visited = set(seed_set)
    queue = deque((n, 0) for n in seed_set)
    edges: list[tuple] = []
    seen_edges: set[tuple] = set()
    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        if node not in seed_set and g.degree(node) > HUB_DEGREE:
            continue                              # hub: reached already, but do not walk through it
        incident = [(node, v, k, d) for _, v, k, d in g.out_edges(node, keys=True, data=True)]
        incident += [(u, node, k, d) for u, _, k, d in g.in_edges(node, keys=True, data=True)]
        for u, v, k, d in incident:
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, k) not in seen_edges:
                seen_edges.add((u, v, k))
                edges.append((u, v, d))
            other = v if u == node else u
            if other not in visited:
                visited.add(other)
                queue.append((other, depth + 1))
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    qtokens = set(tokenize(question))
    kept = [(u, v, d) for u, v, d in edges
            if d.get("layer") == "llm" or d.get("relation") in {"RELATED", "LINKS_TO", "MENTIONS"}]
    kept.sort(key=lambda e: -_edge_score(e[2], qtokens, g, e[0], e[1]))
    kept = kept[:MAX_FACTS]

    def cite(u: str, v: str, d: dict) -> str:
        if d.get("layer") == "llm":
            return d.get("source", "")
        for n in (u, v):
            if n.startswith("page:"):
                return n[len("page:"):]
        return d.get("source", "")

    lines, cited = [], Counter()
    for u, v, d in kept:
        slug = cite(u, v, d)
        if d.get("layer") == "llm":
            lines.append(f'{_label(g, u)} -[{d["relation"]}]-> {_label(g, v)}  [{slug}] "{d.get("evidence", "")}"')
        else:
            lines.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{slug}]")
        if slug:
            cited[slug] += 1

    reached = {n[len("page:"):] for n in nodes if n.startswith("page:")}
    top = [s for s, _ in sorted(((s, c) for s, c in cited.items() if s in reached),
                                key=lambda x: (-x[1], x[0]))][:MAX_PAGES]

    r = _retriever()
    scores = r.bm25.scores(tokenize(question))
    best: dict[str, int] = {}
    for i, c in enumerate(r.chunks):
        if c["slug"] in top and (c["slug"] not in best or scores[i] > scores[best[c["slug"]]]):
            best[c["slug"]] = i
    passages = [f"[{s}] {r.chunks[best[s]]['text']}" for s in top if s in best]

    context = ("Facts:\n" + ("\n".join(lines) or "(none)")
               + "\n\nPassages:\n" + ("\n\n".join(passages) or "(none)"))
    return context, top


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
