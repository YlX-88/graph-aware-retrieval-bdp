"""Rebuild a synthetic passage graph and evaluate one deletion.

The one-hop score is illustrative. No HippoRAG model or paper data are used.
Run from the repository root with python -B -m examples.graph_deletion.
"""
import json
import tempfile
from pathlib import Path

import numpy as np

from rankprivacy.adapter import write_pair
from rankprivacy.experiment import evaluate_bank
from rankprivacy.graph import (Evidence, Recognition, ScoreBank, Workload,
                               align_banks, score_neighbor)
from rankprivacy.privacy import count_events, summarize


class ToyGraph:
    """Passages are adjacent when they share a fact."""

    def __init__(self, passages, evidence):
        self.passage_node_keys = tuple(passages)
        self.fact_node_keys = tuple(sorted({f for v in evidence.values() for f in v.facts}))
        self.entity_node_keys = tuple(sorted({e for v in evidence.values() for e in v.entities}))
        facts = [set(evidence[p].facts) for p in self.passage_node_keys]
        self.adj = np.array([[i != j and bool(a & b) for j, b in enumerate(facts)]
                             for i, a in enumerate(facts)], dtype=float)
        self.incidence = np.array([[f in a for f in self.fact_node_keys] for a in facts],
                                  dtype=float)

    def get_fact_scores(self, question):
        return np.array([float(f == question) for f in self.fact_node_keys])

    def score(self, weights, selected):
        seeds = self.incidence[:, selected] @ weights[selected]
        return 0.5 * seeds + self.adj @ seeds

    def graph_search_with_fact_entities(self, question, cutoff, weights, triples, indices):
        values = self.score(weights, indices)
        order = np.argsort(-values, kind="stable")
        return order, values[order]


def candidates(graph, query_id, question):
    return dict(zip(graph.fact_node_keys, graph.get_fact_scores(question), strict=True))


def recognize(request):
    return Recognition(request, (request.fact_ids.index(request.question),))


def make_pair():
    links = {"A": ("x",), "B": ("x", "y"), "C": ("y", "z"),
             "D": ("z",), "E": ("x", "z")}
    facts = {f: ("source", "mentions", f) for f in "xyz"}
    evidence = {p: Evidence(keys, ("source", *keys)) for p, keys in links.items()}
    # 'hotpot' selects a seed convention and dtype only.
    data = Workload("hotpot", {"q0": "x", "q1": "y"}, {p: p for p in links})
    graph = ToyGraph(data.passages, evidence)
    rows = [graph.score(graph.get_fact_scores(q), [graph.fact_node_keys.index(q)])
            for q in data.queries.values()]
    base = ScoreBank(tuple(data.queries), tuple(data.passages), np.stack(rows))
    deleted = "B"
    neighbor = score_neighbor(data, deleted, evidence, facts, build=ToyGraph,
                              candidate_scores=candidates, recognize=recognize)
    return base, neighbor, deleted


def run():
    base, neighbor, deleted = make_pair()
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "pair.npz"
        write_pair(path, base, neighbor, deleted)
        f, r, direct = evaluate_bank(path, "hotpot", tau=0.35, rank=0, m=128, k=2)
    stats = summarize(count_events(f, r, direct, epsilon=1.0), f.shape[1])
    return dict(synthetic=True, deleted=deleted, q0_before=dict(zip(base.passage_ids,
                base.scores[0].tolist())), q0_after=dict(zip(neighbor.passage_ids,
                neighbor.scores[0].tolist())), query_count=len(f), samples_per_query=f.shape[1],
                tau=0.35, k=2, epsilon=1.0, **stats)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
