"""Optional interface to an externally configured HippoRAG retriever.

This module never constructs a model on import. Calling export_pairs with a
live factory can incur model charges and transmit your inputs to its provider.
A fresh provider run is a new experiment, not the frozen reference run.
"""
import json
import math
from pathlib import Path

import numpy as np

from .bank import GRID
from .graph import ScoreBank, align_banks, delete_passage


def full_scores(retriever, queries, passages, *, dtype, batch_size=1):
    """Index this state and scatter query results back into corpus order."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive query batch size")
    texts = list(passages.values())
    if not texts or not queries or len(set(texts)) != len(texts):
        raise ValueError("Need queries and distinguishable passage texts")
    columns = {text: j for j, text in enumerate(texts)}
    questions = list(queries.values())
    scores = np.empty((len(questions), len(texts)), dtype=dtype)
    retriever.index(docs=texts.copy())
    for start in range(0, len(questions), batch_size):
        asked = questions[start:start + batch_size]
        results = retriever.retrieve(queries=asked.copy(), num_to_retrieve=len(texts))
        for i, (question, row) in enumerate(zip(asked, results, strict=True), start):
            if row.question != question:
                raise ValueError("The retriever changed query order or text")
            docs = tuple(row.docs)
            values = np.asarray(row.doc_scores)
            if (len(docs) != len(texts) or set(docs) != set(texts)
                    or values.shape != (len(texts),) or values.dtype.kind not in "iuf"
                    or not np.isfinite(values).all()):
                raise ValueError("One score per exact input passage is required")
            scores[i, [columns[t] for t in docs]] = values
    return ScoreBank(tuple(queries), tuple(passages), scores)


def write_pair(path, base, neighbor, deleted):
    """Save both raw matrices with their ID axes, refusing to overwrite."""
    align_banks(base, neighbor, deleted)
    with Path(path).open("xb") as stream:
        np.savez(stream, query_ids=base.query_ids, neighbor_queries=neighbor.query_ids,
                 passage_ids=base.passage_ids, neighbor_ids=neighbor.passage_ids,
                 deleted=deleted, scores=base.scores, neighbor_scores=neighbor.scores)


def export_pairs(data, tasks, factory, folder, *, tau, k=100, samples=100, batch_size=1):
    """Use a new provider for each corpus. tasks maps task numbers to base slots."""
    n = len(data.passages)
    if (data.dataset not in GRID or not tasks or not data.queries or not math.isfinite(tau)
            or tau <= 0 or any(type(x) is not int or x < 1 for x in (samples, batch_size, k))
            or n < 3 or k >= n or len(set(tasks.values())) != len(tasks)
            or any(type(i) is not int or i < 0 or type(j) is not int or not 0 <= j < n
                   for i, j in tasks.items())):
        raise ValueError("Invalid dimensions, task schedule or sampling parameters")
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    dtype = np.float32 if data.dataset == 'musique' else np.float64

    def compute(name, passages):
        directory = root / "indices" / name
        directory.mkdir(parents=True, exist_ok=False)
        rag = factory(directory)
        return full_scores(rag, data.queries, passages, dtype=dtype, batch_size=batch_size)

    base = compute("base", data.passages)
    records = []
    for rank, slot in sorted(tasks.items()):
        deleted = base.passage_ids[slot]
        other = compute(f"delete-{rank}", delete_passage(data.passages, deleted))
        path = root / f"pair-{rank}.npz"
        write_pair(path, base, other, deleted)
        records.append(dict(rank=rank, path=path.name))
        del other
    manifest = root / "tasks.json"
    with manifest.open("x", encoding="utf-8") as stream:
        json.dump(dict(dataset=data.dataset, tau=tau, k=k, samples=samples,
                       tasks=records), stream, indent=2)
    return manifest
