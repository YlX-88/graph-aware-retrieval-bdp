"""Frozen workload and exact-support adapters. No retriever is imported here."""

import hashlib
from dataclasses import dataclass
from numbers import Integral

import numpy as np


_SIZES = {"musique": 11656, "2wiki": 6119, "hotpot": 9811}


def _keys(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("Expected an ordered collection of keys")
    keys = tuple(values)
    if (not keys or any(not isinstance(k, str) or not k for k in keys)
            or len(set(keys)) != len(keys)):
        raise ValueError("Expected unique, nonempty string keys")
    return keys


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, bool)


@dataclass(frozen=True)
class Workload:
    dataset: str
    queries: dict[str, str]
    passages: dict[str, str]


def prepare_workload(dataset, queries, corpus, *, frozen=True):
    """Convert decoded reproduction rows without reordering or text cleanup."""
    if dataset not in _SIZES:
        raise ValueError("Unknown dataset")
    field = "id" if dataset == "musique" else "_id"
    questions = {}
    passages = {}
    for row in queries:
        key, question = row[field], row["question"]
        if key in questions or not isinstance(question, str) or not question:
            raise ValueError("Duplicate query key or invalid question")
        questions[key] = question
    for row in corpus:
        document = "\n".join((row["title"], row["text"]))
        # Compatibility with the passage store, not an integrity check.
        key = "chunk-" + hashlib.md5(document.encode(), usedforsecurity=False).hexdigest()
        if key in passages:
            raise ValueError("Duplicate passage key")
        passages[key] = document
    _keys(questions)
    _keys(passages)
    if frozen and (len(questions) != 1000 or len(passages) != _SIZES[dataset]):
        raise ValueError("Unexpected frozen workload size")
    return Workload(dataset, questions, passages)


def selection(dataset, size, count=100):
    """Map historical deletion task numbers to zero-based corpus columns."""
    if (dataset not in _SIZES or not _integer(size) or not _integer(count)
            or not 0 < count <= size):
        raise ValueError("Invalid selection parameters")
    if dataset == "musique":
        rng = np.random.Generator(np.random.PCG64(20260913))
        return dict(enumerate(rng.permutation(size)[:count].tolist(), 1))

    selected = {}
    used = set()
    for rank in range(count):
        digest = hashlib.sha256(f"20260918|del|{rank}".encode()).digest()
        slot = int.from_bytes(digest[:8], "big") % size
        while slot in used:
            slot = (slot + 1) % size
        selected[rank] = slot
        used.add(slot)
    return selected


def delete_passage(passages, deleted):
    """Return a separate ordered mapping with exactly one passage removed."""
    if deleted not in passages or len(passages) < 2:
        raise ValueError("Need one known deletion and nonempty survivors")
    return {key: doc for key, doc in passages.items() if key != deleted}


@dataclass(frozen=True)
class ScoreBank:
    """Raw scores in query-by-passage order; no padding or normalization."""

    query_ids: tuple[str, ...]
    passage_ids: tuple[str, ...]
    scores: np.ndarray

    def __post_init__(self):
        queries, passages = _keys(self.query_ids), _keys(self.passage_ids)
        matrix = np.asarray(self.scores)
        if (matrix.shape != (len(queries), len(passages)) or matrix.dtype.kind not in "iuf"
                or not np.isfinite(matrix).all()):
            raise ValueError("Expected a finite real matrix matching both axes")
        object.__setattr__(self, "query_ids", queries)
        object.__setattr__(self, "passage_ids", passages)
        object.__setattr__(self, "scores", matrix)


def align_banks(base, neighbor, deleted, *, workload=None):
    """Check axes and return the neighbor-to-base column map, never sliced scores."""
    if workload is not None and (tuple(workload.queries) != base.query_ids
                                 or tuple(workload.passages) != base.passage_ids):
        raise ValueError("Base axes differ from input order")
    if base.query_ids != neighbor.query_ids or deleted not in base.passage_ids:
        raise ValueError("Query order or deletion mismatch")
    slot = base.passage_ids.index(deleted)
    if neighbor.passage_ids != base.passage_ids[:slot] + base.passage_ids[slot + 1:]:
        raise ValueError("Expected ordered, exact survivor columns")
    return np.delete(np.arange(len(base.passage_ids), dtype=np.int64), slot)


@dataclass(frozen=True)
class Evidence:
    """Canonical per-passage keys derived externally from frozen extractions."""

    facts: tuple[str, ...]
    entities: tuple[str, ...]


@dataclass(frozen=True)
class Request:
    query_id: str
    question: str
    fact_ids: tuple[str, ...]
    triples: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True)
class Recognition:
    """Successful response bound to the current ordered request."""

    request: Request
    positions: tuple[int, ...]
    valid_empty: bool = False


def _vector(values, length):
    x = np.asarray(values)
    if x.shape != (length,) or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Expected one finite score for every key")
    return x


def top_facts(dataset, candidate_scores):
    """Order raw fact similarities in frozen survivor store order."""
    keys = _keys(candidate_scores)
    scores = _vector(list(candidate_scores.values()), len(keys))
    if dataset == "musique":
        if scores.dtype.kind != "f":
            scores = scores.astype(np.float64)
        span = np.ptp(scores)
        scaled = (scores - scores.min()) / span if span else np.ones_like(scores)
        order = np.argsort(scaled)[-5:][::-1]
    elif dataset in ("2wiki", "hotpot"):
        order = np.argsort(-scores.astype(np.float64), kind="stable")[:5]
    else:
        raise ValueError("Unknown dataset")
    return tuple(keys[i] for i in order)


def _selected(request, response):
    if not isinstance(response, Recognition) or response.request != request:
        raise ValueError("Failed or mismatched Recognition")
    positions = response.positions
    if (not isinstance(positions, tuple) or not isinstance(response.valid_empty, bool)
            or response.valid_empty != (len(positions) == 0)
            or any(not _integer(i) or not 0 <= i < len(request.fact_ids) for i in positions)
            or len(set(positions)) != len(positions)):
        raise ValueError("Invalid Recognition positions or empty status")
    return [request.fact_ids[i] for i in positions]


def _scatter(result, n):
    ids, values = result
    slots = np.asarray(ids)
    if (slots.shape != (n,) or slots.dtype.kind not in "iu"
            or not np.array_equal(np.sort(slots), np.arange(n))):
        raise ValueError("Retriever must return each local passage slot exactly once")
    row = np.empty(n, dtype=np.float64)
    row[slots] = _vector(values, n)
    return row


def score_neighbor(data, deleted, evidence, facts, *, build, candidate_scores, recognize):
    """Drive one independently prepared neighbor. See the graph guide for hook contracts."""
    passages = delete_passage(data.passages, deleted)
    if not passages.keys() <= evidence.keys():
        raise ValueError("Missing survivor evidence")
    kept = {key: evidence[key] for key in passages}
    live_facts = {f for doc in kept.values() for f in doc.facts}
    live_entities = {e for doc in kept.values() for e in doc.entities}
    if not live_facts <= facts.keys():
        raise ValueError("Missing survivor fact content")
    triples = {}
    for key in live_facts:
        value = facts[key]
        if (not isinstance(value, (tuple, list)) or len(value) != 3
                or not all(isinstance(part, str) for part in value)):
            raise ValueError("Expected a subject, relation and object as strings")
        triples[key] = tuple(value)

    passage_ids = tuple(passages)
    rag = build(passages, kept)
    fact_keys = _keys(rag.fact_node_keys)
    if (_keys(rag.passage_node_keys) != passage_ids or set(fact_keys) != live_facts
            or set(_keys(rag.entity_node_keys)) != live_entities):
        raise ValueError("Prepared state does not match survivor support")
    fact_slots = {key: i for i, key in enumerate(fact_keys)}
    dtype = np.float32 if data.dataset == "musique" else np.float64
    scores = np.empty((len(data.queries), len(passage_ids)), dtype=dtype)
    for i, (qid, question) in enumerate(data.queries.items()):
        similarities = candidate_scores(rag, qid, question)
        if similarities.keys() != live_facts:
            raise ValueError("Candidate space differs from survivor facts")
        ids = top_facts(data.dataset, similarities)
        request = Request(qid, question, ids, tuple(triples[f] for f in ids))
        selected = _selected(request, recognize(request))
        if selected:
            # Candidate order need not match the prepared index's fact rows.
            weights = _vector(rag.get_fact_scores(question), len(fact_keys))
            result = rag.graph_search_with_fact_entities(
                question, 5, weights, [triples[f] for f in selected],
                [fact_slots[f] for f in selected],
            )
        else:
            result = rag.dense_passage_retrieval(question)
        scores[i] = _scatter(result, len(passage_ids))
    return ScoreBank(tuple(data.queries), passage_ids, scores)
