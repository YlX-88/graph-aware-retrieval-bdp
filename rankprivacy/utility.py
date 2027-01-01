"""Binary supporting-chunk metrics for already ordered, distinct slots."""

from math import fsum, log2
from operator import index

CUTOFFS = (10, 20, 50, 100)
METRICS = tuple(f"recall{k}" for k in CUTOFFS) + ("ndcg10",)


def _integer(value, minimum):
    try:
        number = index(value)
    except TypeError as exc:
        raise ValueError("expected an integer") from exc
    if isinstance(value, bool) or number < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return number


def _slots(values, size=None):
    slots = tuple(_integer(x, 0) for x in values)
    if size is not None and any(x >= size for x in slots):
        raise ValueError("slot outside candidate set")
    return slots


def _ranking(values, size=None):
    order = _slots(values, size)
    if len(set(order)) != len(order):
        raise ValueError("repeated slot in ranking")
    return order


def _recall(order, gold, k):
    return len(gold.intersection(order[:k])) / len(gold) if gold else 0.0


def _ndcg(order, gold, k):
    if not gold:
        return 0.0
    gain = fsum(1 / log2(r + 1) for r, x in enumerate(order[:k], 1) if x in gold)
    ideal = fsum(1 / log2(r + 1) for r in range(1, min(k, len(gold)) + 1))
    return gain / ideal


def recall_at_k(ranking, gold, k):
    """Fraction of distinct gold slots covered by the first k positions."""
    return _recall(_ranking(ranking), set(_slots(gold)), _integer(k, 1))


def ndcg_at_k(ranking, gold, k=10):
    """Binary nDCG with one-based ranks and zero for empty gold."""
    return _ndcg(_ranking(ranking), set(_slots(gold)), _integer(k, 1))


def query_metrics(paths, gold, n_candidates):
    """Mean Table 1 scores for one query and one or more length-100 orders."""
    size = _integer(n_candidates, 100)
    labels = set(_slots(gold, size))
    scores = []
    for path in paths:
        order = _ranking(path, size)
        if len(order) != 100:
            raise ValueError("expected exactly 100 ranked slots")
        row = {f"recall{k}": _recall(order, labels, k) for k in CUTOFFS}
        row["ndcg10"] = _ndcg(order, labels, 10)
        scores.append(row)
    return macro_average(scores)


def macro_average(query_scores):
    """Average the five metrics with equal weight per input row."""
    rows = list(query_scores)
    if not rows:
        raise ValueError("cannot average an empty workload")
    return {key: fsum(row[key] for row in rows) / len(rows) for key in METRICS}
