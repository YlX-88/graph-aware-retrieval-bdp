"""Experiments with external scores. These outputs are NOT the frozen paper banks."""
import numpy as np

from .graph import ScoreBank, align_banks, selection
from .privacy import count_events, evaluate, logits, sample, losses, summarize


def read_pair(path, dataset, rank, paper=False):
    with np.load(path, allow_pickle=False) as a:
        base = ScoreBank(a['query_ids'].tolist(), a['passage_ids'].tolist(), a['scores'])
        neighbor = ScoreBank(a['neighbor_queries'].tolist(), a['neighbor_ids'].tolist(),
                             a['neighbor_scores'])
        deleted = a['deleted'].item()
        slots = align_banks(base, neighbor, deleted)
    if paper:
        from .bank import SIZE, check_axes
        required = np.dtype('float32' if dataset == 'musique' else 'float64')
        if base.scores.dtype != required or neighbor.scores.dtype != required:
            raise ValueError(f"Paper score matrices for {dataset} require {required}")
        check_axes(dataset, base.query_ids, base.passage_ids)
        expected = selection(dataset, SIZE[dataset])[rank]
        if (base.scores.shape != (1000, SIZE[dataset]) or expected in slots):
            raise ValueError("Wrong workload size or protected passage")
    return base, neighbor, deleted, slots


def evaluate_bank(path, dataset, tau, rank, m=100, k=100, paper=False):
    base, neighbor, _, slots = read_pair(path, dataset, rank, paper)
    return evaluate_pair(base, neighbor, slots, dataset, tau, rank, m, k)


def evaluate_pair(base, neighbor, slots, dataset, tau, rank, m, k):
    out = [evaluate(x, y, slots, dataset, tau, rank, i, m, k)
           for i, (x, y) in enumerate(zip(base.scores, neighbor.scores, strict=True))]
    return tuple(np.stack(column) for column in zip(*out))


def demo():
    # A synthetic interaction: a surviving candidate changes when support is removed.
    base = np.array([.30, .45, .60, .20, .95, .10])
    survivor = np.array([0, 1, 2, 3, 5])
    neighbor = np.array([.30, .45, .13, .72, .10])
    tau = .35
    p, q = logits(base, tau), logits(neighbor, tau)
    paths = [sample(x, 'hotpot', tau, 0, 0, direction, 128, 2)
             for x, direction in [(p, 'forward'), (q, 'reverse')]]
    f, r, d = losses(p, q, survivor, *paths)
    c = count_events(f[None], r[None], d[None], 1.)
    return dict(synthetic=True, tau=tau, k=2, epsilon=1, per_direction=len(d),
                deleted_slot=4, first_forward=paths[0][0].tolist(),
                first_reverse_in_base=survivor[paths[1][0]].tolist(),
                infinite_forward=int(d.sum()), **summarize(c, len(d)))


def utility_order(scores, dataset, tau, query_id, sample_index):
    """One base-only utility list. Do not reuse the directional privacy streams."""
    from .bank import GRID
    from .privacy import _seed

    streams = {'musique': (20260913, (0, 1, 2)), '2wiki': (20260918, (21, 31, 32)),
               'hotpot': (20260918, (40, 41, 51))}
    if (dataset not in streams or tau not in GRID[dataset] or not query_id
            or not isinstance(sample_index, int) or not 0 <= sample_index < 100
            or len(scores) < 100):
        raise ValueError("Invalid utility workload")
    seed, indices = streams[dataset]
    ti = indices[GRID[dataset].index(tau)]
    rng = np.random.default_rng(_seed(f'{seed}|{ti}|{query_id}|{sample_index}'))
    noisy = logits(scores, tau) + rng.gumbel(size=len(scores))
    return np.argsort(noisy)[::-1][:100]
