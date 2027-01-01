"""Independent offline runs. The published aggregate tables are never read here."""
import json
import math
from pathlib import Path

import numpy as np

from .bank import GRID, paper_config
from .experiment import evaluate_pair, read_pair, utility_order
from .graph import ScoreBank
from .privacy import count_events, summarize
from .utility import macro_average, query_metrics


def _integer(value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected an integer >= {minimum}")
    return value


def batch(manifest, *, paper=False):
    """Pool matched tasks by query. Never combine different samples or temperatures."""
    manifest = Path(manifest)
    data = json.loads(manifest.read_text(encoding='utf-8'))
    ds, tau = data['dataset'], data['tau']
    k, m = (_integer(data[key], 1) for key in ('k', 'samples'))
    if ds not in GRID or type(tau) not in (int, float) or not math.isfinite(tau) or tau <= 0:
        raise ValueError('Unknown stream family or invalid retrieval temperature')
    tasks = data['tasks']
    if not isinstance(tasks, list) or not tasks:
        raise ValueError('At least one deletion is required')
    ranks = [_integer(task['rank'], 0) for task in tasks]
    if len(set(ranks)) != len(tasks):
        raise ValueError('Duplicate deletion task')
    if paper:
        cfg = paper_config(ds, tau)
        required = list(range(cfg['first_rank'], cfg['first_rank'] + cfg['ranks']))
        if k != cfg['k'] or m != cfg['samples'] or ranks != required:
            raise ValueError('Incorrect paper task schedule, k or sample count')
    epsilons = (0.5, 1.0, 2.0, 5.0)
    totals = {}
    reference = None
    seen = set()
    for task in tasks:
        rank = task['rank']
        base, other, deleted, slots = read_pair(manifest.parent / task['path'], ds, rank, paper)
        if deleted in seen:
            raise ValueError('Same deleted passage appears in multiple tasks')
        seen.add(deleted)
        if reference is None:
            reference = base
            totals = {e: np.zeros((len(base.query_ids), 4), dtype=np.int64) for e in epsilons}
        elif (reference.query_ids != base.query_ids or reference.passage_ids != base.passage_ids
              or reference.scores.dtype != base.scores.dtype
              or not np.array_equal(reference.scores, base.scores)):
            raise ValueError('The full-corpus matrix or axes changed between tasks')
        f, r, mask = evaluate_pair(base, other, slots, ds, tau, rank, m, k)
        for epsilon in epsilons:
            totals[epsilon] += count_events(f, r, mask, epsilon)
        del base, other, f, r, mask
    draws = m * len(tasks)
    risks = totals[1.0][:, :2].max(axis=1) / draws
    results = []
    for epsilon, c in totals.items():
        counts = dict(zip(('forward', 'reverse', 'direct', 'residual'),
                          c.sum(axis=0).tolist(), strict=True))
        results.append(dict(epsilon=epsilon, counts=counts, **summarize(c, draws)))
    return dict(source='independent-score-pairs', dataset=ds, tau=tau, k=k,
                paper_schedule_checked=paper, queries=len(risks), tasks=len(tasks),
                samples=m, draws_per_direction=draws * len(risks), estimates=results,
                query_risk_at_epsilon_1=dict(median=float(np.median(risks)),
                                             maximum=float(np.max(risks)),
                                             coverage_015=float(np.mean(risks <= 0.015))))


def utility(path, *, dataset=None, tau=None):
    """Recompute means for one method from saved rankings or original graph scores."""
    with np.load(path, allow_pickle=False) as data:
        ids = data['query_ids'].tolist()
        passages = data['passage_ids'].tolist()
        gold = data['gold']
        # Share the score bank's axis and duplicate-ID checks without reading labels as scores.
        if gold.dtype != np.bool_ or gold.ndim != 2:
            raise ValueError('Expected a query-by-passage boolean gold matrix')
        axes = ScoreBank(ids, passages, gold.view(np.uint8))
        q, n = gold.shape
        if n < 100:
            raise ValueError('Table 1 requires at least 100 candidates')
        if (dataset is None) != (tau is None):
            raise ValueError('Supply both dataset and temperature to sample from scores')
        if dataset is None:
            rankings = data['rankings']
            if (rankings.ndim != 3 or rankings.shape[0] != q or rankings.shape[2] != 100
                    or rankings.shape[1] < 1 or rankings.dtype.kind not in "iu"):
                raise ValueError('Expected integer rankings of shape (queries, repetitions, 100)')
            repetitions = rankings.shape[1]
            def paths(i):
                return rankings[i]
            mode = 'stored-rankings'
        else:
            if dataset not in GRID or tau not in GRID[dataset]:
                raise ValueError('Unsupported utility stream')
            base = ScoreBank(axes.query_ids, axes.passage_ids, data['scores'])
            repetitions = 100
            def paths(i):
                return (utility_order(base.scores[i], dataset, tau, base.query_ids[i], j)
                        for j in range(repetitions))
            mode = 'resampled-base-scores'
        means = macro_average(query_metrics(paths(i), np.flatnonzero(gold[i]), n)
                              for i in range(q))
    return dict(source=mode, dataset=dataset, tau=tau, queries=q, repetitions=repetitions, **means)
