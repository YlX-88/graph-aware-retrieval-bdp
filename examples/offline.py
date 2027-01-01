"""Create small, deterministic inputs for every independent offline command."""
import argparse
import json
from pathlib import Path

import numpy as np

from rankprivacy.adapter import write_pair
from rankprivacy.graph import ScoreBank


def write_inputs(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    queries, passages = ("Q1", "Q2"), tuple(f"P{i}" for i in range(110))
    original = np.linspace(1., 0., len(passages))
    base = ScoreBank(queries, passages, np.stack([original, original[::-1]]))
    rows = []
    for rank, slot in enumerate((0, 109)):
        # Synthetic changes on surviving candidates, not a graph reconstruction.
        other = np.delete(base.scores, slot, axis=1)
        other[:, 20 + rank] += 0.35
        state = ScoreBank(queries, passages[:slot]+passages[slot+1:], other)
        name = f"pair-{rank}.npz"
        write_pair(folder/name, base, state, passages[slot])
        rows.append({"rank":rank, "path":name})
    (folder/'tasks.json').write_text(json.dumps(dict(dataset='hotpot', tau=.02, samples=8,
                                                    k=5, tasks=rows), indent=2), encoding='utf-8')
    gold = np.zeros_like(base.scores, dtype=bool)
    gold[0, [0, 19]] = True
    gold[1, [97, 109]] = True
    order = np.argsort(-base.scores, axis=1, kind='stable')[:, None, :100]
    np.savez(folder/'retrieval.npz', query_ids=queries, passage_ids=passages, gold=gold,
             rankings=order, scores=base.scores)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    write_inputs(parser.parse_args().output)
