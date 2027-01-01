import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.graph_deletion import make_pair, run, write_pair
from rankprivacy.experiment import evaluate_bank
from rankprivacy.graph import align_banks
from rankprivacy.report import DATA, display, read_inputs, reproduce


def read(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class TestGraphExample(unittest.TestCase):
    def test_survivors_are_rescored(self):
        base, neighbor, deleted = make_pair()
        slots = align_banks(base, neighbor, deleted)
        self.assertNotIn(deleted, neighbor.passage_ids)
        self.assertFalse(np.array_equal(base.scores[:, slots], neighbor.scores))
        result = run()
        self.assertEqual(result["q0_before"]["C"], 2)
        self.assertEqual(result["q0_after"]["C"], 1)
        self.assertGreater(result["residual"], 0)
        self.assertAlmostEqual(result['forward'], result['direct'] + result['residual'])

    def test_serialization_and_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'scores.npz'
            write_pair(p, *make_pair())
            with self.assertRaises(FileExistsError):
                write_pair(p, *make_pair())
            with self.assertRaisesRegex(ValueError, 'float32'):
                evaluate_bank(p, 'musique', 0.01, 1, paper=True)
            with self.assertRaisesRegex(ValueError, 'frozen workload'):
                evaluate_bank(p, 'hotpot', 0.005, 0, paper=True)


class TestManuscript(unittest.TestCase):
    def test_decimal_tie(self):
        self.assertEqual(display("0.7782499999999992", 4), "0.7783")
        self.assertEqual(display("0.99994", 4), "0.9999")

    def test_paper_export(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / 'output'
            reproduce(out)
            first = read(out / 'paper_table1.csv')
            second = read(out / 'paper_table2.csv')
            self.assertEqual(len(first), 9)
            self.assertEqual(len(second), 9)
            selected = {r["dataset"]: r["ucb95"] for r in second if r["selected"]=="True"}
            self.assertEqual(selected, {"musique":"0.00873", "2wiki":"0.01451", "hotpot":"0.01308"})
            self.assertEqual(sum(float(r["ucb95"]) > 0.015 for r in second), 1)
            self.assertEqual(len(list(out.iterdir())), 9)

    def test_supplementary_measures(self):
        data = read_inputs(DATA)
        semantics = data["semantic"]
        self.assertEqual(len(semantics), 3)
        self.assertEqual(sum(int(r["group_pairs"]) for r in semantics), 86)
        self.assertTrue(all(int(r["group_paths"]) == 100 * int(r["group_pairs"])
                            and r['group'] == 'reverse' and r['scope'] == 'gold_relevant'
                            for r in semantics))
        costs = {(r['dataset'], r['operation']): float(r['median_us'])
                 for r in data['overhead']}
        overhead = [(costs[ds, 'normalize_pl_topk'] - costs[ds, 'deterministic_topk']) / 1000
                    for ds in ('MuSiQue', '2Wiki', 'HotpotQA')]
        self.assertEqual([round(min(overhead),3), round(max(overhead),3)], [0.140,0.389])
