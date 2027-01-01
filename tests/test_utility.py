"""Synthetic protocol tests and aggregate consistency checks for Table 1."""

import csv
from math import log2
from pathlib import Path
import unittest


class UtilityTest(unittest.TestCase):
    def setUp(self):
        from rankprivacy import utility
        self.u = utility

    def test_recall_uses_distinct_gold_not_hits_or_cutoff(self):
        self.assertEqual(self.u.recall_at_k([4, 7, 5], [7, 5, 5], 2), 0.5)
        self.assertEqual(self.u.recall_at_k([4], [4, 7], 10), 0.5)

    def test_ndcg_ideal_includes_unretrieved_gold_and_caps_at_k(self):
        self.assertAlmostEqual(self.u.ndcg_at_k([0, 1, 2], {1, 2, 3}, 2),
                               (1 / log2(3)) / (1 + 1 / log2(3)))
        self.assertEqual(self.u.ndcg_at_k([1, 2], {1, 2, 3}, 2), 1)
        self.assertEqual(self.u.ndcg_at_k([0, 1], {1, 2}, 1), 0)

    def test_cutoff_boundaries(self):
        scores = self.u.query_metrics([range(100)], [9, 19, 49, 99, 100], 101)
        self.assertEqual([scores[f"recall{k}"] for k in (10, 20, 50, 100)],
                         [0.2, 0.4, 0.6, 0.8])
        ideal = sum(1 / log2(r + 1) for r in range(1, 6))
        self.assertAlmostEqual(scores["ndcg10"], 1 / log2(11) / ideal)

    def test_paths_then_queries_and_empty_gold(self):
        u = self.u
        first = u.query_metrics([range(100), range(1, 101)], [0], 101)
        second = u.query_metrics([range(100)], [], 101)
        self.assertEqual(set(first), {"recall10", "recall20", "recall50", "recall100", "ndcg10"})
        self.assertEqual(set(first.values()), {0.5})
        self.assertEqual(set(second.values()), {0})
        self.assertEqual(set(u.macro_average([first, second]).values()), {0.25})

    def test_reject_invalid_slots_even_for_empty_gold(self):
        for path, gold in (([0] * 100, []), (range(-1, 99), []), (range(1, 101), []),
                           (range(100), [100]), (range(100), [False]), (range(100), [1.5]),
                           (range(99), []), (range(101), [])):
            with self.subTest(path=path, gold=gold), self.assertRaises(ValueError):
                self.u.query_metrics([path], gold, 100)

    def test_reject_undefined_averages_and_invalid_cutoffs(self):
        with self.assertRaises(ValueError):
            self.u.query_metrics([], [], 100)
        with self.assertRaises(ValueError):
            self.u.macro_average([])
        for metric in self.u.recall_at_k, self.u.ndcg_at_k:
            with self.assertRaises(ValueError):
                metric([0], [0], 0)
            with self.assertRaises(ValueError):
                metric([0, 0], [0], 1)
            with self.assertRaises(ValueError):
                metric([0], [-1], 1)

    def test_aggregate_contract(self):
        path = Path(__file__).resolve().parents[1] / "results" / "utility.csv"
        self.assertTrue(path.is_file())
        with path.open(encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream)
            self.assertEqual(rows.fieldnames, ["dataset", "method", "recall10",
                                               "recall20", "recall50", "recall100", "ndcg10"])
            records = list(rows)
        self.assertEqual(len(records), 9)
        data = {(r["dataset"], r["method"]): r for r in records}
        retention = []
        for dataset in ("musique", "2wiki", "hotpot"):
            dense, graph, rand = (data[dataset, m] for m in ("dense", "hipporag", "randomized"))
            for row in dense, graph, rand:
                recalls = [float(row[f"recall{k}"]) for k in (10, 20, 50, 100)]
                self.assertEqual(recalls, sorted(recalls))
                self.assertTrue(all(0 <= x <= 1 for x in recalls + [float(row["ndcg10"])]))
            for k in (10, 20, 50, 100):
                key = f"recall{k}"
                self.assertGreater(float(rand[key]), float(dense[key]))
                retention.append(100 * float(rand[key]) / float(graph[key]))
            difference = float(rand["ndcg10"]) - float(dense["ndcg10"])
            self.assertGreater(-difference if dataset == "hotpot" else difference, 0)
        self.assertEqual(round(min(retention), 1), 91.2)
        self.assertEqual(round(max(retention), 2), 99.96)
