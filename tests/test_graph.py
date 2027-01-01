"""No benchmark inputs, network calls or external retriever required."""

import hashlib
import unittest
from dataclasses import replace

import numpy as np

from rankprivacy import graph as g


def workload(dataset="2wiki"):
    key = "id" if dataset == "musique" else "_id"
    queries = [{key: "b", "question": "Beta?"}, {key: "a", "question": "Alpha?"}]
    corpus = [{"title": x, "text": " Body "} for x in "ZXY"]
    return g.prepare_workload(dataset, queries, corpus, frozen=False)


class PreparationTests(unittest.TestCase):
    def test_input_order_and_exact_text(self):
        for name in ("musique", "2wiki", "hotpot"):
            data = workload(name)
            self.assertEqual(tuple(data.queries.items()), (("b", "Beta?"), ("a", "Alpha?")))
            self.assertEqual(list(data.passages.values()), ["Z\n Body ", "X\n Body ", "Y\n Body "])
            key = "chunk-" + hashlib.md5(b"X\n Body ", usedforsecurity=False).hexdigest()
            kept = g.delete_passage(data.passages, key)
            self.assertEqual(list(kept.values()), ["Z\n Body ", "Y\n Body "])
            self.assertIn(key, data.passages)
            with self.assertRaises(ValueError):
                g.delete_passage(kept, key)

    def test_bad_inputs(self):
        q = {"_id": "a", "question": "Alpha?"}
        p = {"title": "Z", "text": "Body"}
        with self.assertRaises(ValueError):
            g.prepare_workload("hotpot", [q], [p])
        for queries, corpus in (([q, q], [p]), ([q], [p, p]), ([], [p]), ([q], [])):
            with self.assertRaises(ValueError):
                g.prepare_workload("hotpot", queries, corpus, frozen=False)

    def test_permutation_and_wrapping_linear_probe(self):
        self.assertEqual(g.selection("musique", 6, 6), {1: 2, 2: 3, 3: 4, 4: 0, 5: 5, 6: 1})
        # Unprobed slots: 2, 0, 5, 5, 2, 5.
        for dataset in ("2wiki", "hotpot"):
            self.assertEqual(g.selection(dataset, 6, 6), {0: 2, 1: 0, 2: 5, 3: 1, 4: 3, 5: 4})
        for args in (("other", 6, 2), ("2wiki", 2, 3), ("hotpot", 6, 0)):
            with self.assertRaises(ValueError):
                g.selection(*args)

    def test_full_selection_counts(self):
        for name, size, start in (("musique", 11656, 1), ("2wiki", 6119, 0), ("hotpot", 9811, 0)):
            slots = g.selection(name, size)
            self.assertEqual(list(slots), list(range(start, start + 100)))
            self.assertEqual(len(set(slots.values())), 100)
            self.assertTrue(all(0 <= i < size for i in slots.values()))


class BankTests(unittest.TestCase):
    def setUp(self):
        self.base = g.ScoreBank(("b", "a"), ("z", "x", "y"), [[0, 2, 1], [2, 1, 0]])
        self.neighbor = g.ScoreBank(("b", "a"), ("z", "y"), [[3, 1], [1, 4]])

    def test_alignment_preserves_rescoring(self):
        slots = g.align_banks(self.base, self.neighbor, "x")
        np.testing.assert_array_equal(slots, [0, 2])
        np.testing.assert_array_equal(self.neighbor.scores[:, 1], [1, 4])

    def test_check_base_against_source_even_if_banks_agree(self):
        with self.assertRaises(ValueError):
            g.align_banks(self.base, self.neighbor, "x", workload=workload())

    def test_reject_permuted_or_padded_banks(self):
        for other in (replace(self.neighbor, query_ids=("a", "b")),
                      replace(self.neighbor, passage_ids=("y", "z")),
                      replace(self.neighbor, passage_ids=("x", "y")), self.base):
            with self.assertRaises(ValueError):
                g.align_banks(self.base, other, "x")
        with self.assertRaises(ValueError):
            g.align_banks(self.base, self.neighbor, "unknown")

    def test_bad_score_bank(self):
        for changes in (dict(query_ids=("a", "a")), dict(passage_ids=("y", "y")),
                        dict(scores=[[1, 2]]), dict(scores=[[0, np.nan], [1, 2]]),
                        dict(scores=[[0, 1], [np.inf, 2]])):
            with self.assertRaises(ValueError):
                replace(self.neighbor, **changes)


class Stub:
    entity_node_keys = ("shared",)
    fact_node_keys = ("last", "first", "second")

    def __init__(self, passages):
        self.passage_node_keys = tuple(passages)

    def get_fact_scores(self, question):
        return np.array([0.0, 1.0, 0.5])

    def graph_search_with_fact_entities(self, question, k, scores, facts, indices):
        self.call = question, k, facts, indices
        return [1, 0], [3.0, 1.0]

    def dense_passage_retrieval(self, question):
        return [0, 1], [5.0, 2.0]


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.data = workload()
        z, self.deleted, y = self.data.passages
        self.evidence = {
            z: g.Evidence(("first", "second"), ("shared",)),
            self.deleted: g.Evidence(("gone", "first"), ("unique", "shared")),
            y: g.Evidence(("last",), ("shared",)),
        }
        self.facts = {f: ("s", f, "o") for f in ("first", "second", "last", "gone")}

    def build(self, passages, evidence):
        self.assertNotIn(self.deleted, passages)
        self.assertEqual(tuple(evidence), tuple(passages))
        self.stub = Stub(passages)
        return self.stub

    def candidates(self, rag, qid, question):
        return {"first": 4.0, "second": 4.0, "last": 1.0}

    def recognize(self, request):
        if request.query_id == "a":
            return g.Recognition(request, (), valid_empty=True)
        return g.Recognition(request, (0, 2))

    def score(self, **changes):
        hooks = dict(build=self.build, candidate_scores=self.candidates, recognize=self.recognize)
        hooks.update(changes)
        return g.score_neighbor(self.data, self.deleted, self.evidence, self.facts, **hooks)

    def test_current_fact_mapping_dense_fallback_and_scatter(self):
        bank = self.score()
        self.assertEqual(bank.query_ids, ("b", "a"))
        self.assertEqual(bank.passage_ids, self.stub.passage_node_keys)
        np.testing.assert_array_equal(bank.scores, [[1, 3], [5, 2]])
        self.assertEqual(self.stub.call, ("Beta?", 5, [self.facts["first"], self.facts["last"]], [1, 0]))

    def test_candidate_cutoff_and_ties(self):
        values = dict(zip("abcdef", [4, 4, 3, 2, 1, 0]))
        self.assertEqual(g.top_facts("hotpot", values), tuple("abcde"))
        self.assertEqual(g.top_facts("musique", values), tuple("bacde"))

    def test_musique_rounds_bank_to_single_precision(self):
        self.data = workload("musique")
        bank = self.score()
        self.assertEqual(bank.scores.dtype, np.float32)

    def test_invalid_survivor_triple(self):
        for bad in ("abc", ("s", "o"), ("s", None, "o")):
            self.facts["first"] = bad
            with self.assertRaises(ValueError):
                self.score()

    def test_reject_stale_state_and_missing_evidence(self):
        def stale(passages, evidence):
            rag = self.build(passages, evidence)
            rag.entity_node_keys += ("unique",)
            return rag

        with self.assertRaises(ValueError):
            self.score(build=stale)
        with self.assertRaises(ValueError):
            self.score(candidate_scores=lambda *args: {"gone": 1.0})
        del self.evidence[next(iter(self.data.passages))]
        with self.assertRaises(ValueError):
            self.score()

    def test_reject_failed_empty_or_mismatched_recognition(self):
        for bad in (lambda r: g.Recognition(replace(r, query_id="wrong"), (1,)),
                    lambda r: g.Recognition(replace(r, fact_ids=r.fact_ids[::-1]), (1,)),
                    lambda r: g.Recognition(r, (), valid_empty=False),
                    lambda r: g.Recognition(r, (0,), valid_empty=True),
                    lambda r: g.Recognition(r, (-1,)), lambda r: g.Recognition(r, (3,)),
                    lambda r: g.Recognition(r, (0, 0)), lambda r: None):
            with self.assertRaises(ValueError):
                self.score(recognize=bad)

    def test_reject_partial_duplicate_or_invalid_retriever_outputs(self):
        for ids, values in (([0], [1]), ([0, 0], [2, 3]), ([-1, 0], [1, 2]),
                            ([0.0, 1.0], [1, 2]), ([1, 0], [1]), ([0, 1], [1, np.inf])):
            def broken(passages, evidence):
                rag = self.build(passages, evidence)
                rag.dense_passage_retrieval = lambda question: (ids, values)
                return rag

            with self.assertRaises(ValueError):
                self.score(build=broken)
