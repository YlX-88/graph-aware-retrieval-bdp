import csv
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from rankprivacy.report import reproduce, read_inputs
from rankprivacy.experiment import evaluate_bank, demo


class TestRelease(unittest.TestCase):
    def test_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/'tables'
            reproduce(root)
            chart = ET.parse(root/'figure2.svg')
            self.assertIn('HotpotQA', ''.join(chart.getroot().itertext()))
            with (root/"privacy.csv").open() as f:
                self.assertTrue(all(0 < float(r["recall100"]) <= 1 for r in csv.DictReader(f)))
            for file, n in [('privacy',9), ('figure2',12), ('table1',9), ('degree',6)]:
                with (root/(file+'.csv')).open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), n)
            with self.assertRaises(FileExistsError):
                reproduce(root)

    def test_altered_results(self):
        with tempfile.TemporaryDirectory() as temp:
            original = Path(__file__).resolve().parents[1]/'results'
            for src in original.glob('*'):
                (Path(temp)/src.name).write_bytes(src.read_bytes())
            with (Path(temp)/'counts.csv').open('ab') as f:
                f.write(b'\n')
            with self.assertRaises(ValueError):
                read_inputs(Path(temp))

    def test_synthetic(self):
        s = demo()
        self.assertTrue(s['synthetic'])
        self.assertGreater(s['direct'], 0)
        self.assertGreater(s['residual'], 0)
        self.assertAlmostEqual(s['forward'], s['direct']+s['residual'])

    def test_score_adapter(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'score.npz'
            a = dict(query_ids=['q'], passage_ids=['a','b','c','d'], scores=[[0.,2.,3.,4.]],
                     neighbor_ids=['a','c','d'], neighbor_scores=[[0.,1.,4.]],
                     neighbor_queries=['q'], deleted='b')
            np.savez(p, **a)
            result = evaluate_bank(p, 'hotpot', .005, 0, m=3, k=2)
            self.assertEqual(result[0].shape, (1,3))
            a['neighbor_queries']=['other']
            np.savez(p, **a)
            with self.assertRaises(ValueError):
                evaluate_bank(p, 'hotpot', .005, 0, m=3, k=2)

    def test_utility_order(self):
        import hashlib
        from rankprivacy.experiment import utility_order
        z = np.linspace(0.,1.,160)
        for ds, seed, ti, tau in [('2wiki',20260918,31,.02),('hotpot',20260918,40,.005),
                                  ('musique',20260913,1,.01)]:
            key = f'{seed}|{ti}|qid|3'
            rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16],16))
            expected = np.argsort(z/tau+rng.gumbel(size=160))[::-1][:100]
            np.testing.assert_array_equal(utility_order(z,ds,tau,'qid',3), expected)
