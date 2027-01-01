import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from examples.offline import write_inputs
from rankprivacy.adapter import export_pairs
from rankprivacy.experiment import evaluate_bank
from rankprivacy.graph import Workload
from rankprivacy.workflow import batch, utility


class TestOffline(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"toy"
        write_inputs(self.root)
        self.jobs = self.root/"tasks.json"
        self.inputs = self.root/"retrieval.npz"

    def change(self, path, fn):
        with np.load(path, allow_pickle=False) as file:
            fields = dict(file)
        fn(fields)
        np.savez(path, **fields)

    def test_counts(self):
        for ds in ('musique','2wiki','hotpot'):
            config = json.loads(self.jobs.read_text())
            config['dataset'] = ds
            self.jobs.write_text(json.dumps(config))
            run = batch(self.jobs)
            self.assertEqual(run['draws_per_direction'], 32)
            individual = [evaluate_bank(self.root/f'pair-{i}.npz', ds, .02, i, m=8, k=5)
                          for i in range(2)]
            for row in run['estimates']:
                epsilon = row['epsilon']
                f,r,d = (np.concatenate(v,axis=1) for v in zip(*individual))
                self.assertEqual(row['counts']['direct'], int(d.sum()))
                self.assertEqual(row['counts']['residual'], int(((f>=epsilon)&~d).sum()))
                self.assertEqual(row['sym_A'], max(np.mean(f>=epsilon), np.mean(r>=epsilon)))
                by_query = np.maximum(np.mean(f>=epsilon,axis=1), np.mean(r>=epsilon,axis=1))
                self.assertEqual(row['sym_B'], np.mean(by_query))

    def test_batch_requires_exact_schedule_in_paper_mode(self):
        with self.assertRaisesRegex(ValueError, 'schedule'):
            batch(self.jobs, paper=True)

    def test_duplicate_rank_or_passage(self):
        config = json.loads(self.jobs.read_text())
        for key in ['rank','path']:
            other = json.loads(json.dumps(config))
            other['tasks'][1][key] = other['tasks'][0][key]
            self.jobs.write_text(json.dumps(other))
            with self.assertRaises(ValueError):
                batch(self.jobs)

    def test_mixed_base(self):
        self.change(self.root/'pair-1.npz', lambda d: d['scores'].__setitem__((0,0),-1))
        with self.assertRaisesRegex(ValueError, 'matrix or axes'):
            batch(self.jobs)

    def test_saved_orders(self):
        result = utility(self.inputs)
        self.assertEqual(result['recall10'], .5)
        self.assertEqual(result['recall20'], 1.)
        self.assertAlmostEqual(result['ndcg10'], 1/(1+1/math.log2(3)))

    def test_resampled_orders(self):
        self.change(self.inputs, lambda d: d.pop('rankings'))
        for ds in ('musique','2wiki','hotpot'):
            result = utility(self.inputs, dataset=ds, tau=.02)
            self.assertEqual(result['repetitions'],100)
            self.assertTrue(0 <= result['recall10'] <= result['recall100'] <= 1)
        with self.assertRaises(ValueError):
            utility(self.inputs, dataset="hotpot")

    def test_invalid_gold(self):
        self.change(self.inputs, lambda d: d.update(gold=d['gold'].astype(int)))
        with self.assertRaises(ValueError):
            utility(self.inputs)


class StandIn:
    """In-memory interface double with reversed passage order. No model calls."""
    def index(self, docs):
        self.docs = docs

    def retrieve(self, queries, num_to_retrieve):
        if num_to_retrieve != len(self.docs):
            raise AssertionError('A prefix cannot define the full PL law')
        return [SimpleNamespace(question=q, docs=self.docs[::-1],
                                doc_scores=list(range(len(self.docs), 0, -1)))
                for q in queries]


class TestProvider(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)/'new'
        self.data = Workload('hotpot', {'a':'one', 'b':'two'}, dict(zip('xyzw','ABCD')))

    def test_physical_rebuild_and_alignment(self):
        states = {}
        def make(path):
            states[path] = StandIn()
            return states[path]
        manifest = export_pairs(self.data, {0:1, 1:3}, make, self.folder,
                                tau=.2, k=2, samples=8, batch_size=2)
        self.assertEqual([r.docs for r in states.values()],
                         [list('ABCD'),list('ACD'),list('ABC')])
        with np.load(self.folder/'pair-0.npz', allow_pickle=False) as pair:
            self.assertEqual(pair['deleted'].item(),'y')
            self.assertEqual(pair['scores'][0].tolist(),[1,2,3,4])
            self.assertEqual(pair['neighbor_scores'][0].tolist(),[1,2,3])
        self.assertEqual(batch(manifest)['draws_per_direction'],32)
        with self.assertRaises(FileExistsError):
            export_pairs(self.data,{0:1},make,self.folder,tau=.2,k=2)

    def test_truncation_or_misordering(self):
        for key in ['question','docs','doc_scores']:
            class Invalid(StandIn):
                def retrieve(self, **kwargs):
                    results = super().retrieve(**kwargs)
                    value = getattr(results[0],key)
                    setattr(results[0], key, value[:-1])
                    return results
            with self.assertRaises(ValueError):
                export_pairs(self.data,{0:1},lambda p:Invalid(),self.folder/key,tau=.1,k=2)
            self.assertFalse((self.folder/key/'tasks.json').exists())
