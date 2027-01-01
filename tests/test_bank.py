import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from rankprivacy.bank import load_bank, digest


class TestBank(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifest = self.root/'bank.json'
        self.expected = dict(dataset='hotpot', tau=.005, queries=2, samples=2, k=1,
                             first_rank=0, ranks=2, size=4, seed='final-exact-v1')
        self.ids = ['a','b','c','d']
        self.meta = dict(config=self.expected.copy(), records=[])
        for key, values in [('queries', ['X','Y']), ('passages', self.ids)]:
            p = self.root/key
            p.write_text(json.dumps(values))
            self.meta[key] = dict(path=p.name, sha256=digest(p))
        for i in range(2):
            files = {}
            for name in ('forward', 'reverse', 'direct'):
                p = self.root/f'{name}{i}.npy'
                np.save(p, np.full((2,2), False if name=='direct' else float(i)))
                files[name] = dict(path=p.name, sha256=digest(p))
            self.meta['records'].append(dict(rank=i, deleted_id=self.ids[2*i], slot=2*i, files=files,
                                           source='stage06-B' if i==0 else 'october'))
        self.lock = self.seal()

    def seal(self):
        self.manifest.write_text(json.dumps(self.meta))
        return digest(self.manifest)

    def read(self, lock=None):
        return list(load_bank(self.manifest, lock or self.lock, self.expected))

    def test_valid(self):
        self.assertEqual(len(self.read()), 2)

    def test_wrong_rank0_same_direct(self):
        np.save(self.root/'forward0.npy', np.ones((2,2)))
        with self.assertRaises(ValueError):
            self.read()

    def test_relabel(self):
        self.meta['records'][0]['source']='october'
        with self.assertRaises(ValueError):
            self.read(self.seal())

    def test_missing(self):
        self.meta['records'].pop()
        with self.assertRaises(ValueError):
            self.read(self.seal())

    def test_duplicate(self):
        self.meta['records'][1]=self.meta['records'][0]
        with self.assertRaises(ValueError):
            self.read(self.seal())

    def test_axis_shift(self):
        (self.root/'queries').write_text('["Y","X"]')
        with self.assertRaises(ValueError):
            self.read()

    def test_manifest_rewrite(self):
        self.meta['records'][1]['deleted_id']='a'
        self.seal()
        with self.assertRaises(ValueError):
            self.read()

    def test_temperature(self):
        self.meta['config']['tau']=.02
        with self.assertRaises(ValueError):
            self.read(self.seal())

    def test_no_fallback(self):
        (self.root/'reverse0.npy').rename(self.root/'legacy.npy')
        with self.assertRaises((ValueError, FileNotFoundError)):
            self.read()

    def test_sample_order(self):
        p = self.root/'forward0.npy'
        np.save(p, np.array([[0., 1.], [0., 0.]]))
        self.meta['records'][0]['files']['forward']['sha256'] = digest(p)
        key = self.seal()
        np.save(p, np.load(p)[:,::-1])
        with self.assertRaises(ValueError):
            self.read(key)

    def test_shared_loss_file(self):
        self.meta['records'][1]['files']=self.meta['records'][0]['files']
        with self.assertRaises(ValueError):
            self.read(self.seal())

    def test_unexpected_selected_passage(self):
        self.meta['records'][0].update(slot=3,deleted_id='d')
        with self.assertRaises(ValueError):
            self.read(self.seal())

    def test_frozen_axis_even_if_both_banks_shift(self):
        from rankprivacy.bank import check_axes
        with self.assertRaises(ValueError):
            check_axes('2wiki', ['b','a'], ['z','x'])

    def test_freeze_rank_zero_content(self):
        from rankprivacy.bank import check_hotpot_zero
        with self.assertRaises(ValueError):
            check_hotpot_zero(np.zeros((1000,100)),np.zeros((1000,100)))
