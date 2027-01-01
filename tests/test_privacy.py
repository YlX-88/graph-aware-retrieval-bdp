import unittest
from decimal import Decimal, localcontext
from itertools import permutations
import numpy as np

from rankprivacy.privacy import (log_probability, losses, logits, sample, summarize,
                                 count_events, bernstein, evaluate)


def oracle(z, path):
    with localcontext() as context:
        context.prec = 75
        rest = {i: Decimal(str(x)).exp() for i, x in enumerate(z)}
        value = Decimal(0)
        for chosen in path:
            total = sum(rest.values())
            value += (rest.pop(chosen) / total).ln()
        return float(value)


class TestPL(unittest.TestCase):
    def test_common_offset(self):
        self.assertAlmostEqual(log_probability([1e16,1e16],[[0]])[0],-np.log(2))

    def test_exhaustive(self):
        z = [0.2, 0.3, 2.0, -0.5]
        batch = list(permutations(range(4), 3))
        for mode in ('positive', 'log'):
            values = log_probability(z, batch, mode)
            self.assertAlmostEqual(np.exp(values).sum(), 1)
            np.testing.assert_allclose(values, [oracle(z, y) for y in batch], atol=1e-13, rtol=0)

    def test_dominant_removals(self):
        for z in ([200, 181.3123141150781, 37.77, 18, 16, 5, 0],
                  [1000, 800, -100, -2500, -2600, -2670]):
            path = list(range(len(z)-1))
            for mode in ('positive', 'log'):
                self.assertAlmostEqual(log_probability(z, [path], mode)[0], oracle(z, path), places=11)

    def test_direction_and_infinite(self):
        p, q = [0., 2., 5., 1.], [2., 1., 5.]
        f, r, d = losses(p, q, [0, 2, 3], [[2, 0], [1, 3]], [[1, 0], [0, 2]])
        self.assertAlmostEqual(f[0], oracle(p, [2, 0])-oracle(q, [1, 0]))
        self.assertAlmostEqual(f[0], -r[0])
        self.assertTrue(np.isposinf(f[1]))
        self.assertEqual(d.tolist(), [False, True])

    def test_reject(self):
        for y in ([[0, 0]], [[-1, 0]], [[1.2, 0]], [[3, 0]]):
            with self.assertRaises(ValueError):
                log_probability([0, 1, 2], y)
        with self.assertRaises(ValueError):
            logits([3, 3], .01)
        with self.assertRaises(ValueError):
            losses([1, 2, 3], [1, 2], [1, 1], [[0]], [[0]])

    def test_streams(self):
        for ds in ('musique', '2wiki', 'hotpot'):
            args = (np.arange(30)/50, ds, .01, 1, 2, 'forward', 10, 5)
            a = sample(*args)
            self.assertTrue(np.array_equal(a, sample(*args)))
            self.assertFalse(np.array_equal(a, sample(*args[:5], 'reverse', 10, 5)))
            self.assertTrue((np.diff(np.sort(a), axis=1)>0).all())

    def test_ties_and_pooling(self):
        f = np.array([[np.inf, 1.0], [0., 0.]])
        c = count_events(f, np.array([[0., 0.], [1., 1.]]), np.isposinf(f), 1)
        self.assertEqual(c.tolist(), [[2, 0, 1, 1], [0, 2, 0, 0]])
        result = summarize(c, 2)
        self.assertEqual((result['sym_A'], result['sym_B']), (.5, 1.))
        self.assertAlmostEqual(result['ucb95'], bernstein(2, 4, .025))

    def test_bound(self):
        for x in (0, 3, 90):
            u = bernstein(x, 100, .025)
            gap = u - x/100
            self.assertAlmostEqual(100*gap**2/(2*u*(1-u)+2*gap/3), np.log(40))
        self.assertEqual(bernstein(2, 2, .025), 1.)

    def test_cell(self):
        raw = np.array([1., 3., 2., 4.])
        f, r, d = evaluate(raw, [2, 3, 4], [0, 2, 3], 'hotpot', .05, 0, 1, 5, 2)
        np.testing.assert_array_equal(np.isposinf(f), d)
        self.assertTrue(np.isfinite(r).all())
