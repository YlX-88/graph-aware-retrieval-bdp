"""Ordered-list privacy kernels. Scores are precomputed independently on each corpus."""
import hashlib
import math

import numpy as np


def logits(scores, tau):
    x = np.asarray(scores, dtype=np.float64)
    if (x.ndim != 1 or x.size < 2 or not np.isfinite(x).all()
            or not np.isfinite(tau) or tau <= 0 or not 0 < np.ptp(x) < np.inf):
        raise ValueError("Invalid scores, score range or temperature")
    return ((x-x.min()) / np.ptp(x)) / tau


def _seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], 'big')


def sample(z, dataset, tau, rank, query, direction, m, k):
    """Return local slots. Select streams by the dataset's original convention."""
    z = np.asarray(z, dtype=np.float64)
    if (direction not in ('forward', 'reverse') or z.ndim != 1 or not np.isfinite(z).all()
            or not 0 < k <= len(z) or m <= 0 or not np.isfinite(tau) or tau <= 0):
        raise ValueError("Invalid sample request")
    if dataset == 'musique':
        seed = _seed(f'musique-fresh-exact-v1|{tau:.17g}|{rank}|{query}|{direction}|{m}|{k}')
        noise = np.random.default_rng(seed).gumbel(size=(m, len(z)))
        neg = -(z + noise)
        chosen = np.argpartition(neg, k-1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(neg, chosen, axis=1), axis=1)
        return np.take_along_axis(chosen, order, axis=1)
    if dataset not in ('hotpot', '2wiki'):
        raise ValueError("Unknown stream family")
    prefix = f'final-exact-v1|{dataset}|{tau:.12g}|{rank}|{query}|{direction}|'
    paths = np.empty((m, k), dtype=np.int64)
    for i in range(m):
        noisy = z + np.random.default_rng(_seed(prefix+str(i))).gumbel(size=len(z))
        chosen = np.argpartition(noisy, -k)[-k:]
        paths[i] = chosen[np.argsort(noisy[chosen])[::-1]]
    return paths


def _paths(y, n):
    y = np.asarray(y)
    if (y.ndim != 2 or y.dtype.kind not in 'iu' or not 0 < y.shape[1] <= n
            or np.any(y < 0) or np.any(y >= n)
            or np.any(np.diff(np.sort(y, axis=1), axis=1) == 0)):
        raise ValueError("Expected ordered, distinct, in-support slot indices")
    return y.astype(np.int64, copy=False)


def log_probability(z, paths, mode='positive'):
    """One deletion tree per path, with exact exclusion and no mass subtraction."""
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 1 or not z.size or not np.isfinite(z).all() or mode not in ('positive', 'log'):
        raise ValueError("Invalid logits or tree mode")
    order = _paths(paths, z.size)
    # For out-of-paper ranges avoid underflow of even the smallest positive leaf.
    if abs(z.max()) > 700:
        z = z - z.max()
    use_log = mode == 'log' or np.ptp(z) > 700
    offset = 0. if use_log else z.max()
    zero = -np.inf if use_log else 0.
    add = np.logaddexp if use_log else np.add
    size = 1 << (len(z)-1).bit_length()
    static = np.full(2*size, zero)
    static[size:size+len(z)] = z if use_log else np.exp(z-offset)
    width = size
    while width > 1:
        static[width//2:width] = add(static[width:2*width:2], static[width+1:2*width:2])
        width //= 2
    tree = np.broadcast_to(static, (len(order), 2*size)).copy()
    rows = np.arange(len(order))
    result = np.zeros(len(order))
    for chosen in order.T:
        root = tree[:, 1]
        denominator = root if use_log else offset + np.log(root)
        result += z[chosen] - denominator
        node = chosen + size
        tree[rows, node] = zero
        while np.any(node > 1):
            node //= 2
            tree[rows, node] = add(tree[rows, 2*node], tree[rows, 2*node+1])
    if not np.isfinite(result).all():
        raise ArithmeticError("Non-finite ordered log likelihood")
    return result


def losses(p, q, survivor_slots, forward, reverse, mode='positive'):
    """p and q are logits. Forward indices are in D; reverse indices in D-minus-i."""
    slots = np.asarray(survivor_slots)
    if (slots.shape != (len(q),) or len(p) != len(q)+1 or slots.dtype.kind not in 'iu'
            or np.any(slots < 0) or np.any(slots >= len(p)) or len(np.unique(slots)) != len(q)):
        raise ValueError("Invalid exact deletion mapping")
    f, r = _paths(forward, len(p)), _paths(reverse, len(q))
    if f.shape[1] != r.shape[1]:
        raise ValueError("Incompatible output lengths")
    inverse = np.full(len(p), -1, dtype=np.int64)
    inverse[slots] = np.arange(len(q))
    mapped = inverse[f]
    direct = np.any(mapped < 0, axis=1)
    good = ~direct
    plus = np.full(len(f), np.inf)
    plus[good] = (log_probability(p, f[good], mode)
                  - log_probability(q, mapped[good], mode))
    minus = log_probability(q, r, mode) - log_probability(p, slots[r], mode)
    return plus, minus, direct


def evaluate(base, neighbor, slots, dataset, tau, rank, query, m=100, k=100):
    p, q = logits(base, tau), logits(neighbor, tau)
    forward = sample(p, dataset, tau, rank, query, 'forward', m, k)
    reverse = sample(q, dataset, tau, rank, query, 'reverse', m, k)
    return losses(p, q, slots, forward, reverse, 'log' if dataset == 'musique' else 'positive')


def count_events(f, r, d, epsilon):
    """Return one row per query: forward, reverse, direct, residual."""
    if (f.shape != r.shape or f.shape != d.shape or d.dtype != np.bool_ or f.ndim != 2
            or not np.array_equal(np.isposinf(f), d) or not np.isfinite(f[~d]).all()
            or not np.isfinite(r).all() or not np.isfinite(epsilon)):
        raise ValueError("Invalid loss arrays or threshold")
    return np.stack([x.sum(axis=1) for x in (f >= epsilon, r >= epsilon, d,
                                              (f >= epsilon) & ~d)], axis=1)


def bernstein(x, n, alpha):
    """Invert the heterogeneous-Bernoulli Bernstein bound, by monotone bisection."""
    if (not 0 <= x <= n or n <= 0 or not 0 < alpha < 1
            or int(x) != x or int(n) != n):
        raise ValueError("Invalid count or significance level")
    h = x/n
    low, high = h, 1.
    for _ in range(60):
        u = (low+high)/2
        gap = u-h
        if n*gap**2 >= math.log(1/alpha)*(2*u*(1-u)+2*gap/3):
            high = u
        else:
            low = u
    return high


def summarize(counts, n_per_query):
    """Use query counts or a single pooled row. sym_B requires actual query rows."""
    c = np.asarray(counts)
    if (c.ndim != 2 or not len(c) or c.shape[1] != 4 or c.dtype.kind not in 'iu'
            or n_per_query <= 0 or np.any(c < 0) or np.any(c > n_per_query)
            or not np.array_equal(c[:, 0], c[:, 2]+c[:, 3])):
        raise ValueError("Invalid bidirectional decomposition")
    n = len(c)*n_per_query
    f, r, d, z = map(int, c.sum(axis=0))
    uf, ur = bernstein(f, n, .025), bernstein(r, n, .025)
    result = dict(forward=f/n, reverse=r/n, direct=d/n, residual=z/n, sym_A=max(f, r)/n,
                  forward_upper=uf, reverse_upper=ur, ucb95=max(uf, ur),
                  residual_share=z/f if f else None)
    if len(c) > 1:
        result['sym_B'] = float(c[:, :2].max(axis=1).sum()/n)
    return result
