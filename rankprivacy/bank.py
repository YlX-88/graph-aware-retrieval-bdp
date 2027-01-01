"""Read a *previously pinned* bank. No directory discovery or legacy fallback."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from .privacy import count_events
from .graph import selection

GRID = {'musique': (.005, .01, .02), '2wiki': (.01, .02, .03), 'hotpot': (.005, .01, .02)}
MAIN = {'musique': .01, '2wiki': .02, 'hotpot': .005}
SIZE = {'musique': 11656, '2wiki': 6119, 'hotpot': 9811}


def paper_config(dataset, tau):
    if tau not in GRID[dataset]:
        raise ValueError("Not a paper working point")
    mu = dataset == 'musique'
    return dict(dataset=dataset, tau=tau, queries=1000, samples=100, k=100,
                first_rank=int(mu), ranks=100, size=SIZE[dataset],
                seed='musique-fresh-exact-v1' if mu else 'final-exact-v1')


def digest(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
        return h.hexdigest()


def checked(path, sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"SHA256 mismatch: {Path(path).name}")
    return raw


def _read(root, entry):
    return checked(root / entry['path'], entry['sha256'])


def _pins():
    path = Path(__file__).resolve().parents[1]/'results'/'axes.json'
    return json.loads(checked(path, '8cc5a5d55ea411be2ce509402233effaf906838645e4e4fb2aa43ec8ba38f8dd'))


def check_axes(dataset, queries, passages):
    payload = json.dumps([queries, passages], separators=(',', ':'), ensure_ascii=False)
    if hashlib.sha256(payload.encode()).hexdigest() != _pins()[dataset]:
        raise ValueError("Different frozen workload or ordering")


def check_hotpot_zero(f, r):
    if hashlib.sha256(f.tobytes()+r.tobytes()).hexdigest() != _pins()['corrected_pair']:
        raise ValueError("Not the corrected HotpotQA main task zero")


def load_bank(manifest, sha256, expected):
    """Yield (rank record, F, R, direct); caller must consume all before publishing."""
    root = Path(manifest).parent
    meta = json.loads(checked(manifest, sha256))
    if meta['config'] != expected:
        raise ValueError("Wrong experiment configuration")
    cfg = meta['config']
    for key, n in [('queries', cfg['queries']), ('passages', cfg['size'])]:
        ids = json.loads(_read(root, meta[key]))
        if (not isinstance(ids, list) or len(ids) != n or len(set(ids)) != n
                or not all(isinstance(x, str) and x for x in ids)):
            raise ValueError("Invalid ordered ID axis")
        if key == 'queries':
            queries = ids
    ds = cfg['dataset']
    paper = cfg == paper_config(ds, cfg['tau'])
    if paper:
        check_axes(ds, queries, ids)
    slots = selection(ds, cfg['size'], cfg['ranks'])
    records = meta['records']
    start = cfg['first_rank']
    if ([x['rank'] for x in records] != list(range(start, start+cfg['ranks']))
            or len({x['deleted_id'] for x in records}) != cfg['ranks']):
        raise ValueError("Missing, repeated or unordered deletion")
    for x in records:
        if not 0 <= x['slot'] < len(ids) or ids[x['slot']] != x['deleted_id']:
            raise ValueError("Deleted passage identity mismatch")
        if x['slot'] != slots[x['rank']]:
            raise ValueError("Wrong protected passage for this task")
        if cfg['tau'] != MAIN[ds]:
            source = 'temperature'
        elif ds == 'hotpot' and x['rank'] == 0:
            source = 'stage06-B'
        else:
            source = 'fresh' if ds == 'musique' else 'october'
        if x['source'] != source:
            raise ValueError("Wrong deletion version")
    seen = set()
    for x in records:
        data = x['files']
        if 'archive' in data:
            with np.load(io.BytesIO(_read(root, data['archive'])), allow_pickle=False) as a:
                arrays = [a[k] for k in ('forward_loss', 'reverse_loss', 'direct_hits')]
        else:
            arrays = [np.load(io.BytesIO(_read(root, data[k])), allow_pickle=False)
                      for k in ('forward', 'reverse', 'direct')]
        for a, dtype in zip(arrays, ('float64', 'float64', 'bool')):
            if a.shape != (cfg['queries'], cfg['samples']) or a.dtype != dtype:
                raise ValueError("Loss shape or dtype mismatch")
        f, r, _ = arrays
        if paper and x['source']=='stage06-B':
            check_hotpot_zero(f, r)
        for direction, loss in enumerate((f, r)):
            key = direction, hashlib.sha256(loss.tobytes()).digest()
            if key in seen:
                raise ValueError("Reused directional loss array across tasks")
            seen.add(key)
        count_events(*arrays, 1.)
        yield (x, *arrays)
