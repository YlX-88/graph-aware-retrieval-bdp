"""Offline reconstruction from a pinned, aggregate-only paper snapshot."""
import csv
from decimal import Decimal, ROUND_HALF_UP
import io
import json
from pathlib import Path
import numpy as np

from .bank import GRID, MAIN, checked
from .privacy import summarize

DATA = Path(__file__).resolve().parents[1]/'results'
LOCK = 'd8b1d89c0c542d5d382717917f41517ab7886d2c5a46dfd0a53ab3aa4d1c3ed2'
LABEL = {'musique': 'MuSiQue', 'hotpot': 'HotpotQA', '2wiki': '2WikiMultiHopQA'}


def read_inputs(root):
    meta = json.loads(checked(root/'manifest.json', LOCK))
    if meta['version'] != 'camera-ready-B':
        raise ValueError("Unsupported result version")
    tables = {}
    for filename, digest in meta['files'].items():
        raw = checked(root/filename, digest)
        tables[Path(filename).stem] = list(csv.DictReader(io.StringIO(raw.decode('utf-8'))))
    return tables


def save(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def estimate(row):
    n = int(row['n'])
    c = [int(row[k]) for k in ('forward', 'reverse', 'direct', 'residual')]
    point = summarize([c], n)
    point['sym_B'] = int(row['query_max_sum'])/n
    if not point['sym_A'] <= point['sym_B'] <= 1:
        raise ValueError("Inconsistent per-query counts")
    return dict(dataset=row['dataset'], tau=float(row['tau']), epsilon=float(row['epsilon']), **point)


def figure(rows, path):
    """Faceted stacks in probability units; labels give residual share, not height."""
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 350" width="900" height="350">',
           '<title>Forward tail decomposition at selected temperatures</title>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="13" fill="#17283c" text-anchor="middle">']
    for i, ds in enumerate(GRID):
        x = 62 + i*278
        svg.append(f'<text x="{x+117}" y="26" font-size="16">{LABEL[ds]} (τ={MAIN[ds]:g})</text>')
        for tick in range(4):
            y = 268 - tick*65
            svg.append(f'<path d="M{x} {y}h234" stroke="#c8d1da"/>')
            if not i:
                svg.append(f'<text x="31" y="{y+4}">{tick*.005:.3f}</text>')
        for j, a in enumerate(r for r in rows if r['dataset']==ds):
            cx = x+29+58*j
            top = 268.
            for name, color in [('direct', '#205879'), ('residual', '#d47620')]:
                h = 13000*a[name]
                top -= h
                svg.append(f'<rect x="{cx-19}" y="{top:.4f}" width="38" height="{h:.4f}" fill="{color}"/>')
            svg.append(f'<text x="{cx}" y="{top-7:.3f}">{a["residual_share"]:.2%}</text>')
            svg.append(f'<text x="{cx}" y="287">{a["epsilon"]:g}</text>')
    svg += ['<text x="450" y="309">ε</text>',
            '<rect x="208" y="325" width="16" height="12" fill="#205879"/>',
            '<text x="250" y="336">Direct</text>',
            '<rect x="310" y="325" width="16" height="12" fill="#d47620"/>',
            '<text x="515" y="336">Residual (labels: percentage of the forward tail)</text>',
            '</g></svg>']
    path.write_text('\n'.join(svg)+'\n', encoding='utf-8')


def display(value, decimals):
    """Remove float summation noise at 12 decimals, then use decimal half-up."""
    precision = Decimal(1).scaleb(-decimals)
    return str(Decimal(f'{float(value):.12f}').quantize(precision, rounding=ROUND_HALF_UP))


def paper_tables(utility, privacy, out):
    """Write display-only counterparts. Never feed these back into comparisons."""
    t1 = [{k: (v if k in ('dataset', 'method') else display(v, 4))
           for k, v in row.items()} for row in utility]
    t2 = []
    for row in privacy:
        item = dict(dataset=row['dataset'], tau=display(row['tau'], 3),
                    selected=row['tau'] == MAIN[row['dataset']],
                    recall100=display(row['recall100'], 4))
        for k in ('direct', 'residual', 'forward', 'reverse', 'ucb95'):
            item[k] = display(row[k], 5)
        t2.append(item)
    save(out/'paper_table1.csv', t1)
    save(out/'paper_table2.csv', t2)


def reproduce(out):
    data = read_inputs(DATA)
    points = [estimate(a) for a in data['counts']]
    tradeoff = [dict(x) for x in points if x['epsilon']==1]
    for row in tradeoff:
        item, = [a for a in data['temperature_utility']
                 if a['dataset']==row['dataset'] and float(a['tau'])==row['tau']]
        row['recall100'] = float(item['recall100'])
    bars = [x for x in points if x['tau']==MAIN[x['dataset']]]
    if len(tradeoff)!=9 or len(bars)!=12:
        raise ValueError("Missing working points")
    checks, risk = [], []
    for ds in GRID:
        table = {a['method']:a for a in data['utility'] if a['dataset']==ds}
        for k in ['recall10','recall20','recall50','recall100','ndcg10']:
            v = float(table['randomized'][k])
            checks.append(dict(dataset=ds, metric=k, gap_vs_dense=v-float(table['dense'][k]),
                               fraction_of_hipporag=v/float(table['hipporag'][k])))
        values = np.concatenate([np.full(int(a['frequency']), int(a['events'])/int(a['per_query']))
                                 for a in data['query_histogram'] if a['dataset']==ds])
        target, = [a for a in bars if a['dataset']==ds and a['epsilon']==1.]
        if len(values)!=1000 or abs(values.mean()-target['sym_B'])>1e-14:
            raise ValueError("Risk histogram disagrees with symmetric mean")
        row = dict(dataset=ds, **dict(zip(('median','p90','p95','p99','maximum'),
                                           np.percentile(values, [50,90,95,99,100]))),
                   coverage_015=np.mean(values<=.015))
        saved, = [x for x in data['query_summary'] if x['dataset']==ds]
        if any(abs(v-float(saved[k]))>1e-14 for k,v in row.items() if k!='dataset'):
            raise ValueError("Risk quantile mismatch")
        risk.append(row)
    tests = sorted(data['degree'], key=lambda x:float(x['permutation_p']))
    adjusted = 0.
    for i, row in enumerate(tests):
        adjusted = min(1., max(adjusted, (len(tests)-i)*float(row['permutation_p'])))
        if abs(float(row['holm'])-adjusted)>1e-14:
            raise ValueError("Holm adjustment mismatch")
        row['holm'] = adjusted
    out.mkdir(parents=True, exist_ok=False)
    for name, records in [('table1',data['utility']), ('utility_comparison',checks),
                          ('privacy',tradeoff), ('figure2',bars), ('query_risk',risk),
                          ('degree',tests)]:
        save(out/(name+'.csv'),records)
    paper_tables(data['utility'], tradeoff, out)
    figure(bars,out/'figure2.svg')
