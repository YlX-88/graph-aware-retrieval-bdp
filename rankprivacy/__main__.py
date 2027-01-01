"""No implicit downloads, provider calls or runs of the historical pipeline."""
import argparse
import json
from pathlib import Path
import numpy as np

from .bank import GRID, load_bank, paper_config, check_axes
from .experiment import demo, evaluate_bank
from .graph import prepare_workload, selection
from .privacy import count_events, summarize
from .report import reproduce
from .workflow import batch, utility


def main():
    parser = argparse.ArgumentParser(prog='python -m rankprivacy')
    cmds = parser.add_subparsers(required=True, dest='cmd')
    cmds.add_parser('demo', help='synthetic scores only')
    cmds.add_parser('reproduce', help='use frozen aggregate results').add_argument('out', type=Path)
    multi = cmds.add_parser('batch', help='evaluate an independent set of deletion pairs')
    multi.add_argument('manifest', type=Path)
    multi.add_argument('--paper', action='store_true', help='require frozen axes and full task schedule')
    quality = cmds.add_parser('utility', help='score saved rankings or sample from original scores')
    quality.add_argument('input', type=Path)
    quality.add_argument('--dataset', choices=GRID)
    quality.add_argument('--tau', type=float)
    for name in ('prepare', 'scores', 'bank'):
        sub = cmds.add_parser(name)
        sub.add_argument('dataset', choices=GRID)
        if name == 'prepare':
            sub.add_argument('queries', type=Path)
            sub.add_argument('corpus', type=Path)
            sub.add_argument('output', type=Path)
            continue
        sub.add_argument('tau', type=float)
        sub.add_argument('input', type=Path)
        if name == 'bank':
            sub.add_argument('sha256', help='previously trusted manifest digest')
        else:
            sub.add_argument('rank', type=int)
            sub.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.cmd == 'demo':
        print(json.dumps(demo(),indent=2))
    elif args.cmd == 'batch':
        print(json.dumps(batch(args.manifest, paper=args.paper), indent=2))
    elif args.cmd == 'utility':
        print(json.dumps(utility(args.input, dataset=args.dataset, tau=args.tau), indent=2))
    elif args.cmd == 'reproduce':
        reproduce(args.out)
        print('Verified frozen aggregates. Tables and Figure 2:',args.out)
    elif args.cmd == 'prepare':
        rows = [json.loads(p.read_text(encoding='utf-8')) for p in (args.queries, args.corpus)]
        w = prepare_workload(args.dataset,*rows)
        check_axes(args.dataset, list(w.queries), list(w.passages))
        with args.output.open('x',encoding='utf-8') as f:
            json.dump(dict(queries=list(w.queries), passages=list(w.passages),
                           deletions=selection(args.dataset,len(w.passages))), f)
    elif args.cmd == 'bank':
        cfg = paper_config(args.dataset,args.tau)
        c = np.zeros((cfg['queries'],4),dtype=np.int64)
        for rec,f,r,d in load_bank(args.input,args.sha256,cfg):
            c += count_events(f,r,d,1.)
        print(json.dumps(summarize(c, cfg['samples']*cfg['ranks']),indent=2))
    else:
        cfg = paper_config(args.dataset,args.tau)
        if args.rank not in selection(args.dataset,cfg['size']):
            parser.error('Invalid deletion rank')
        f,r,d = evaluate_bank(args.input,args.dataset,args.tau,args.rank, paper=True)
        with args.output.open('xb') as out:
            np.savez(out,forward_loss=f, reverse_loss=r, direct_hits=d)
        print('Independent score-based run; not the frozen results.')


if __name__ == '__main__':
    main()
