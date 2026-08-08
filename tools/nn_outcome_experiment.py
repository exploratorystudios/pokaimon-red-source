"""Does outcome-based filtering of a playthrough dataset help or hurt?

Five arms from one raw dataset, each through the identical annotate -> KO
relabel -> train path, each scored on all three metrics:

  baseline     everything, unchanged
  drop-nb-loss non-boss battles the enemy lost are removed
  thin-nb-loss a quarter of those kept, rather than none
  win-x2       winning rows duplicated
  both         drop non-boss losses and duplicate wins

Rows removed are not free: every arm trains on a different number of rows, so a
difference could be the filter or could be the row count. `thin-nb-loss` exists
to separate those - if dropping helps but thinning helps as much, the mechanism
is not "remove the losses".

    python nn_outcome_experiment.py raw_with_prov.npz --out out/outcome
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import nn_contract as C
import nn_outcome_filter as OF


def sh(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=HERE, check=True,
                   stdout=subprocess.DEVNULL)


def build(raw, out, tag, epochs, **kw):
    """filter -> annotate -> relabel -> train. Returns (model, rows)."""
    d = np.load(raw)
    X, Y, M, prov = d['X'], d['Y'], d['M'], d['prov']
    idx = OF.reshape(X, Y, M, prov, **kw)
    filt = os.path.join(out, f'{tag}.raw.npz')
    np.savez_compressed(filt, X=X[idx], Y=Y[idx], M=M[idx], prov=prov[idx],
                        format_version=np.int64(C.FORMAT_VERSION),
                        feature_schema=np.str_(C.SCHEMA),
                        pool_version=np.int64(C.POOL_VERSION))
    annot = os.path.join(out, f'{tag}.annot.npz')
    train = os.path.join(out, f'{tag}.train.npz')
    bench = os.path.join(out, f'{tag}.bench.npz')
    model = os.path.join(out, f'{tag}.npz')
    sh(os.path.join(HERE, 'nn_annotate.py'), filt, annot)
    sh(os.path.join(HERE, 'nn_ko_relabel.py'), annot, train, bench, '--repeat', 1)
    sh(os.path.join(HERE, 'nn_train_ce.py'), train, model,
       '--hidden', C.NHIDDEN, '--epochs', epochs, '--onehot')
    return model, int(np.load(train)['X'].shape[0])


def score(model, seeds, procs, play_runs):
    import nn_sleep_ablation as AB
    import nn_trainer_pipeline as TP
    import nn_playthrough_eval as PE2
    from parallel_eval import sample_team_pairs

    out = {}
    r = AB.score(model, 'nnfixed', seeds, sample_team_pairs(6, seed=2468), procs)
    out['pool'] = round(r['mean_win'], 1)
    wr, _, _ = TP.evaluate(('nnfixed', {'model': model}), ('status', {}), 2, procs)
    out['roster'] = round(wr, 1)
    a = PE2.measure(('nnfixed', {'model': model}), play_runs, 5000, True)
    n = max(1, a['battles'])
    out['play_win'] = round(100 * a['wins'] / n, 1)
    out['play_turns'] = round(a['turns'] / n, 1)
    out['play_faints'] = round(a['faints'] / n, 2)
    return out


ARMS = [
    ('baseline',     dict()),
    ('drop-nb-loss', dict(drop_nonboss_losses=True)),
    ('thin-nb-loss', dict(drop_nonboss_losses=True, keep_fraction=0.25)),
    ('win-x2',       dict(repeat_wins=2)),
    ('both',         dict(drop_nonboss_losses=True, repeat_wins=2)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('raw')
    ap.add_argument('--out', default=os.path.join(ROOT, 'out/outcome'))
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--seeds', type=int, default=30)
    ap.add_argument('--play-runs', type=int, default=2)
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    # subprocesses run with cwd=tools/, so any relative input path would break
    a.raw = os.path.abspath(a.raw)
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)

    d = np.load(a.raw)
    if 'prov' not in d or not len(d['prov']):
        raise SystemExit('dataset has no provenance; regenerate with the '
                         'current nn_playthrough.py')
    prov = d['prov']
    boss, won = prov[:, 0] == 1, prov[:, 1] == 1
    print(f'{a.raw}: {len(d["X"]):,} rows, boss {100*boss.mean():.1f}%, '
          f'enemy won {100*won.mean():.1f}%, '
          f'non-boss losses {100*((~boss)&(~won)).mean():.1f}%\n')

    rows = {}
    for tag, kw in ARMS:
        model, n = build(a.raw, a.out, tag, a.epochs, **kw)
        rows[tag] = score(os.path.abspath(model), a.seeds, a.procs, a.play_runs)
        rows[tag]['train_rows'] = n
        print(f'  {tag:<14}{n:>8,} training rows -> scored', flush=True)

    print(f'\n{"arm":<14}{"rows":>9}{"POOL":>8}{"roster":>9}'
          f'{"play win":>10}{"turns":>8}{"faints":>9}')
    for tag, _ in ARMS:
        r = rows[tag]
        print(f'{tag:<14}{r["train_rows"]:>9,}{r["pool"]:>7.1f}%'
              f'{r["roster"]:>8.1f}%{r["play_win"]:>9.1f}%'
              f'{r["play_turns"]:>8.1f}{r["play_faints"]:>9.2f}')
    with open(os.path.join(a.out, 'outcome.json'), 'w') as f:
        json.dump(rows, f, indent=2)
    print('\nRow counts differ by arm, so compare drop against thin before '
          'concluding the filter did anything the row count did not.')


if __name__ == '__main__':
    main()
