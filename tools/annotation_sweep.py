"""Does the annotator still help, now that the teacher is the solver?

Every annotation rule in this pipeline was designed against an MCTS teacher and
justified by a measurement on MCTS labels:

  useless_move masking   MCTS argmax landed on a move that could not act in
                         16.1% of rows
  take_kills             MCTS passed up a lethal hit in 13.1% of labels
  force_finishes         same repair, applied again at the split
  min_confidence 0.60    MCTS visit shares hover near 0.45, so the argmax is
                         often noise

None of those premises survives the change of teacher. Solver labels are exact
and one-hot, so `min_confidence` cannot fire on its own merits - and on the
32-run set it dropped 55,563 rows anyway, which can only mean the annotator
masked the solver's own choice and renormalised the row to uniform. That number
is the reason this sweep exists.

`useless_move` is also known to be wrong about a class of moves: confusion,
leech seed, the screens, mist and haze all work in `gen1_battle.apply_effect`
but are invisible to the 60-feature vector, so they read as "provably cannot
accomplish anything" in 146 of 391 trainer parties.

Each variant trains from the same raw dataset and is benchmarked on the same
battle harness, so the battle numbers are directly comparable. Offline
agreement is *not* comparable across variants - each one holds out a different
set of rows - and is reported only for context.

    python annotation_sweep.py out/nn_dataset_raw.npz --procs 8
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

# (label, annotate flags or None to skip annotation entirely, relabel flags)
VARIANTS = [
    ('as shipped',        ['--min-confidence=0.60'],                    []),
    ('keep every row',    ['--min-confidence=0.0'],                     []),
    ('no take-kills',     ['--min-confidence=0.0', '--no-take-kills'],  []),
    ('no forced KO',      ['--min-confidence=0.0', '--no-take-kills'],
                          ['--no-force-finishes']),
    ('no annotation',     None,                                         []),
    ('raw solver labels', None,               ['--no-force-finishes']),
]


def run(*args, **kw):
    cmd = [sys.executable, *map(str, args)]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('raw')
    ap.add_argument('--work', default=os.path.join(ROOT, 'out_sweep'))
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--team-pairs', type=int, default=24)
    ap.add_argument('--battle-seeds', type=int, default=80)
    ap.add_argument('--seeds', default='4242,777,31337',
                    help='train this many models per variant and report the '
                         'spread. One run per variant cannot separate recipes: '
                         'the seed alone is worth ~12 points of win rate')
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)

    rows = []
    for label, ann, rel in VARIANTS:
        tag = label.replace(' ', '_')
        d = os.path.join(a.work, tag)
        os.makedirs(d, exist_ok=True)
        clean = os.path.join(d, 'annot.npz')
        train = os.path.join(d, 'train.npz')
        bench = os.path.join(d, 'bench.npz')
        model = os.path.join(d, 'model.npz')
        res = os.path.join(d, 'results.json')
        t0 = time.time()
        print(f'--- {label}', flush=True)

        src = a.raw
        kept = None
        if ann is not None:
            r = run(os.path.join(HERE, 'nn_annotate.py'), a.raw, clean, *ann)
            if r.returncode:
                print(r.stdout[-2000:], r.stderr[-2000:]); continue
            for line in r.stdout.splitlines():
                if line.strip().startswith('kept '):
                    kept = line.strip()
            src = clean

        r = run(os.path.join(HERE, 'nn_ko_relabel.py'), src, train, bench,
                '--repeat', 1, *rel)
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:]); continue
        forced = [l for l in r.stdout.splitlines() if 'forced labels' in l]

        wins, pms, agree, kos, nrows = [], [], [], [], 0
        for sd in [int(x) for x in a.seeds.split(',')]:
            m = model.replace('.npz', f'_{sd}.npz')
            rj = res.replace('.json', f'_{sd}.json')
            r = run(os.path.join(HERE, 'nn_train_ce.py'), train, m,
                    '--hidden', 40, '--epochs', a.epochs, '--onehot',
                    '--seed', sd)
            if r.returncode:
                print(r.stdout[-2000:], r.stderr[-2000:]); continue
            r = run(os.path.join(HERE, 'nn_benchmark.py'), m, bench,
                    '--json', rj, '--procs', a.procs,
                    '--team-pairs', a.team_pairs,
                    '--battle-seeds', a.battle_seeds)
            if r.returncode:
                print(r.stdout[-2000:], r.stderr[-2000:]); continue
            j = json.load(open(rj)); b, o = j['battles'], j['offline']
            wins.append(b['mean_win']); agree.append(o['teacher_agreement'])
            kos.append(o['certain_ko_compliance']); nrows = o['rows']
            pms.append([(x + y) / 2 for x, y in zip(b['damage']['per_matchup'],
                                                    b['status']['per_matchup'])])
            print(f'    seed {sd}: {b["mean_win"]:.2f}%', flush=True)
        if not wins:
            continue
        # average the per-matchup vectors across seeds before pairing, so the
        # paired comparison is between recipes rather than between seeds
        pm = [sum(v[k] for v in pms) / len(pms) for k in range(len(pms[0]))]
        rows.append((label, nrows, wins, sum(agree)/len(agree),
                     sum(kos)/len(kos), pm))
        print(f'    {kept or "no annotation"}')
        print(f'    {forced[0].strip() if forced else ""}')
        mu = sum(wins)/len(wins)
        print(f'    mean win {mu:.2f}% over {len(wins)} seeds '
              f'(min {min(wins):.2f}, max {max(wins):.2f})  '
              f'({time.time()-t0:.0f}s)', flush=True)

    if not rows:
        raise SystemExit('every variant failed')
    print(f'\n  {"variant":<20}{"holdout":>10}{"mean win":>22}'
          f'{"teacher":>10}{"certain-KO":>12}')
    for label, n, wins, ta, ko, _ in rows:
        mu = sum(wins)/len(wins)
        sd = statistics.pstdev(wins)
        print(f'  {label:<20}{n:>10,}{mu:>12.2f}% +/-{sd:>5.1f}'
              f'{ta:>9.1f}%{ko:>11.1f}%')

    base = rows[0]
    print(f'\n  paired per-matchup difference against "{base[0]}" '
          f'({len(base[5])} common matchups, seed-averaged):')
    for label, _, _, _, _, pm in rows[1:]:
        diff = [x - y for x, y in zip(pm, base[5])]
        m = statistics.mean(diff)
        se = statistics.pstdev(diff) / len(diff) ** .5
        print(f'    {label:<20}{m:+7.1f}pp   95% CI '
              f'[{m-2*se:+.1f}, {m+2*se:+.1f}]')
    spread = max(statistics.pstdev(r[2]) for r in rows if len(r[2]) > 1) \
        if any(len(r[2]) > 1 for r in rows) else 0
    print('\n  offline agreement is NOT comparable across variants - each holds '
          'out\n  a different set of rows. The battle numbers are.')
    if spread:
        print(f'  worst per-variant spread across training seeds: '
              f'{spread:.1f} points. Any difference\n  smaller than that is '
              f'the seed talking, not the recipe.')


if __name__ == '__main__':
    main()
