"""Fully autonomous training loop. Start it and come back to a result.

Each round:
  1. collect data  (round 0: MCTS self-play; later rounds: DAgger on the best
     policy so far, so the states collected are the ones it actually reaches)
  2. train several model sizes on everything collected so far
  3. **evaluate each in real battles** and keep the best
  4. repeat

Selection is on battle win rate, never on offline loss. That distinction is not
academic here: earlier models beat the greedy baseline by 42% on offline value
while losing to a three-rule heuristic 18% to 42% in actual battles. Offline
scoring asks "given the teacher's states, do you rank actions well"; battles ask
"given the states you drive yourself into, do you play well".

Everything lands in --out, and the loop is resumable: state.json records
progress so a killed session can be restarted with the same command.

    python tools/run_auto.py --rounds 4 --battles 400 --out out
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def sh(*cmd, quiet=False):
    cmd = [str(c) for c in cmd]
    if not quiet:
        print('  $', ' '.join(os.path.basename(c) for c in cmd), flush=True)
    p = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if p.returncode:
        print(p.stdout[-1500:]); print(p.stderr[-1500:])
        raise SystemExit(f'failed: {cmd[1]}')
    return p.stdout


def battle_score(model, iters, seeds, procs, team_pairs=None):
    """Win rate against both opponents, averaged over several team matchups.

    Never score on one fixed matchup: the same model measured 12% on one team
    pair and 25/38/45% on three others from the same pool. Selecting on a single
    matchup can be wrong by 20+ points.
    """
    from parallel_eval import evaluate_multi, sample_team_pairs
    team_pairs = team_pairs or sample_team_pairs()
    spec = ('nnfixed', dict(model=model, path_dir=HERE))
    out = {}
    total = 0.0
    for label, pspec in (('damage', ('damage', {})), ('status', ('status', {}))):
        wr, turns, pleft, usage, per_pair = evaluate_multi(
            spec, pspec, seeds, team_pairs, procs)
        out[label + '_per_matchup'] = [round(x) for x in per_pair]
        tot = sum(usage.values()) or 1
        out[label] = dict(win=wr, turns=turns,
                          usage={k: round(100 * v / tot)
                                 for k, v in sorted(usage.items(),
                                                    key=lambda kv: -kv[1])[:4]})
        total += wr
    out['mean'] = total / 2
    return out


def reference_scores(iters, seeds, procs, team_pairs=None):
    from parallel_eval import evaluate_multi, sample_team_pairs
    team_pairs = team_pairs or sample_team_pairs()
    ref = {}
    for name, spec in (('status heuristic', ('status', {})),
                       ('MCTS teacher',
                        ('mcts', dict(iterations=iters, allow_switch=True, seed=5)))):
        tot = 0.0
        for pspec in (('damage', {}), ('status', {})):
            wr, _, _, _, _ = evaluate_multi(spec, pspec, seeds, team_pairs, procs)
            tot += wr
        ref[name] = tot / 2
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=4)
    ap.add_argument('--battles', type=int, default=400, help='per round')
    ap.add_argument('--iters', type=int, default=1000, help='MCTS strength')
    ap.add_argument('--hidden', default='40', help='fixed ROM topology; only 40 is accepted')
    ap.add_argument('--losses', default='ce',
                    help='fixed ROM recipe; only masked one-hot CE is accepted')
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--eval-seeds', type=int, default=80)
    ap.add_argument('--procs', type=int, default=os.cpu_count())
    ap.add_argument('--out', default=os.path.join(ROOT, 'auto_out'))
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    state_path = os.path.join(a.out, 'state.json')
    state = json.load(open(state_path)) if os.path.exists(state_path) else {
        'round': 0, 'history': [], 'best': None, 'best_score': -1.0}
    data = os.path.join(a.out, 'dataset.npz')
    best_model = os.path.join(a.out, 'best_model.npz')
    seeds = list(range(7000, 7000 + a.eval_seeds))
    sizes = [int(h) for h in a.hidden.split(',')]
    if sizes != [40]:
        raise SystemExit('ROM integration contract requires --hidden 40')
    if [x.strip() for x in a.losses.split(',')] != ['ce']:
        raise SystemExit('ROM integration pipeline requires --losses ce')

    import gen1_battle as BT
    import nn_features as NF
    BT.load(os.path.join(ROOT, 'pokered.gbc'))   # falls back to move_table.json
    # stale-bundle guard: a dataset carries its feature count, and training a
    # model against a different extractor fails silently rather than loudly
    print(f'feature vector: NFEAT={NF.NFEAT}, PER_MOVE={NF.PER_MOVE}', flush=True)
    if NF.NFEAT != 52:
        raise SystemExit(f'stale bundle: NFEAT={NF.NFEAT}, expected 52')

    if not state['history']:
        print('reference points (same battles, same seeds):', flush=True)
        ref = reference_scores(a.iters, seeds, a.procs)
        for k, v in ref.items():
            print(f'  {k:<18}{v:.0f}% mean win', flush=True)
        state['reference'] = ref

    t_start = time.time()
    while state['round'] < a.rounds:
        r = state['round']
        print(f'\n=== round {r+1}/{a.rounds} ===', flush=True)

        # ---- 1. collect
        if r == 0 or state['best'] is None:
            sh(sys.executable, os.path.join(HERE, 'nn_dataset_parallel.py'),
               '--battles', a.battles, '--iters', a.iters,
               '--procs', a.procs, '--out', data)
        else:
            # DAgger: label the states the current best policy actually reaches
            # numpy appends .npz when the name lacks it, so keep the suffix
            tmp = data.replace('.npz', '.new.npz')
            sh(sys.executable, os.path.join(HERE, 'nn_dagger.py'),
               best_model, data, tmp, a.battles // 2)
            shutil.move(tmp, data)
        # annotate: strip labels pointing at provably impossible actions.
        # ~16% of MCTS labels are status moves aimed at an already-statused
        # target, and training on them is what produced a policy using sleep on
        # 43% of turns against the teacher's 23%. Removing them took the network
        # from 20%/22% to 35%/50% - more than data, capacity, loss or DAgger.
        clean = data.replace('.npz', '.annot.npz')
        sh(sys.executable, os.path.join(HERE, 'nn_annotate.py'), data, clean,
           quiet=True)
        train_data = data.replace('.npz', '.rom52.train.npz')
        bench_data = data.replace('.npz', '.rom52.bench.npz')
        sh(sys.executable, os.path.join(HERE, 'nn_ko_relabel.py'),
           clean, train_data, bench_data, '--repeat', 1, quiet=True)
        rows = int(np.load(train_data)['X'].shape[0])
        print(f'  dataset: {rows:,} rows (annotated, KO-aware, ROM52)', flush=True)

        # ---- 2/3. train each size, score it in battle, keep the best
        round_results = []
        for loss in [l.strip() for l in a.losses.split(',')]:
            for h in sizes:
                m = os.path.join(a.out, f'model_r{r}_{loss}_h{h}.npz')
                if loss == 'ce':
                    sh(sys.executable, os.path.join(HERE, 'nn_train_ce.py'),
                       train_data, m, '--hidden', h, '--epochs', a.epochs,
                       '--onehot', quiet=True)
                else:
                    sh(sys.executable, os.path.join(HERE, 'nn_train_mcts.py'),
                       train_data, m, '--hidden', h, '--epochs', a.epochs, quiet=True)
                sc = battle_score(m, a.iters, seeds, a.procs)
                params = int(np.load(m)['W1'].size + np.load(m)['W2'].size)
                print(f'  {loss:<4} hidden {h:>3} ({params:>5} w): '
                      f'damage {sc["damage"]["win"]:.0f}%  status {sc["status"]["win"]:.0f}%'
                      f'  mean {sc["mean"]:.0f}%', flush=True)
                print(f'       usage {sc["status"]["usage"]}', flush=True)
                round_results.append(dict(round=r, loss=loss, hidden=h, rows=rows,
                                          params=params, **sc))
                if sc['mean'] > state['best_score']:
                    state['best_score'] = sc['mean']
                    state['best'] = m
                    shutil.copy(m, best_model)
                    print(f'       ** new best ({sc["mean"]:.0f}% mean) **', flush=True)

        state['history'].extend(round_results)
        state['round'] = r + 1
        json.dump(state, open(state_path, 'w'), indent=2)

    # ---- final report
    print(f'\n=== done in {(time.time()-t_start)/3600:.2f}h ===', flush=True)
    for k, v in state.get('reference', {}).items():
        print(f'  {k:<18}{v:.0f}%')
    print(f'  {"best network":<18}{state["best_score"]:.0f}%  ({state["best"]})')
    best = state['best_score']
    ref = state.get('reference', {})
    if ref and best < max(ref.values()):
        print('\n  the network still trails the best reference. More rows is the '
              'first thing to try; if it plateaus, the limit is capacity or '
              'features, not data.')
    sh(sys.executable, os.path.join(HERE, 'nn_export.py'), best_model,
       os.path.join(a.out, 'ai_policy_weights.asm'))
    json.dump(state, open(state_path, 'w'), indent=2)
    print(f'\nartefacts in {a.out}')


if __name__ == '__main__':
    main()
