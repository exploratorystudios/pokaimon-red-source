"""Settle the graded-sleep-counter question on a full-scale dataset.

`rom52_v2` replaced the two binary sleep indicators (features 42 and 45) with
the remaining sleep counter as turns/7. That is the only way a policy can tell a
free window worth spending from one that ends this turn - but on 7,600 rows it
measured +6 with raw labels and -3 with annotated, which is inside the noise.
This script decides it on real data.

Both variants are trained from the *same* MCTS states and labels; the binary
copy is produced by thresholding the sleep columns, so nothing else differs.
Both are then scored in full battles across several matchups, which is the only
metric that has ever predicted play strength in this project.

    python nn_sleep_ablation.py out/nn_dataset_raw.npz --out out/ablation

Exit status is 0 either way; read the verdict. If binary wins, revert the two
hunks named at the bottom of the output and rebuild.
"""
import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nn_contract as C

SLEEP_COLS = (42, 45)


def sh(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=HERE, check=True,
                   stdout=subprocess.DEVNULL)


def binarise(src, dst):
    """The same rows with the sleep counter collapsed back to an indicator."""
    d = np.load(src)
    C.validate_archive(d, src)
    X = d['X'].copy()
    for col in SLEEP_COLS:
        X[:, col] = (X[:, col] > 0).astype(X.dtype)
    np.savez_compressed(dst, X=X, Y=d['Y'], M=d['M'],
                        format_version=np.int64(C.FORMAT_VERSION),
                        feature_schema=np.str_(C.SCHEMA))


def train(raw, out, tag, epochs):
    annot = os.path.join(out, f'{tag}.annot.npz')
    tr = os.path.join(out, f'{tag}.train.npz')
    be = os.path.join(out, f'{tag}.bench.npz')
    model = os.path.join(out, f'{tag}.model.npz')
    sh(os.path.join(HERE, 'nn_annotate.py'), raw, annot)
    sh(os.path.join(HERE, 'nn_ko_relabel.py'), annot, tr, be, '--repeat', 1)
    sh(os.path.join(HERE, 'nn_train_ce.py'), tr, model,
       '--hidden', C.NHIDDEN, '--epochs', epochs, '--onehot')
    C.validate_model(np.load(model), model)
    return model


def score(model, kind, seeds, pairs, procs):
    """Mean win rate over matchups, against both reference opponents.

    Seeds match nn_benchmark.battles so these numbers sit on the same scale as
    results.json. Scoring on the default seed-1234 matchups instead put the same
    model 22 points higher, which is exactly the single-matchup trap the project
    already learned once.
    """
    from parallel_eval import evaluate_multi
    out = {}
    for opp in ('damage', 'status'):
        wr, _, _, usage, per = evaluate_multi((kind, {'model': model}),
                                              (opp, {}), range(7200, 7200 + seeds),
                                              pairs, procs)
        out[opp] = dict(win=wr, per_matchup=per, usage=usage)
    out['mean_win'] = (out['damage']['win'] + out['status']['win']) / 2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('raw', help='rom52_v2 dataset from nn_dataset_parallel.py')
    ap.add_argument('--out', default='ablation')
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--seeds', type=int, default=50)
    ap.add_argument('--team-pairs', type=int, default=6)
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from parallel_eval import sample_team_pairs
    # the held-out sample nn_benchmark uses, not the seed-1234 default
    pairs = sample_team_pairs(a.team_pairs, seed=2468)

    binary_raw = os.path.join(a.out, 'raw_binary.npz')
    binarise(a.raw, binary_raw)

    print('training graded (rom52_v2, shipped default)', flush=True)
    graded = train(a.raw, a.out, 'graded', a.epochs)
    print('training binary (rom52_v1 sleep semantics)', flush=True)
    binary = train(binary_raw, a.out, 'binary', a.epochs)

    # The binary model must be *fed* binary features, which is what
    # 'binsleep' does; scoring it through the graded extractor would measure a
    # train/serve mismatch rather than the feature.
    print(f'\nscoring {a.seeds} seeds x {len(pairs)} matchups', flush=True)
    g = score(graded, 'nnfixed', a.seeds, pairs, a.procs)
    b = score(binary, 'binsleep', a.seeds, pairs, a.procs)

    n = a.seeds * len(pairs)
    err = 100.0 * (0.25 / n) ** 0.5      # 1 s.e. on a win rate near 50%
    print(f'\n{"variant":<12}{"vs damage":>12}{"vs status":>12}{"mean":>10}')
    for tag, r in (('graded', g), ('binary', b)):
        print(f'{tag:<12}{r["damage"]["win"]:>11.1f}%{r["status"]["win"]:>11.1f}%'
              f'{r["mean_win"]:>9.1f}%')
    delta = g['mean_win'] - b['mean_win']
    print(f'\n{n} battles per cell; 1 s.e. ~{err:.1f} points, '
          f'so a real difference needs roughly {2.8 * err:.1f}')
    print(f'graded - binary = {delta:+.1f} points')
    if abs(delta) < 2.8 * err:
        print('VERDICT: inside noise. Keep whichever is already integrated; the '
              'graded counter is the default only because it is a strict '
              'refinement, not because it is proven.')
    elif delta > 0:
        print('VERDICT: keep the graded counter (rom52_v2). Nothing to change.')
    else:
        print('VERDICT: revert to the binary indicator. Two hunks:\n'
              '  tools/nn_features_lean.py  status_bits() -> 1.0 if s == ST.SLEEP\n'
              '  engine/battle/trainer_ai.asm  AIPolicyStatusBits -> ld a, 64\n'
              'then retrain from the binary dataset and rebuild the ROM.')

    import json
    with open(os.path.join(a.out, 'ablation.json'), 'w') as f:
        json.dump(dict(graded=g, binary=b, delta=delta, battles_per_cell=n), f,
                  indent=2)
    print(f'\nwrote {os.path.join(a.out, "ablation.json")}')


if __name__ == '__main__':
    main()
