"""Reshape a playthrough dataset by battle outcome, and measure whether it helps.

The idea under test: most non-boss battles in a playthrough are hopeless for the
enemy - a level 14 Bug Catcher against a level 40 player - so the states they
produce may be noise, and the wins may be worth more than one row each.

This is an **opinion about which real states matter**, not a correction of wrong
labels, and this project has a long record of those measuring worse: the
`dominated_by` mask cost 3 points, the `--sleep-window` relabel cost 10, while
masking provably impossible actions was worth 15. So it is off by default and
gated behind a measurement.

Two specific hazards worth naming before reading any result:

  **Survivorship bias.** Labels are MCTS visit counts - the teacher's judgement
  about the position, which does not depend on how the battle later ended.
  Dropping lost battles keeps the states that happened to go well and teaches
  "positions where you win" rather than "how to play". The early decisions in a
  battle the enemy eventually loses are often perfectly good.

  **Duplication is not weighting.** Repeating winning rows multiplies their
  gradient contribution and their share of the held-out split; it does not add
  information. It is equivalent to a learning-rate increase on that subset.

    python nn_outcome_filter.py raw.npz out.npz --drop-nonboss-losses
    python nn_outcome_filter.py raw.npz out.npz --repeat-wins 2
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nn_contract as C


def reshape(X, Y, M, prov, drop_nonboss_losses=False, drop_all_losses=False,
            repeat_wins=1, keep_fraction=1.0, rng=None):
    """Returns index array into the original rows."""
    rng = rng or np.random.default_rng(20260806)
    boss = prov[:, 0] == 1
    won = prov[:, 1] == 1
    keep = np.ones(len(X), bool)

    if drop_all_losses:
        keep &= won
    elif drop_nonboss_losses:
        loss_nonboss = (~boss) & (~won)
        if keep_fraction < 1.0:
            # thin them rather than remove them outright
            r = rng.random(len(X))
            keep &= ~(loss_nonboss & (r > keep_fraction))
        else:
            keep &= ~loss_nonboss

    idx = np.flatnonzero(keep)
    if repeat_wins > 1:
        extra = np.flatnonzero(keep & won)
        idx = np.concatenate([idx] + [extra] * (repeat_wins - 1))
    rng.shuffle(idx)
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('dst')
    ap.add_argument('--drop-nonboss-losses', action='store_true')
    ap.add_argument('--drop-all-losses', action='store_true')
    ap.add_argument('--repeat-wins', type=int, default=1)
    ap.add_argument('--keep-fraction', type=float, default=0.0,
                    help='keep this share of non-boss losses instead of none')
    a = ap.parse_args()

    d = np.load(a.src)
    C.validate_archive(d, a.src)
    if 'prov' not in d or not len(d['prov']):
        raise SystemExit(f'{a.src} has no per-row provenance; regenerate with '
                         'the current nn_playthrough.py')
    X, Y, M, prov = d['X'], d['Y'], d['M'], d['prov']
    boss, won = prov[:, 0] == 1, prov[:, 1] == 1
    print(f'{a.src}: {len(X):,} rows')
    print(f'  boss {boss.sum():,} ({100*boss.mean():.1f}%), '
          f'enemy won {won.sum():,} ({100*won.mean():.1f}%)')
    print(f'  non-boss losses {(((~boss)&(~won)).sum()):,} '
          f'({100*((~boss)&(~won)).mean():.1f}%)')

    idx = reshape(X, Y, M, prov,
                  drop_nonboss_losses=a.drop_nonboss_losses,
                  drop_all_losses=a.drop_all_losses,
                  repeat_wins=a.repeat_wins,
                  keep_fraction=a.keep_fraction if a.keep_fraction else 1.0)
    X2, Y2, M2, p2 = X[idx], Y[idx], M[idx], prov[idx]
    C.validate_dataset(X2, Y2, M2, a.dst)
    np.savez_compressed(a.dst, X=X2, Y=Y2, M=M2, prov=p2,
                        format_version=np.int64(C.FORMAT_VERSION),
                        feature_schema=np.str_(C.SCHEMA),
                        pool_version=np.int64(C.POOL_VERSION),
                        source=np.str_(str(d['source']) if 'source' in d else ''))
    b2, w2 = p2[:, 0] == 1, p2[:, 1] == 1
    print(f'wrote {a.dst}: {len(X2):,} rows '
          f'({100*len(X2)/len(X):.0f}% of original)')
    print(f'  boss {100*b2.mean():.1f}%, enemy won {100*w2.mean():.1f}%')


if __name__ == '__main__':
    main()
