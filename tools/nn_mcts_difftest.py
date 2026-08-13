"""`nnbrain_fast` must equal `nnbrain_fixed` exactly, or it must not be used.

The fast brain is only legitimate because it is the *same integers*, not a close
approximation - the whole project rests on the host-side model and the ROM
agreeing score for score. This asserts that over random battle states drawn from
the real pool, plus adversarial inputs at the clamp boundaries where the Q6
saturation and the 128-correction pass are most likely to diverge.

    python tools/nn_mcts_difftest.py [model.npz] [--states 400]
"""
import argparse
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
import nn_features_lean as NF
from nnbrain_fixed import NNBrainFixed
from nnbrain_fast import NNBrainFast

BT.load(os.path.join(ROOT, 'pokered.gbc'))


def random_states(n, seed=11):
    """Feature vectors from real positions reached by real play."""
    import ai_full_eval as FE
    from nn_dataset_mcts import POOL
    rng = random.Random(seed)
    brain = FE.StatusBrain()
    out = []
    while len(out) < n:
        E = BT.Team(rng.sample(POOL, 3))
        P = BT.Team(rng.sample(POOL, 3))
        r = random.Random(rng.randrange(1 << 30))
        for _ in range(rng.randrange(1, 14)):
            if not (E.alive() and P.alive()):
                break
            if not BT.step(E, P, brain.choose(E, P, r), brain.choose(P, E, r), r):
                break
        if E.alive() and P.alive():
            out.append(np.asarray(NF.extract(E, P), dtype=np.float64))
    return out


def edge_states(n, nfeat, seed=12):
    """Values at and past the Q6 clamp, where saturation behaviour matters."""
    rng = np.random.default_rng(seed)
    rows = [np.zeros(nfeat), np.full(nfeat, 1.5), np.full(nfeat, 96 / 64.0),
            np.full(nfeat, -0.5)]
    for _ in range(n):
        rows.append(rng.choice([0.0, 0.5, 1.0, 1.5, 96 / 64.0, 2.0, -1.0],
                               size=nfeat))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', nargs='?',
                    default=os.path.join(ROOT, 'models/nn60_c70.npz'))
    ap.add_argument('--states', type=int, default=300)
    a = ap.parse_args()

    ref, fast = NNBrainFixed(a.model), NNBrainFast(a.model)
    nfeat = ref.W1.shape[0]
    states = random_states(a.states) + edge_states(a.states // 2, nfeat)

    bad = 0
    for i, x in enumerate(states):
        r = np.asarray(ref.scores(x), dtype=np.int64)
        f = np.asarray(fast.scores(x), dtype=np.int64)
        if not np.array_equal(r, f):
            bad += 1
            if bad <= 3:
                print(f'  MISMATCH state {i}\n    ref  {r}\n    fast {f}')
    print(f'{len(states)} states  ({a.states} from play, '
          f'{len(states)-a.states} adversarial)')
    if bad:
        print(f'FAIL: {bad} mismatched')
        return 1
    print('PASS: fast brain is bit-identical to the reference')
    return 0


if __name__ == '__main__':
    sys.exit(main())
