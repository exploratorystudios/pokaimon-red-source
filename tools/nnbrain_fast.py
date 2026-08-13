"""`nnbrain_fixed` vectorised - bit-identical scores, ~50x faster.

The reference implementation walks the quarter-square table one product at a
time because that is what the assembly does, and reading it next to the assembly
is the point. That is the right call for a reference, and the wrong call for the
inner loop of a tree search: profiling NN-guided MCTS put 75% of total runtime
inside `scores`, with `_mul` called 280,200 times for a single seven-turn battle.

Nothing here approximates anything. Every value is the same integer the
reference produces - the products are computed as a whole array instead of in a
Python loop, and the drain schedule becomes a reshape-and-sum over groups of
`DRAIN`, which is associative over exact integers and therefore identical. The
16-bit partial-overflow assert survives as a vectorised check on the same
quantities.

`nn_mcts_difftest.py` asserts equality against `nnbrain_fixed` over random
states; if that test fails this module is wrong and must not be used.

Use `NNBrainFixed` when the question is "what will the Game Boy do" and the cost
does not matter. Use this when the same numbers are needed a million times.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT
import nn_features_lean as NF
import nn_contract as C
from nnbrain_fixed import _Q8, INPUT_Q, IN_CLAMP, HIDDEN_SHIFT, DRAIN


def _dot_vec(inp, W, bias):
    """All products at once, then the reference's drain schedule as a sum.

    `inp` is (n,), `W` is (n, h). The reference adds DRAIN products into a
    16-bit partial, drains it into a 24-bit total, and repeats; summing each
    group and then summing the groups is the same integer, because Python ints
    do not overflow and the grouping is exactly preserved.
    """
    x = inp[:, None]
    prod = _Q8[x + W + 128] - _Q8[x - W + 128]      # (n, h), exact
    n, h = prod.shape
    assert n % DRAIN == 0, f'drain schedule needs n % {DRAIN} == 0, got {n}'
    groups = prod.reshape(n // DRAIN, DRAIN, h).sum(axis=1)   # per-group partial
    assert np.abs(groups).max() < 32768, 'partial overflowed 16 bits'
    return np.asarray(bias, dtype=np.int64) + groups.sum(axis=0)


class NNBrainFast:
    """Same arithmetic as NNBrainFixed, computed as array operations."""

    label = 'NN fixed-point (vectorised)'

    def __init__(self, path):
        m = np.load(path) if not hasattr(path, 'keys') else path
        C.validate_model(m, str(path))
        self.W1 = m['W1'].astype(np.int64)
        self.W2 = m['W2'].astype(np.int64)
        s1, s2 = float(m['W1_scale']), float(m['W2_scale'])
        sb1, sb2 = float(m['b1_scale']), float(m['b2_scale'])
        self.B1 = (np.round(m['b1'].astype(np.int64) * sb1 * 64.0 / s1)
                   .astype(np.int64)) >> 1
        self.B2 = (np.round(m['b2'].astype(np.int64) * sb2 / s2 * 64.0
                            / (s1 * 2 ** (HIDDEN_SHIFT + 1))).astype(np.int64)) >> 1

    def scores(self, x):
        xq = np.clip(np.round(np.asarray(x, dtype=np.float64) * (1 << INPUT_Q)),
                     0, IN_CLAMP).astype(np.int64)
        a1 = _dot_vec(xq, self.W1, self.B1)
        h = np.minimum(np.maximum(0, a1) >> HIDDEN_SHIFT, 255)
        # layer 2 sees h modulo 128 through the table; two extra x=64 products
        # restore the missing 64*w for each activation at or above 128
        total = _dot_vec(h & 127, self.W2, self.B2)
        return total + ((h >= 128).astype(np.int64)[:, None] * (64 * self.W2)).sum(axis=0)

    def choose(self, side, other, rng):
        acts = BT.legal_actions(side, True)
        if len(acts) == 1:
            return acts[0]
        out = self.scores(NF.extract(side, other))
        best, bv = None, None
        for a in acts:
            i = NF.action_index(side, a)
            if i is not None and (bv is None or out[i] > bv):
                best, bv = a, out[i]
        return best if best is not None else acts[0]
