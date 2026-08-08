"""The NN brain as the Game Boy will actually compute it.

Every arithmetic step here mirrors the assembly exactly - Q6 inputs clamped to a
byte, quarter-square multiply through the halved table, 16-bit partial sums
drained into a 24-bit total every 4 terms, ReLU/shift/clamp to a byte hidden
layer. If this loses in battle, the assembly is not worth writing.

Offline argmax agreement with the float model was 96.8%, but agreement has been
a poor predictor of battle strength throughout this project, so the number that
decides shipping is the win rate, not this.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT
import nn_features_lean as NF
import nn_contract as C

INPUT_Q = 6
IN_CLAMP = 96          # features are bounded by construction; the asm clamps too
HIDDEN_SHIFT = 6       # SH(7) minus the 1 already folded into the halved table
DRAIN = 4              # terms per 16-bit partial before draining to 24 bits

# q8[n] = floor(n*n/8); q8[x+w] - q8[x-w] == (x*w)>>1 to within 1
_Q8 = np.array([(n * n) // 8 for n in range(-128, 256)], dtype=np.int64)


def _mul(x, w):
    """Halved quarter-square product, exactly as the table lookup gives it."""
    return _Q8[x + w + 128] - _Q8[x - w + 128]


def _dot(inp, W, bias):
    """One layer, with the drain schedule the assembly uses."""
    total = np.array(bias, dtype=np.int64)
    partial = np.zeros_like(total)
    for i in range(0, len(inp), DRAIN):
        for j in range(i, min(i + DRAIN, len(inp))):
            partial = partial + _mul(int(inp[j]), W[j])
        assert np.abs(partial).max() < 32768, 'partial overflowed 16 bits'
        total = total + partial
        partial = np.zeros_like(total)
    return total


def _dot_hidden(inp, W, bias):
    """Layer 2 with the ROM's exact 128..255 correction pass."""
    inp = np.asarray(inp, dtype=np.int64)
    low = inp & 127
    total = _dot(low, W, bias)
    # The normal table pass sees h modulo 128. Two extra x=64 products add
    # the missing (128*w)/2 = 64*w for each high activation.
    return total + ((inp >= 128).astype(np.int64)[:, None] * (64 * W)).sum(axis=0)


class NNBrainFixed:
    label = 'NN fixed-point (GB)'

    def __init__(self, path):
        m = np.load(path)
        C.validate_model(m, path)
        self.W1 = m['W1'].astype(np.int64)
        self.W2 = m['W2'].astype(np.int64)
        s1, s2 = float(m['W1_scale']), float(m['W2_scale'])
        sb1, sb2 = float(m['b1_scale']), float(m['b2_scale'])
        # biases are baked in pre-scaled, so the accumulator just starts there
        self.B1 = (np.round(m['b1'].astype(np.int64) * sb1 * 64.0 / s1)
                   .astype(np.int64)) >> 1
        self.B2 = (np.round(m['b2'].astype(np.int64) * sb2 / s2 * 64.0
                            / (s1 * 2 ** (HIDDEN_SHIFT + 1))).astype(np.int64)) >> 1

    def scores(self, x):
        xq = np.clip(np.round(np.asarray(x) * (1 << INPUT_Q)), 0, IN_CLAMP).astype(np.int64)
        a1 = _dot(xq, self.W1, self.B1)
        h = np.minimum(np.maximum(0, a1) >> HIDDEN_SHIFT, 255)
        return _dot_hidden(h, self.W2, self.B2)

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
