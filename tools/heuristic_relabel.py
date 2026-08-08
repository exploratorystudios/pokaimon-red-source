"""Apply conservative battle-quality priors to MCTS visit labels.

This does not alter features or invent actions. It only reduces the target share
of moves that are visibly non-progressing in the recorded state, then
renormalises over legal actions.
"""
import sys
import numpy as np


def relabel(src, dst):
    d = np.load(src)
    X, Y, M = d['X'], d['Y'], d['M']
    out = Y.copy()
    affected = np.zeros(len(X), dtype=bool)

    for i in range(4):
        b = i * 8
        damage = X[:, b]
        heal = X[:, b + 5] > 0.5
        status = X[:, b + 6] > 0.02
        boost = X[:, b + 7] > 0.5

        # A move with none of damage, status, healing, or setup is a stall move.
        stall = (damage < 0.01) & ~heal & ~status & ~boost
        out[stall, i] *= 0.20
        affected |= stall & (M[:, i] > 0)

        # Do not spend a turn healing while already healthy.
        waste_heal = heal & (X[:, 32] > 0.65)
        out[waste_heal, i] *= 0.25
        affected |= waste_heal & (M[:, i] > 0)

        # Setup while critically hurt is usually a lost turn.
        unsafe_setup = boost & (X[:, 32] < 0.45)
        out[unsafe_setup, i] *= 0.40
        affected |= unsafe_setup & (M[:, i] > 0)

    out *= M
    sums = out.sum(axis=1, keepdims=True)
    fallback = (sums[:, 0] <= 0)
    out[fallback] = Y[fallback] * M[fallback]
    sums = out.sum(axis=1, keepdims=True)
    out /= np.maximum(sums, 1e-8)
    np.savez_compressed(dst, X=X, Y=out.astype(np.float32), M=M)
    print(f'wrote {dst}: {len(X):,} rows; affected {affected.mean()*100:.1f}%')


if __name__ == '__main__':
    relabel(sys.argv[1], sys.argv[2])
