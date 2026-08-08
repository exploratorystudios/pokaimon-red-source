"""Train the policy on MCTS labels, with action masking.

Differences from the solver-labelled trainer:

  - the output head covers moves *and* switch slots, and which are legal varies
    per row, so the loss is masked - an illegal action must not be trained
    toward zero, and must never win an argmax
  - labels come from a teacher that can see status, stat stages and switching

Scored on value forfeited rather than argmax agreement: most states have several
near-equivalent options, so agreement is dominated by coin-flips on ties while
forfeited value measures what the choice actually costs.

Usage: python nn_train_mcts.py [dataset.npz] [out.npz]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import nn_features as NF
import nn_contract as C

HIDDEN = 40
EPOCHS = 400
BATCH = 256
LR = 0.03
SEED = 4242
NEG = -1e9        # masked-out logit


def load(path):
    d = np.load(path)
    C.validate_archive(d, path, stage='ko_train')
    if int(d['ko_repeat']) != 1:
        raise ValueError(f'{path}: integrated recipe requires ko_repeat=1')
    X, Y, M = d['X'], d['Y'], d['M']
    C.validate_dataset(X, Y, M, path)
    # targets are visit shares: renormalise over legal actions, do not centre
    for i in range(len(Y)):
        m = M[i] > 0
        s = Y[i][m].sum()
        if s > 0:
            Y[i][m] /= s
        Y[i][~m] = 0.0
    return X, Y, M


def init(nin, nhid, nout, rng):
    return dict(
        W1=rng.normal(0, np.sqrt(2.0 / nin), (nin, nhid)).astype(np.float32),
        b1=np.zeros(nhid, np.float32),
        W2=rng.normal(0, np.sqrt(2.0 / nhid), (nhid, nout)).astype(np.float32),
        b2=np.zeros(nout, np.float32))


def forward(p, X):
    h = np.maximum(0.0, X @ p['W1'] + p['b1'])
    return h, h @ p['W2'] + p['b2']


def train(Xtr, Ytr, Mtr, rng):
    p = init(Xtr.shape[1], HIDDEN, Ytr.shape[1], rng)
    n = len(Xtr)
    for ep in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            b = order[s:s + BATCH]
            x, y, m = Xtr[b], Ytr[b], Mtr[b]
            h, out = forward(p, x)
            d = (out - y) * m * (2.0 / len(b))     # masked: illegal -> no gradient
            gW2 = h.T @ d
            gb2 = d.sum(0)
            dh = (d @ p['W2'].T) * (h > 0)
            gW1 = x.T @ dh
            gb1 = dh.sum(0)
            for k, g in (('W1', gW1), ('b1', gb1), ('W2', gW2), ('b2', gb2)):
                p[k] -= LR * g
        if (ep + 1) % 100 == 0:
            _, o = forward(p, Xtr)
            mse = float(((o - Ytr) ** 2 * Mtr).sum() / Mtr.sum())
            print(f'  epoch {ep+1:4d}  masked mse {mse:.5f}', flush=True)
    return p


def score(pred, Y, M):
    """Value forfeited by following pred instead of the teacher."""
    masked = np.where(M > 0, pred, NEG)
    choice = np.argmax(masked, axis=1)
    bestv = np.where(M > 0, Y, NEG).max(axis=1)
    got = Y[np.arange(len(Y)), choice]
    hit = (choice == np.argmax(np.where(M > 0, Y, NEG), axis=1))
    return hit.mean(), float(np.mean(bestv - got))


def quantize(p):
    q = {}
    for k in ('W1', 'W2', 'b1', 'b2'):
        s = max(float(np.abs(p[k]).max()), 1e-8) / 127.0
        q[k] = np.clip(np.round(p[k] / s), -127, 127).astype(np.int8)
        q[k + '_scale'] = np.float32(s)
    return q


def dequant(q):
    return {k: q[k].astype(np.float32) * q[k + '_scale']
            for k in ('W1', 'b1', 'W2', 'b2')}


def main():
    global HIDDEN, EPOCHS
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    if '--hidden' in sys.argv:
        HIDDEN = int(sys.argv[sys.argv.index('--hidden') + 1])
    if HIDDEN != C.NHIDDEN:
        raise SystemExit(f'integration contract requires --hidden {C.NHIDDEN}, got {HIDDEN}')
    if '--epochs' in sys.argv:
        EPOCHS = int(sys.argv[sys.argv.index('--epochs') + 1])
    ds = args[0] if args else os.path.join(ROOT, 'nn_mcts_dataset.npz')
    out = args[1] if len(args) > 1 else os.path.join(ROOT, 'nn_mcts_model.npz')
    # strip the flag values out of the positional list
    flags = {'--hidden', '--epochs'}
    vals = {sys.argv[sys.argv.index(f) + 1] for f in flags if f in sys.argv}
    args = [a for a in args if a not in vals]
    ds = args[0] if args else ds
    out = args[1] if len(args) > 1 else out
    X, Y, M = load(ds)
    print(f'dataset: {X.shape[0]:,} rows, {X.shape[1]} features, {Y.shape[1]} outputs')
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(X))
    nte = int(0.2 * len(X))
    te, tr = idx[:nte], idx[nte:]
    p = train(X[tr], Y[tr], M[tr], rng)

    _, pf = forward(p, X[te])
    a, l = score(pf, Y[te], M[te])
    print(f'\nfloat model    : agreement {100*a:.1f}%  value forfeited {l:.4f}')
    q = quantize(p)
    _, pq = forward(dequant(q), X[te])
    qa, ql = score(pq, Y[te], M[te])
    print(f'int8 model     : agreement {100*qa:.1f}%  value forfeited {ql:.4f}')

    # baseline: highest expected damage (feature 0 of each move block), which is
    # what the shipped AI does. Switch actions are never chosen by it.
    dmg = np.full_like(Y[te], NEG)
    dmg[:, :NF.NMOVES] = X[te][:, 0:NF.NMOVES * NF.PER_MOVE:NF.PER_MOVE]
    ba, bl = score(dmg, Y[te], M[te])
    print(f'greedy baseline: agreement {100*ba:.1f}%  value forfeited {bl:.4f}')
    print(f'\nimprovement over greedy: {100*(bl-ql)/max(1e-9,bl):+.1f}% less value lost')

    np.savez(out, **q, **C.metadata())
    C.validate_model(np.load(out), out)
    size = sum(q[k].size for k in ('W1', 'b1', 'W2', 'b2'))
    print(f'wrote {out}  ({size} int8 weights = {size/1024:.1f} KB)')


if __name__ == '__main__':
    main()
