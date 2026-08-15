"""Train the policy with masked softmax + cross-entropy.

The MSE trainer regresses the teacher's visit *distribution*, which rewards
predicting the average histogram rather than committing to the right action.
That produced the observed failure: models that beat greedy on the offline
metric they were optimising, while oscillating between spamming one move and
never using it, at every data volume and capacity we tried.

Cross-entropy optimises what we actually take at inference - the argmax over
legal actions. `--temp` sharpens the target first: temp 1.0 keeps the raw visit
shares, lower values concentrate mass on the search's preferred action, and
`--onehot` goes all the way to the argmax.

The softmax is masked to legal actions, so illegal moves neither receive
gradient nor compete in the normalisation.

`--balance` additionally weights rows by the inverse frequency of the *kind* of
action the teacher chose, because how often a status or setup decision arises is
a fact about the roster rather than about the policy, and average cross-entropy
otherwise concedes the rare classes.

Usage: python nn_train_ce.py data.npz out.npz [--hidden 40] [--temp 0.5] [--onehot]
                             [--balance [--balance-alpha 0.5]]
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import nn_contract as C

NEG = -1e9


def arg(name, default, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def row_weights(Y, M, floor=0.15):
    """Weight rows by how decisive the teacher was.

    Nearly half of all rows are near-ties where the search barely preferred its
    pick - those labels are mostly sampling noise, and training on them equally
    teaches the model to imitate coin flips. Weighting by the margin between
    best and second-best concentrates learning on decisions that actually
    matter, without discarding the rest entirely.
    """
    import numpy as np
    w = np.full(len(Y), floor, np.float32)
    for i, (y, m) in enumerate(zip(Y, M)):
        v = np.sort(y[m > 0])
        if len(v) > 1:
            w[i] = floor + (1.0 - floor) * min(1.0, (v[-1] - v[-2]) / 0.3)
    return w / w.mean()


def action_class(x, i):
    """What kind of action slot `i` is, read off the feature columns."""
    if i >= 4:
        return 'switch'
    b = i * 10
    if x[b + 0] > 0:
        return 'damage'
    if x[b + 5] > 0:
        return 'heal'
    if x[b + 6] > 0:
        return 'status'
    if x[b + 7] > 0 or x[b + 8] > 0 or x[b + 9] > 0:
        return 'stat'
    return 'dead'


def class_weights(X, Y, M, alpha=0.5):
    """Correct for how rare each kind of decision is in the data.

    The roster, not the teacher, decides how often a status decision comes up:
    11 of 994 trainer Pokemon carry Sing, and status choices are 5.3% of rows
    against damage's 53%. Average cross-entropy is therefore minimised by
    getting the common case right and conceding the rare one, which is exactly
    what the measurement showed - the student took Sing on 72% of the turns it
    could land where its teacher took 90%.

    This is a sampling correction, not a thumb on the scale: it does not say a
    status move is better than an attack, only that a status decision should
    count as much per decision as an attack does. Weighting by inverse
    frequency to the power alpha (0.5 = sqrt, the conservative default) rather
    than fully, because full inverse frequency hands a 20x multiplier to a
    class with a few hundred examples and overfits it.
    """
    import collections
    import numpy as np
    lab = Y.argmax(1)
    cls = [action_class(X[i], int(lab[i])) for i in range(len(X))]
    freq = collections.Counter(cls)
    n = len(cls)
    w = np.array([(n / (len(freq) * freq[c])) ** alpha for c in cls], np.float32)
    return w / w.mean()


def load(path, temp, onehot):
    d = np.load(path)
    C.validate_archive(d, path, stage='ko_train')
    if int(d['ko_repeat']) != 1:
        raise ValueError(f'{path}: integrated recipe requires ko_repeat=1')
    X, Y, M = d['X'].astype(np.float32), d['Y'].astype(np.float32), d['M'].astype(np.float32)
    C.validate_dataset(X, Y, M, path)
    T = np.zeros_like(Y)
    for i in range(len(Y)):
        m = M[i] > 0
        y = np.clip(Y[i][m], 0, None)
        if y.sum() <= 0:
            y = np.ones_like(y)
        if onehot:
            t = np.zeros_like(y)
            t[int(np.argmax(y))] = 1.0
        else:
            t = y ** (1.0 / max(1e-3, temp))
            t = t / t.sum() if t.sum() > 0 else np.ones_like(y) / len(y)
        T[i][m] = t
    return X, T, M


def masked_softmax(z, M):
    z = np.where(M > 0, z, NEG)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z) * (M > 0)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def main():
    ds = sys.argv[1]
    out = sys.argv[2]
    hidden = arg('--hidden', C.NHIDDEN, int)
    if hidden != C.NHIDDEN:
        raise SystemExit(f'integration contract requires --hidden {C.NHIDDEN}, got {hidden}')
    epochs = arg('--epochs', 300, int)
    temp = arg('--temp', 0.5, float)
    onehot = '--onehot' in sys.argv
    lr = arg('--lr', 0.05, float)
    batch = 256

    X, T, M = load(ds, temp, onehot)
    Yraw_all = np.load(ds)['Y']
    W = row_weights(Yraw_all, M) if '--no-weight' not in sys.argv else np.ones(len(X), np.float32)
    if '--balance' in sys.argv:
        W = W * class_weights(X, Yraw_all, M, alpha=arg('--balance-alpha', 0.5))
        W = W / W.mean()
    # The init/shuffle seed is worth a CLI flag because it is worth *sweeping*:
    # holding data and recipe fixed and changing only this moved full-battle win
    # rate from 26.4% to 38.4% across three seeds. Any comparison of two recipes
    # from one training run each is reading that noise.
    seed = 4242
    if '--seed' in sys.argv:
        seed = int(sys.argv[sys.argv.index('--seed') + 1])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    nte = int(0.2 * len(X))
    te, tr = idx[:nte], idx[nte:]
    nin, nout = X.shape[1], T.shape[1]

    p = dict(W1=rng.normal(0, np.sqrt(2.0 / nin), (nin, hidden)).astype(np.float32),
             b1=np.zeros(hidden, np.float32),
             W2=rng.normal(0, np.sqrt(2.0 / hidden), (hidden, nout)).astype(np.float32),
             b2=np.zeros(nout, np.float32))

    # --init warm-starts from an existing model, which is what fine-tuning one
    # dataset's policy on another needs. Prefer the float weights the previous
    # run stored: restarting from the int8 tensors would bake a round of
    # quantization error into the initial point of every fine-tune, and that
    # error compounds with each hop.
    init = arg('--init', '', str)
    if init:
        m = np.load(init)
        if 'W1_float' in m:
            for k in ('W1', 'b1', 'W2', 'b2'):
                p[k] = m[k + '_float'].astype(np.float32)
            src = 'float weights'
        else:
            for k in ('W1', 'b1', 'W2', 'b2'):
                p[k] = m[k].astype(np.float32) * float(m[k + '_scale'])
            src = 'dequantized int8 (no float weights stored)'
        for k, shape in (('W1', (nin, hidden)), ('W2', (hidden, nout))):
            if p[k].shape != shape:
                raise SystemExit(f'--init {init}: {k} is {p[k].shape}, need {shape}')
        print(f'warm start from {init} ({src}); lr {lr}')

    def fwd(X):
        h = np.maximum(0.0, X @ p['W1'] + p['b1'])
        return h, h @ p['W2'] + p['b2']

    n = len(tr)
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            b = tr[order[s:s + batch]]
            x, t, m, w = X[b], T[b], M[b], W[b][:, None]
            h, z = fwd(x)
            s_ = masked_softmax(z, m)
            d = (s_ - t) * (m > 0) * w / len(b)  # softmax + CE gradient, margin-weighted
            gW2 = h.T @ d; gb2 = d.sum(0)
            dh = (d @ p['W2'].T) * (h > 0)
            gW1 = x.T @ dh; gb1 = dh.sum(0)
            for k, g in (('W1', gW1), ('b1', gb1), ('W2', gW2), ('b2', gb2)):
                p[k] -= lr * g
        if (ep + 1) % 100 == 0:
            _, z = fwd(X[tr])
            s_ = masked_softmax(z, M[tr])
            ce = -np.sum(T[tr] * np.log(np.maximum(s_, 1e-12))) / len(tr)
            print(f'  epoch {ep+1:4d}  cross-entropy {ce:.4f}', flush=True)

    def agreement(pred, Yv, Mv):
        choice = np.argmax(np.where(Mv > 0, pred, NEG), axis=1)
        best = np.argmax(np.where(Mv > 0, Yv, NEG), axis=1)
        return float((choice == best).mean())

    Yraw = np.load(ds)['Y']
    _, z = fwd(X[te])
    print(f'\nfloat agreement with teacher argmax: {100*agreement(z, Yraw[te], M[te]):.1f}%')

    q = {}
    for k in ('W1', 'W2', 'b1', 'b2'):
        sc = max(float(np.abs(p[k]).max()), 1e-8) / 127.0
        q[k] = np.clip(np.round(p[k] / sc), -127, 127).astype(np.int8)
        q[k + '_scale'] = np.float32(sc)
    dq = {k: q[k].astype(np.float32) * q[k + '_scale'] for k in ('W1', 'b1', 'W2', 'b2')}
    h = np.maximum(0.0, X[te] @ dq['W1'] + dq['b1'])
    zq = h @ dq['W2'] + dq['b2']
    print(f'int8  agreement with teacher argmax: {100*agreement(zq, Yraw[te], M[te]):.1f}%')
    print(f'   (teacher agrees with itself ~79%; greedy baseline ~33%)')

    # keep the float weights so a later --init is exact rather than dequantized
    floats = {k + '_float': p[k].astype(np.float32)
              for k in ('W1', 'b1', 'W2', 'b2')}
    np.savez(out, **q, **floats, **C.metadata())
    C.validate_model(np.load(out), out)
    size = sum(q[k].size for k in ('W1', 'b1', 'W2', 'b2'))
    print(f'wrote {out} ({size} int8 weights = {size/1024:.1f} KB)')


if __name__ == '__main__':
    main()
