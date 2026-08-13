"""Weight-shared move head: score every move with the same weights.

The shipped topology is 60 -> 40 -> 6 dense, so each output slot owns a private
row of W2 and nothing ties slot 0's meaning to slot 2's. Measured consequence
(nn_slotbias_romtest.py, on hardware): feeding identical features into all four
move slots moves the scores by ~13,700, permuting a real moveset changes the
chosen move in 83.8% of positions, and the policy declines a working attack in
46.9% of the states where it has one. The Route 3 Lass's Jigglypuff never uses
POUND because POUND sits in slot 1, the slot the model penalises hardest.

Here the four move logits come from one shared scorer applied to each slot:

    move logit j = f([ move_j's ten features , the twenty globals ])

Permuting the moveset permutes the logits and nothing else, so the chosen *move*
cannot change. That is a property of the architecture, not something training
has to discover, which matters because the current training clearly does not
discover it.

The two switch logits keep a small private head over the globals. They address a
rolling window over the living bench rather than interchangeable slots, so there
is no permutation symmetry to enforce there, and sharing the move scorer with
them would be wrong - a switch is not a move and has no move features.

Weights are stored as float. This is a prototype for measuring whether the
architecture fixes the behaviour; int8 export and the ROM's fixed-point pipeline
are a separate job and only worth doing if it does.

    python tools/nn_shared_head.py train data.npz out.npz [--hidden 24] [--epochs 300]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import nn_contract as C

NEG = -1e9
NMOVES, PER_MOVE = C.NMOVES, C.PER_MOVE
NGLOB = C.NFEAT - NMOVES * PER_MOVE          # 20
MOVE_IN = PER_MOVE + NGLOB                   # 30


def split(X):
    """(N, 60) -> per-slot move inputs (N, 4, 30) and globals (N, 20)."""
    X = np.asarray(X, np.float32)
    if X.ndim == 1:
        X = X[None, :]
    mv = X[:, :NMOVES * PER_MOVE].reshape(-1, NMOVES, PER_MOVE)
    gl = X[:, NMOVES * PER_MOVE:]
    tiled = np.repeat(gl[:, None, :], NMOVES, axis=1)
    return np.concatenate([mv, tiled], axis=2), gl


class SharedHead:
    """Four move logits from one shared scorer, two switch logits from globals."""

    label = 'shared move head'

    def __init__(self, path=None, hidden=24, hidden_sw=16, rng=None):
        if path is not None:
            m = np.load(path)
            self.p = {k: m[k].astype(np.float32) for k in
                      ('W1', 'b1', 'w2', 'b2', 'S1', 'sb1', 'S2', 'sb2')}
            return
        rng = rng or np.random.default_rng(0)
        self.p = dict(
            W1=rng.normal(0, np.sqrt(2.0 / MOVE_IN), (MOVE_IN, hidden)).astype(np.float32),
            b1=np.zeros(hidden, np.float32),
            w2=rng.normal(0, np.sqrt(2.0 / hidden), (hidden,)).astype(np.float32),
            b2=np.zeros(1, np.float32),
            S1=rng.normal(0, np.sqrt(2.0 / NGLOB), (NGLOB, hidden_sw)).astype(np.float32),
            sb1=np.zeros(hidden_sw, np.float32),
            S2=rng.normal(0, np.sqrt(2.0 / hidden_sw), (hidden_sw, 2)).astype(np.float32),
            sb2=np.zeros(2, np.float32))

    def forward(self, X):
        p = self.p
        S, G = split(X)
        A = np.maximum(0.0, S @ p['W1'] + p['b1'])          # (N, 4, H)
        zm = A @ p['w2'] + p['b2']                          # (N, 4)
        Hs = np.maximum(0.0, G @ p['S1'] + p['sb1'])        # (N, Hs)
        zs = Hs @ p['S2'] + p['sb2']                        # (N, 2)
        return np.concatenate([zm, zs], axis=1), (S, A, G, Hs)

    def scores(self, x):
        z, _ = self.forward(np.asarray(x, np.float32)[None, :]
                            if np.ndim(x) == 1 else x)
        return z[0] if np.ndim(x) == 1 else z

    def save(self, path):
        np.savez(path, **self.p, arch=np.array('shared_head_v1'),
                 nfeat=np.int64(C.NFEAT), nout=np.int64(C.NOUT))


class SharedHeadBrain(SharedHead):
    """Battle brain over the shared head, same interface as NNBrainFixed."""

    label = 'NN shared move head'

    def choose(self, side, other, rng):
        import gen1_battle as BT
        import nn_features_lean as NF
        acts = BT.legal_actions(side, True)
        if len(acts) == 1:
            return acts[0]
        out = self.scores(np.asarray(NF.extract(side, other), np.float32))
        best, bv = None, None
        for a in acts:
            i = NF.action_index(side, a)
            if i is not None and (bv is None or out[i] > bv):
                best, bv = a, out[i]
        return best if best is not None else acts[0]


def masked_softmax(z, M):
    z = np.where(M > 0, z, NEG)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z) * (M > 0)
    return e / np.maximum(e.sum(axis=1, keepdims=True), 1e-12)


def train(ds, out, hidden=24, epochs=300, lr=0.05, temp=0.5, batch=256):
    import nn_train_ce as CE
    X, T, M = CE.load(ds, temp, False)
    W = CE.row_weights(np.load(ds)['Y'], M)
    rng = np.random.default_rng(4242)
    idx = rng.permutation(len(X))
    nte = int(0.2 * len(X))
    te, tr = idx[:nte], idx[nte:]

    net = SharedHead(hidden=hidden, rng=rng)
    p = net.p
    n = len(tr)
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            b = tr[order[s:s + batch]]
            x, t, m, w = X[b], T[b], M[b], W[b][:, None]
            z, (S, A, G, Hs) = net.forward(x)
            pr = masked_softmax(z, m)
            dz = (pr - t) * (m > 0) * w / len(b)
            dzm, dzs = dz[:, :NMOVES], dz[:, NMOVES:]
            # shared move head: every slot contributes to the same gradients
            dA = dzm[:, :, None] * p['w2'][None, None, :]
            dA *= (A > 0)
            gw2 = np.einsum('nsh,ns->h', A, dzm)
            gb2 = dzm.sum()
            gW1 = np.einsum('nsi,nsh->ih', S, dA)
            gb1 = dA.sum(axis=(0, 1))
            # switch head
            dHs = (dzs @ p['S2'].T) * (Hs > 0)
            gS2 = Hs.T @ dzs
            gsb2 = dzs.sum(axis=0)
            gS1 = G.T @ dHs
            gsb1 = dHs.sum(axis=0)
            for k, g in (('W1', gW1), ('b1', gb1), ('w2', gw2),
                         ('b2', np.array([gb2], np.float32)),
                         ('S1', gS1), ('sb1', gsb1), ('S2', gS2), ('sb2', gsb2)):
                p[k] -= lr * g.astype(np.float32)
        if (ep + 1) % 100 == 0:
            z, _ = net.forward(X[te])
            pr = masked_softmax(z, M[te])
            ce = -np.mean(np.sum(T[te] * np.log(np.maximum(pr, 1e-12)), axis=1))
            print(f'  epoch {ep+1:4d}  cross-entropy {ce:.4f}', flush=True)

    z, _ = net.forward(X[te])
    pred = np.argmax(np.where(M[te] > 0, z, NEG), axis=1)
    teach = np.argmax(np.where(M[te] > 0, T[te], NEG), axis=1)
    print(f'\nagreement with teacher argmax: {100*np.mean(pred == teach):.1f}%')
    net.save(out)
    print(f'wrote {out}')
    return net


def main():
    if len(sys.argv) < 4 or sys.argv[1] != 'train':
        print(__doc__)
        return 1

    def arg(name, default, cast=float):
        return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default
    train(sys.argv[2], sys.argv[3],
          hidden=arg('--hidden', 24, int), epochs=arg('--epochs', 300, int),
          lr=arg('--lr', 0.05, float), temp=arg('--temp', 0.5, float))
    return 0


if __name__ == '__main__':
    sys.exit(main())
