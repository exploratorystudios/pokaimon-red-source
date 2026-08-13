"""DAgger round: relabel the states the *policy* actually visits.

Training only on teacher-visited states leaves the policy blind wherever it
drifts. The first model showed this vividly: it used Lovely Kiss on 60% of turns
against the teacher's 20%, because sleep looks valuable and it never learned the
condition - the move does nothing once the target is already asleep, and the
teacher simply never visits "asleep foe, considering sleep again" often enough
to teach it.

So: play with the current policy, and label every state it reaches with the MCTS
teacher. Errors the policy actually makes get corrected, which is the whole
point of DAgger over plain behavioural cloning.

Usage: python nn_dagger.py [model.npz] [in.npz] [out.npz] [n_battles]
"""
import os
import random
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import gen1_battle as BT
import gen1_mcts as MC
import nn_features as NF
import nn_contract as C

BT.load(os.path.join(ROOT, 'pokered.gbc'))
import ai_full_eval as FE
from nn_dataset_mcts import POOL


class PolicyBrain:
    """Acts with the trained net; every state it reaches is labelled by MCTS."""

    def __init__(self, path, mcts, X, Y, M, epsilon=0.15, rng=None,
                 label_every=1, teacher_acts=False):
        m = np.load(path)
        C.validate_model(m, path)
        self.W1 = m['W1'].astype(np.float32) * m['W1_scale']
        self.b1 = m['b1'].astype(np.float32) * m['b1_scale']
        self.W2 = m['W2'].astype(np.float32) * m['W2_scale']
        self.b2 = m['b2'].astype(np.float32) * m['b2_scale']
        self.mcts = mcts
        self.X, self.Y, self.M = X, Y, M
        self.epsilon = epsilon
        self.rng = rng or random.Random(0)
        # Labelling every decision is mostly redundant: consecutive turns of one
        # battle are highly correlated, and an MCTS search per turn is the whole
        # cost. Sampling one in N buys a near-linear speedup for a fraction of
        # the information.
        self.label_every = max(1, label_every)
        # Base generation: the teacher both acts and labels, so the states
        # collected are the *teacher's* trajectory rather than the policy's.
        # DAgger deliberately wants the policy's states; a base imitation set
        # wants the teacher's. The search already runs every turn to produce the
        # label, so acting on its result costs nothing extra.
        self.teacher_acts = teacher_acts
        self._seen = 0

    def _forward(self, x):
        h = np.maximum(0.0, x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2

    def choose(self, side, other, rng):
        acts = BT.legal_actions(side, True)
        if len(acts) == 1:
            return acts[0]

        feats = NF.extract(side, other)
        self._seen += 1
        if self._seen % self.label_every:
            return self._act(side, acts, feats)
        vals, root_e = self.mcts.visit_policy(side, other)
        y = np.zeros(NF.NOUT, np.float32)
        m = np.zeros(NF.NOUT, np.float32)
        for act, v in zip(root_e, vals):
            i = NF.action_index(side, act)
            if i is None:
                continue
            y[i], m[i] = v, 1.0     # visit share; every legal action is labelled
        if m.sum() >= 2:
            self.X.append(feats)
            self.Y.append(y)
            self.M.append(m)

        if self.teacher_acts:
            return root_e[max(range(len(root_e)), key=lambda i: vals[i])]
        return self._act(side, acts, feats)

    def _act(self, side, acts, feats):
        # act with the policy, so the states collected are the policy's own.
        # a little exploration keeps it from riding one groove all game.
        if self.rng.random() < self.epsilon:
            return acts[self.rng.randrange(len(acts))]
        out = self._forward(np.array(feats, np.float32))
        best, bv = None, -1e18
        for a in acts:
            i = NF.action_index(side, a)
            if i is not None and out[i] > bv:
                best, bv = a, out[i]
        return best if best is not None else acts[0]


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'nn_mcts_model.npz')
    src = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'nn_mcts_dataset.npz')
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, 'nn_dagger_dataset.npz')
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 150

    old = np.load(src)
    C.validate_archive(old, src)
    C.validate_dataset(old['X'], old['Y'], old['M'], src)
    X, Y, M = list(old['X']), list(old['Y']), list(old['M'])
    before = len(X)

    rng = random.Random(777)
    mcts = MC.MCTSBrain(iterations=300, rollout_brain=FE.StatusBrain(),
                        allow_switch=True, seed=11)
    brain = PolicyBrain(model, mcts, X, Y, M, rng=rng)
    opponents = [FE.DamageBrain(), FE.StatusBrain(), FE.StageBrain()]

    t0 = time.time()
    for b in range(n):
        eteam = rng.sample(POOL, 3)
        pteam = rng.sample(POOL, 3)
        BT.run_battle(brain, opponents[b % 3], eteam, pteam, seed=50_000 + b)
        if (b + 1) % 25 == 0:
            print(f'  [{b+1}/{n}] +{len(X)-before:,} new rows, '
                  f'{time.time()-t0:.0f}s', flush=True)

    Xa, Ya, Ma = np.array(X, np.float32), np.array(Y, np.float32), np.array(M, np.float32)
    C.validate_dataset(Xa, Ya, Ma, out)
    np.savez_compressed(out, X=Xa, Y=Ya, M=Ma,
                        format_version=np.int64(C.FORMAT_VERSION),
                        feature_schema=np.str_(C.SCHEMA), pool_version=np.int64(C.POOL_VERSION))
    print(f'\nwrote {out}: {before:,} -> {len(X):,} rows '
          f'(+{len(X)-before:,} from the policy\'s own states)')


if __name__ == '__main__':
    main()
