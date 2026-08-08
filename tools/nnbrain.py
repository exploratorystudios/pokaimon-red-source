import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT, nn_features as NF
import nn_contract as C

class NNBrain:
    """Plays with the trained int8 policy: extract features, forward, mask, argmax."""
    label = 'NN (int8)'
    def __init__(self, path):
        m = np.load(path)
        C.validate_model(m, path)
        self.W1 = m['W1'].astype(np.float32)*m['W1_scale']
        self.b1 = m['b1'].astype(np.float32)*m['b1_scale']
        self.W2 = m['W2'].astype(np.float32)*m['W2_scale']
        self.b2 = m['b2'].astype(np.float32)*m['b2_scale']
    def choose(self, side, other, rng):
        acts = BT.legal_actions(side, True)
        if len(acts) == 1: return acts[0]
        x = np.array(NF.extract(side, other), np.float32)
        h = np.maximum(0.0, x @ self.W1 + self.b1)
        out = h @ self.W2 + self.b2
        best, bv = None, -1e18
        for a in acts:
            i = NF.action_index(side, a)
            if i is None: continue
            if out[i] > bv: best, bv = a, out[i]
        return best if best is not None else acts[0]
