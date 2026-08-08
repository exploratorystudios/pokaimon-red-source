import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT, nn_features as NF, nn_annotate as ANN
import nn_contract as C

class NNBrainGuard:
    """Trained policy, optionally refusing moves that provably cannot act."""
    def __init__(self, path, guard=True, label=None):
        m = np.load(path)
        C.validate_model(m, path)
        self.W1=m['W1'].astype(np.float32)*m['W1_scale']; self.b1=m['b1'].astype(np.float32)*m['b1_scale']
        self.W2=m['W2'].astype(np.float32)*m['W2_scale']; self.b2=m['b2'].astype(np.float32)*m['b2_scale']
        self.guard=guard; self.label=label or 'NN'
    def choose(self, side, other, rng):
        acts = BT.legal_actions(side, True)
        if len(acts)==1: return acts[0]
        x = np.array(NF.extract(side, other), np.float32)
        out = np.maximum(0.0, x @ self.W1 + self.b1) @ self.W2 + self.b2
        own_hp = x[NF.NMOVES*NF.PER_MOVE]
        best,bv,fallback=None,-1e18,None
        for a in acts:
            i=NF.action_index(side,a)
            if i is None: continue
            if fallback is None or out[i]>out[NF.action_index(side,fallback)]: fallback=a
            # a move that cannot possibly act is never the right choice
            if self.guard and not isinstance(a,tuple) and ANN.useless_move(x,a,own_hp):
                continue
            if out[i]>bv: best,bv=a,out[i]
        return best if best is not None else (fallback or acts[0])
