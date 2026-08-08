"""Where does the trained policy diverge from its teacher?

Runs battles across all cores, asking both the MCTS teacher and the network for
a decision at every state, and categorises the disagreements by move type. Win
rate says the network is behind; this says what it is doing differently, which
is what tells you what to annotate next.
"""
import collections, os, random, sys
from multiprocessing import Pool, cpu_count

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

_W = {}


def _init(model, iters):
    import gen1_battle as BT, gen1_mcts as MC, ai_full_eval as FE, nn_features as NF
    from nnbrain_guard import NNBrainGuard
    BT.load(os.path.join(os.path.dirname(HERE), 'pokered.gbc'))
    _W.update(BT=BT, NF=NF, FE=FE,
              nn=NNBrainGuard(model, guard=False),
              mc=MC.MCTSBrain(iterations=iters, rollout_brain=FE.StatusBrain(),
                              allow_switch=True, seed=5))


def _kind(a, x, PM):
    if isinstance(a, tuple):
        return 'switch'
    b = a * PM
    if x[b + 5] > 0.5: return 'heal'
    if x[b] > 0:       return 'KO-dmg' if x[b + 3] > 0.5 else 'damage'
    if x[b + 6] > 0.001: return 'status'
    if x[b + 7] > 0 or x[b + 8] > 0 or x[b + 9] > 0: return 'stat'
    return 'nothing'


def _run(seed):
    BT, NF, FE = _W['BT'], _W['NF'], _W['FE']
    nn, mc = _W['nn'], _W['mc']
    PM = NF.PER_MOVE
    E, P = BT.Team(FE.ENEMY_TEAM), BT.Team(FE.PLAYER_TEAM)
    pb = FE.StatusBrain(); r = random.Random(seed)
    pairs = collections.Counter(); n = agree = 0
    for _ in range(40):
        if not E.alive() or not P.alive():
            break
        x = NF.extract(E, P)
        t = mc.choose(E, P, r); m = nn.choose(E, P, r)
        n += 1
        if t == m:
            agree += 1
        else:
            pairs[(_kind(t, x, PM), _kind(m, x, PM))] += 1
        if not BT.step(E, P, t, pb.choose(P, E, r), r):
            break
    return n, agree, pairs


def main():
    model = sys.argv[1]
    battles = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    iters = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    with Pool(cpu_count(), initializer=_init, initargs=(model, iters)) as pool:
        out = pool.map(_run, range(battles))
    n = sum(o[0] for o in out); agree = sum(o[1] for o in out)
    pairs = collections.Counter()
    for o in out:
        pairs.update(o[2])
    print(f'states compared {n}, agreement {100*agree/max(1,n):.0f}%')
    print('teacher -> network, most common disagreements:')
    for (tk, mk), c in pairs.most_common(8):
        print(f'  teacher {tk:<8} but network {mk:<8} {c:>5}  ({100*c/n:.1f}%)')


if __name__ == '__main__':
    main()
