"""What does the search actually change about the shipped policy's decisions?

Win rate says whether search helped; it does not say *where*. This walks real
battles and, at every enemy decision, asks both the bare network and the
NN-guided search for a move **on the identical state**, then classifies the
disagreements.

Both brains are queried on the same position and only one of them drives the
battle (`--driver`), so the state distribution is held fixed and the comparison
is like-for-like. Driving with the NN answers "what would search change about
the shipped AI's own game"; driving with the search answers the same question
over the positions search steers itself into, which are not the same positions.

Also reports certain/expected-KO compliance for both, because the MCTS teacher
regresses badly there (28.7% of certain-KO states passed up, mostly for Rest -
see AI_IMPROVEMENT_NOTES §KO audit) and an NN-guided search could inherit it.

    python tools/nn_mcts_disagree.py models/nn60_c70.npz --iters 128
"""
import argparse
import collections
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
import parallel_eval as PE
from nn_ko_audit import move_facts


def label_of(side, act):
    return 'SWITCH' if isinstance(act, tuple) else side.cur['moves'][act]


def ko_class(facts, hp, act):
    """(has_certain, has_expected, chose_nondamaging) for one decision."""
    certain = any(f['worst'] >= hp and f['worst'] > 0 for f in facts)
    expected = any(f['exp'] >= hp and f['exp'] > 0 for f in facts)
    if isinstance(act, tuple):
        nondmg = True
    else:
        nondmg = not facts[act]['damaging'] if act < len(facts) else True
    return certain, expected, nondmg


def probe(model, iters, pairs, seeds, driver='nn', ko_guard=False):
    nnspec = ('nnfixed', dict(model=model))
    mcspec = ('nnmcts', dict(model=model, iterations=iters, seed=5,
                             ko_guard=ko_guard))
    s = collections.Counter()
    swaps = collections.Counter()
    for eteam, pteam in pairs:
        for seed in seeds:
            nn = PE._build(nnspec)
            mc = PE._build(mcspec)
            pbrain = PE._build(('status', {}))
            rng = random.Random(seed)
            ernd, prnd = random.Random(seed ^ 0xE), random.Random(seed ^ 0x50)
            E, P = BT.Team(eteam), BT.Team(pteam)
            turns = 0
            while turns < BT.MAX_TURNS and E.alive() and P.alive():
                turns += 1
                # both brains see the same state; RNG copies keep the search
                # from consuming the driver's stream
                a_nn = nn.choose(E, P, random.Random(ernd.random()))
                a_mc = mc.choose(E, P, random.Random(ernd.random()))
                facts = move_facts(E.cur, P.cur)
                hp = P.cur['hp']
                s['decisions'] += 1
                if a_nn != a_mc:
                    s['disagree'] += 1
                    swaps[f'{label_of(E, a_nn)} -> {label_of(E, a_mc)}'] += 1
                for tag, act in (('nn', a_nn), ('mcts', a_mc)):
                    cert, exp, nondmg = ko_class(facts, hp, act)
                    if cert:
                        s[f'{tag}_certain_states'] += 1
                        if nondmg:
                            s[f'{tag}_certain_nondamage'] += 1
                    if exp:
                        s[f'{tag}_expected_states'] += 1
                        if nondmg:
                            s[f'{tag}_expected_nondamage'] += 1
                ea = a_mc if driver == 'mcts' else a_nn
                pa = pbrain.choose(P, E, prnd)
                if not BT.step(E, P, ea, pa, rng):
                    break
    return s, swaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', nargs='?',
                    default=os.path.join(ROOT, 'models/nn60_c70.npz'))
    ap.add_argument('--iters', type=int, default=128)
    ap.add_argument('--seeds', type=int, default=10)
    ap.add_argument('--team-pairs', type=int, default=3)
    ap.add_argument('--driver', choices=('nn', 'mcts'), default='nn')
    ap.add_argument('--ko-guard', action='store_true',
                    help='force a guaranteed kill instead of searching')
    a = ap.parse_args()

    pairs = PE.sample_team_pairs(a.team_pairs, seed=2468)
    seeds = range(7200, 7200 + a.seeds)
    s, swaps = probe(os.path.abspath(a.model), a.iters, pairs, seeds, a.driver,
                     a.ko_guard)

    n = s['decisions']
    print(f'model   {a.model}')
    print(f'search  NN-guided MCTS, {a.iters} iterations   (driver: {a.driver}'
          f'{", ko_guard" if a.ko_guard else ""})')
    print(f'\n{n:,} decisions, search disagreed on {s["disagree"]:,} '
          f'({100*s["disagree"]/max(1,n):.1f}%)')
    print(f'\n{"":22}{"certain-KO states":>19}{"passed up":>11}'
          f'{"expected-KO":>13}{"passed up":>11}')
    for tag, label in (('nn', 'NN alone (ROM)'), ('mcts', 'NN+MCTS')):
        cs, cn = s[f'{tag}_certain_states'], s[f'{tag}_certain_nondamage']
        es, en = s[f'{tag}_expected_states'], s[f'{tag}_expected_nondamage']
        print(f'{label:<22}{cs:>19,}{100*cn/max(1,cs):>10.2f}%'
              f'{es:>13,}{100*en/max(1,es):>10.2f}%')
    if swaps:
        print('\ntop changes the search makes:')
        for k, v in swaps.most_common(12):
            print(f'  {v:>5}  {k}')


if __name__ == '__main__':
    main()
