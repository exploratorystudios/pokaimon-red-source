"""Audit the one thing a trainer AI must never get wrong: passing up a kill.

`results.json` reports certain/expected-KO compliance, but only over the
teacher's held-out states with the teacher's own labels. That answers "would it
rank the kill first in positions the teacher visited". It does not answer "in
the positions it drives itself into, does it actually press the kill" - and this
project has been burned repeatedly by exactly that difference.

This runs real battles and audits every enemy decision:

  certain KO   a move whose *minimum* roll on a hit finishes the player, at raw
               accuracy >= 230 - the same condition as feature 2
  expected KO  a move whose accuracy-weighted expected damage finishes the
               player - feature 3

and reports how often, with one available, the AI chose something that deals no
damage at all (a status move, a stat move, a heal) or switched away.

    python nn_ko_audit.py out/nn_model.npz [more_models.npz ...]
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
import gen1_damage as G
import gen1_stages as SG
import parallel_eval as PE

BT.load(os.path.join(ROOT, 'pokered.gbc'))


def move_facts(me, foe):
    """Per move: expected damage, on-hit minimum, and whether it can damage."""
    out = []
    for i, name in enumerate(me['moves']):
        rec = BT.MOVETABLE[G.MOVES[name]]
        exp = BT.expected_damage(rec, me, foe)
        if rec['power'] and exp > 0:
            dist = BT._dist_for(rec, me, foe)
            on_hit = [d for _, d in dist if d > 0]
            worst = min(on_hit, default=0) if rec['acc'] >= 230 else 0
        else:
            worst = 0
        out.append(dict(idx=i, name=name, rec=rec, exp=exp, worst=worst,
                        damaging=exp > 0))
    return out


def audit(spec, pairs, seeds):
    s = collections.Counter()
    misses = collections.Counter()
    for eteam, pteam in pairs:
        for seed in seeds:
            ebrain, pbrain = PE._build(spec), PE._build(('status', {}))
            rng = random.Random(seed)
            ernd, prnd = random.Random(seed ^ 0xE), random.Random(seed ^ 0x50)
            E, P = BT.Team(eteam), BT.Team(pteam)
            turns = 0
            while turns < BT.MAX_TURNS and E.alive() and P.alive():
                turns += 1
                ea = ebrain.choose(E, P, ernd)
                pa = pbrain.choose(P, E, prnd)
                facts = move_facts(E.cur, P.cur)
                hp = P.cur['hp']
                certain = [f for f in facts if f['worst'] >= hp and f['worst'] > 0]
                expected = [f for f in facts if f['exp'] >= hp and f['exp'] > 0]
                s['decisions'] += 1
                for tag, avail in (('certain', certain), ('expected', expected)):
                    if not avail:
                        continue
                    s[f'{tag}_states'] += 1
                    if isinstance(ea, tuple):
                        s[f'{tag}_switched'] += 1
                        s[f'{tag}_nondamage'] += 1
                        misses[f'{tag}:SWITCH'] += 1
                    elif not facts[ea]['damaging']:
                        s[f'{tag}_nondamage'] += 1
                        misses[f'{tag}:{facts[ea]["name"]}'] += 1
                    elif facts[ea] not in avail:
                        # it attacked, just not with a finisher
                        s[f'{tag}_weaker_attack'] += 1
                if not BT.step(E, P, ea, pa, rng):
                    break
    return s, misses


def report(label, s, misses):
    print(f'\n=== {label} ===')
    print(f'{s["decisions"]:,} decisions')
    for tag in ('certain', 'expected'):
        n = s[f'{tag}_states']
        if not n:
            print(f'  {tag}-KO states: none')
            continue
        nd = s[f'{tag}_nondamage']
        wk = s[f'{tag}_weaker_attack']
        sw = s[f'{tag}_switched']
        print(f'  {tag}-KO available in {n:,} states')
        print(f'    chose a non-damaging action : {nd:,} ({100*nd/n:.2f}%)'
              f'{"   <-- REGRESSION" if nd else "   clean"}')
        print(f'    of which switches           : {sw:,}')
        print(f'    attacked, but not a finisher: {wk:,} ({100*wk/n:.1f}%)')
    if misses:
        top = ', '.join(f'{k} x{v}' for k, v in misses.most_common(6))
        print(f'  passed-up kills by move: {top}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', default=[])
    ap.add_argument('--seeds', type=int, default=25)
    ap.add_argument('--team-pairs', type=int, default=6)
    ap.add_argument('--reference', action='store_true',
                    help='also audit the status heuristic and MCTS teacher')
    a = ap.parse_args()
    pairs = PE.sample_team_pairs(a.team_pairs, seed=2468)
    seeds = range(7200, 7200 + a.seeds)

    for m in a.models:
        s, miss = audit(('nnfixed', dict(model=os.path.abspath(m))), pairs, seeds)
        report(os.path.basename(m), s, miss)
    if a.reference:
        for label, spec in (('status heuristic', ('status', {})),
                            ('MCTS-300 teacher', ('mcts', dict(iterations=300)))):
            s, miss = audit(spec, pairs, seeds)
            report(label, s, miss)


if __name__ == '__main__':
    main()
