"""Validate a training pool against what gen1_battle.py actually simulates.

`POOL` decides what every dataset can possibly teach, and a move the simulator
does not model is worse than a missing move: it is silently treated as something
else, so the teacher learns a strategy that will not transpire in the ROM.
`gen1_battle.py` lists its gaps in its own docstring; this turns that list into a
check.

Reports, per Pokemon: unmodelled move effects, and what the pool covers in
aggregate - sleep, paralysis, healing, setup, and the pairings that matter.

    python nn_pool_check.py
"""
import collections
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
import gen1_damage as G
import gen1_stages as SG
import gen1_status as ST
from nn_dataset_mcts import POOL

BT.load(os.path.join(ROOT, 'pokered.gbc'))

E = ST.EFFECTS.get

# Effects gen1_battle.py + gen1_effects.py still do not simulate. Everything
# else that appears in a real trainer party is now implemented; this list is
# what is left, and none of it occurs in the 391 parties in the game.
#
# A move carrying one of these is resolved as an ordinary attack or an ordinary
# miss, which is worse than an obvious failure: the teacher learns a strategy
# the ROM will not reproduce.
UNMODELLED = {
    'SUBSTITUTE_EFFECT': 'Substitute',
    'MIMIC_EFFECT': 'Mimic',
    'TRANSFORM_EFFECT': 'Transform',
}

BY_ID = {E(name): (name, why) for name, why in UNMODELLED.items()
         if E(name) is not None}


def is_setup(rec):
    if rec['power']:
        return False
    eff = SG.stat_effect(rec)
    if eff is None:
        return False
    stat, delta, on_self, _ = eff
    return (on_self and delta > 0) or (not on_self and delta < 0)


def primary_status(rec):
    return ST.PRIMARY.get(rec['effect'])


def main():
    print(f'{len(POOL)} Pokemon\n')
    problems = 0
    caps = collections.Counter()
    pairings = collections.Counter()
    for mon in POOL:
        flags, kinds = [], set()
        for name in mon['moves']:
            if name not in G.MOVES:
                print(f'  {mon["name"]}: UNKNOWN MOVE {name}')
                problems += 1
                continue
            rec = BT.MOVETABLE[G.MOVES[name]]
            bad = BY_ID.get(rec['effect'])
            if bad:
                flags.append(f'{name} ({bad[1]})')
            st = primary_status(rec)
            if st == ST.SLEEP:
                kinds.add('sleep')
            elif st == ST.PARALYSIS:
                kinds.add('para')
            elif st == ST.POISON:
                kinds.add('poison')
            if rec['effect'] == BT.HEAL_EFFECT:
                kinds.add('rest' if rec['num'] == BT.REST else 'heal')
            if is_setup(rec):
                kinds.add('setup')
        for k in kinds:
            caps[k] += 1
        if 'sleep' in kinds and 'setup' in kinds:
            pairings['sleep+setup'] += 1
        if 'sleep' in kinds and ('heal' in kinds or 'rest' in kinds):
            pairings['sleep+heal'] += 1
        if 'setup' in kinds and ('heal' in kinds or 'rest' in kinds):
            pairings['setup+heal'] += 1
        tag = ','.join(sorted(kinds)) or '-'
        print(f'  {mon["name"]:<12} {"/".join(mon["types"] and [str(t) for t in []]) or "":<2}'
              f'{tag:<28}{" ".join(mon["moves"])}')
        for f in flags:
            print(f'      UNMODELLED: {f}')
            problems += 1

    print(f'\ncoverage across the pool:')
    for k in ('sleep', 'para', 'poison', 'setup', 'heal', 'rest'):
        print(f'  {k:<8}{caps[k]:>3} Pokemon')
    print(f'\npairings on one moveset (what a policy can actually learn):')
    for k in ('sleep+setup', 'sleep+heal', 'setup+heal'):
        print(f'  {k:<14}{pairings[k]:>3} Pokemon')

    n = len(POOL)
    print(f'\nteam combinations: {n*(n-1)*(n-2)//6:,} per side')
    if problems:
        print(f'\n{problems} problem(s): a move the simulator does not model is '
              'resolved as something else, so the teacher learns a strategy the '
              'ROM will not reproduce.')
        return 1
    print('\nno unmodelled effects')
    return 0


if __name__ == '__main__':
    sys.exit(main())
