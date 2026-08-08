"""What is the network actually doing during its long battles?

The gauntlet says the networks take 114 turns per battle against the status
heuristic's 49, and win less while doing it. That is a description, not a
diagnosis. Before annotating anything, this asks *which actions* fill those
turns - the same move-usage instrumentation that revealed the sleep-window bug,
where the number that mattered was "Lovely Kiss re-cast 249 times", not the win
rate.

Classifies every enemy decision as one of:

  damage   deals damage
  heal     Rest or Recover
  stat     a stat move that changes something
  status   a status move that can land
  NOTHING  a move with no damage, no stat effect and zero landing chance -
           provably useless, the class the annotator already masks
  switch

and reports the mix separately for long battles, so a stall shows up as a shift
rather than an average.

    python nn_stall_probe.py out_3d/nn_model.npz --runs 2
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
BT.load(os.path.join(ROOT, 'pokered.gbc'))

import ai_full_eval as FE
import gen1_damage as G
import gen1_stages as SG
import gen1_status as ST
import parallel_eval as PE
import rom_player as RP
import rom_progression as RPG
from nn_gauntlet import is_town
from nn_playthrough import LEVEL_MARGIN

LONG = 60


def classify(side, other, act):
    if isinstance(act, tuple):
        return 'SWITCH', 'switch'
    name = side.cur['moves'][act]
    rec = BT.MOVETABLE[G.MOVES[name]]
    if rec['effect'] == BT.HEAL_EFFECT:
        return name, 'heal'
    if BT.expected_damage(rec, side.cur, other.cur) > 0:
        return name, 'damage'
    if SG.stat_effect(rec) is not None:
        return name, 'stat'
    chance, _ = ST.landing_chance(rec, other.cur['status'],
                                  tuple(other.cur['types']))
    return name, ('status' if chance > 0 else 'NOTHING')


def probe(spec, runs, seed0=90000, player='status'):
    use_long = collections.Counter()
    kind = collections.Counter()
    kind_long = collections.Counter()
    lens = []
    for r in range(runs):
        seed = seed0 + r
        player_obj = RP.Player(starter='CHARMANDER')
        rng = random.Random(seed)
        battles = 0
        for mc, fights, wild in RPG.chunks(starter='CHARMANDER'):
            local = [m['level'] for _, _, mm in fights for m in mm]
            cap = max(local + player_obj.levels() + [5]) + LEVEL_MARGIN
            near = [(l, s) for l, s in wild if l <= cap]
            player_obj.consider_catch(near)
            player_obj.grind(near, 3, rng)
            if is_town(mc):
                player_obj.heal()
            for label, idx, eteam in fights:
                pteam, parts = player_obj.battle_team(size=3, foe=eteam[0])
                if not pteam:
                    player_obj.heal()
                    continue
                brain, opp = PE._build(spec), PE._build((player, {}))
                E, P = BT.Team(eteam), BT.Team(pteam)
                ernd = random.Random(seed ^ 0xE)
                prnd = random.Random(seed ^ 0x50)
                rr = random.Random(seed * 977 + battles)
                turns, seq = 0, []
                while turns < BT.MAX_TURNS and E.alive() and P.alive():
                    turns += 1
                    ea = brain.choose(E, P, ernd)
                    pa = opp.choose(P, E, prnd)
                    seq.append(classify(E, P, ea))
                    if not BT.step(E, P, ea, pa, rr):
                        break
                lens.append(turns)
                for nm, k in seq:
                    kind[k] += 1
                    if turns >= LONG:
                        kind_long[k] += 1
                        use_long[nm] += 1
                battles += 1
                for pm, m in zip(parts, P.mons):
                    pm.hp_frac = m['hp'] / max(1, m['maxhp'])
                    pm.status = m['status']
                if len(P.alive()):
                    player_obj.award([(m['name'].upper(), m['level'])
                                      for m in eteam], parts)
                if all(m.hp_frac <= 0 for m in player_obj.team):
                    player_obj.heal()
    return kind, kind_long, use_long, lens


def report(tag, kind, kind_long, use_long, lens):
    lens = sorted(lens)
    n = max(1, len(lens))
    long_n = sum(1 for l in lens if l >= LONG)
    print(f'\n=== {tag} ===')
    print(f'  {n} battles: median {lens[n//2]} turns, '
          f'90th pct {lens[int(n*0.9)]}, max {lens[-1]}')
    print(f'  battles over {LONG} turns: {long_n} ({100*long_n/n:.0f}%) '
          f'- they hold {sum(kind_long.values())} of '
          f'{sum(kind.values())} decisions')
    tot = max(1, sum(kind.values()))
    print('  action mix, all battles :',
          {k: f'{100*v/tot:.0f}%' for k, v in kind.most_common()})
    if kind_long:
        tl = max(1, sum(kind_long.values()))
        print('  action mix, LONG only   :',
              {k: f'{100*v/tl:.0f}%' for k, v in kind_long.most_common()})
        print('  most used in LONG       :', dict(use_long.most_common(6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*')
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--player', default='status')
    ap.add_argument('--reference', action='store_true')
    a = ap.parse_args()
    specs = [(os.path.basename(m), ('nnfixed', {'model': os.path.abspath(m)}))
             for m in a.models]
    if a.reference or not specs:
        specs += [('status heuristic', ('status', {}))]
    for tag, spec in specs:
        report(tag, *probe(spec, a.runs, player=a.player))


if __name__ == '__main__':
    main()
