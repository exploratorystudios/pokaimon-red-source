"""Score a policy by what it costs the player, over a real playthrough.

Win rate is the wrong headline for progression data and will mislead you. The
game's trainers are fixed and the player gets stronger, so *every* brain loses
most battles - the shipped model, a greedy damage brain and the MCTS teacher all
land in the same narrow band, and the metric saturates exactly like the
six-matchup benchmark did.

What separates them is how expensive they are to beat. A trainer that takes four
extra turns, drops two of the player's Pokemon and forces a trip back to the
Centre is doing its job even though it loses. So this measures, over the same
scripted playthrough with the same player and the same seeds:

  turns          how long the player is detained
  player faints  how many Pokemon the enemy takes down
  wins           still reported, because a trainer that wins is doing best of all

HP removed is deliberately *not* reported: `BT.Team` resets its mons to full
health on construction, so the caller's list is never mutated and any attempt to
read HP back out of it returns a flat 0%. Faints carry the same signal without
the false precision.

The player is held identical across brains - same team, same levels, same
decisions - so the only variable is the enemy policy.

    python nn_playthrough_eval.py out/nn_model.npz models/nn52_ko.npz:binsleep
    python nn_playthrough_eval.py out/nn_model.npz --boss-only
"""
import argparse
import collections
import os
import random
import sys
from multiprocessing import Pool, cpu_count

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
BT.load(os.path.join(ROOT, 'pokered.gbc'))

import ai_full_eval as FE
import parallel_eval as PE
import rom_player as RP
import rom_progression as RPG
from nn_playthrough import BOSSES, LEVEL_MARGIN


def _one(args):
    """One playthrough in a worker. Runs are independent, so this scales."""
    spec, seed, boss_only, team_size, wild = args
    return _measure_one(spec, seed, boss_only, team_size, wild)


def _check_parallelism(runs, procs, what='runs'):
    """Warn when the job count starves the cores.

    Every one of these harnesses parallelises across whole playthroughs, because
    a single playthrough is sequential - team state carries forward. So the pool
    is capped at the number of runs, and asking for 8 runs on 32 cores leaves 24
    idle. There is no way to split a run; the fix is to ask for more of them.
    """
    if procs > 1 and runs < procs:
        print(f'  NOTE: {runs} {what} on {procs} cores leaves {procs - runs} '
              f'idle. Raise --{what} to at least {procs}.', flush=True)


def measure(spec, runs, seed0, boss_only, team_size=3, wild=3, procs=None):
    """Walk the game with `spec` as every enemy. Returns aggregate costs.

    A single playthrough is sequential because team state carries forward, so
    the parallelism is across runs - the same shape as nn_playthrough.py. Left
    serial this was the one part of the benchmark that could not use more than
    one core, which is exactly the part you scale up when you have 32.
    """
    procs = procs or 1
    _check_parallelism(runs, procs)
    jobs = [(spec, seed0 + r, boss_only, team_size, wild) for r in range(runs)]
    agg = collections.Counter()
    if procs <= 1 or runs <= 1:
        for j in jobs:
            agg.update(_one(j))
        return agg
    with Pool(min(procs, len(jobs))) as pool:
        for part in pool.imap_unordered(_one, jobs):
            agg.update(part)
    return agg


def _measure_one(spec, seed, boss_only, team_size=3, wild=3):
    agg = collections.Counter()
    player = RP.Player(starter='CHARMANDER')
    rng = random.Random(seed)
    battles = 0
    for map_const, fights, wild_mons in RPG.chunks(starter='CHARMANDER', all_rivals=True):
        local = [m['level'] for _, _, mons in fights for m in mons]
        cap = max(local + player.levels() + [5]) + LEVEL_MARGIN
        near = [(lv, sp) for lv, sp in wild_mons if lv <= cap]
        player.consider_catch(near)
        player.grind(near, wild, rng)
        player.heal()
        for label, idx, eteam in fights:
            if boss_only and label.split('#')[0] not in BOSSES:
                # still fought, so the player levels the same way
                pteam, parts = player.battle_team(size=team_size,
                                                  foe=eteam[0])
                if pteam:
                    r2 = BT.run_battle(FE.StatusBrain(), FE.StatusBrain(),
                                       eteam, pteam, seed=seed * 977 + battles)
                    battles += 1
                    if not r2['enemy_won']:
                        player.award([(m['name'].upper(), m['level'])
                                      for m in eteam], parts)
                continue
            pteam, parts = player.battle_team(size=team_size, foe=eteam[0])
            if not pteam:
                continue
            brain = PE._build(spec)
            etm = [dict(m, stages={}, moves=list(m['moves'])) for m in eteam]
            ptm = [dict(m, stages={}, moves=list(m['moves'])) for m in pteam]
            res = BT.run_battle(brain, FE.StatusBrain(), etm, ptm,
                                seed=seed * 977 + battles)
            battles += 1
            agg['battles'] += 1
            agg['turns'] += res['turns']
            agg['wins'] += res['enemy_won']
            agg['faints'] += len(ptm) - res['p_left']
            if not res['enemy_won']:
                player.award([(m['name'].upper(), m['level'])
                              for m in eteam], parts)
    return agg


def report(rows):
    print(f'{"brain":<26}{"win%":>7}{"turns":>8}{"faints/battle":>15}')
    for label, a in rows:
        n = max(1, a['battles'])
        print(f'{label:<26}{100*a["wins"]/n:>6.1f}%{a["turns"]/n:>8.1f}'
              f'{a["faints"]/n:>15.2f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', help='path or path:brainkind')
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--seed', type=int, default=5000)
    ap.add_argument('--boss-only', action='store_true',
                    help='score only the gym leaders, rivals and Elite Four')
    ap.add_argument('--reference', action='store_true',
                    help='also run the damage and status heuristics')
    ap.add_argument('--procs', type=int, default=cpu_count() or 1)
    ap.add_argument('--team-size', type=int, default=3,
                    help="player party size; the ROM's real parties reach 6, "
                         'while every dataset was generated at 3')
    a = ap.parse_args()

    specs = []
    for m in a.models:
        # path[:kind[:k=v,k=v]] - the trailing options let a searching brain be
        # given its budget without inventing a brain kind per configuration
        path, _, rest = m.partition(':')
        kind, _, opts = rest.partition(':')
        kw = {'model': os.path.abspath(path)}
        for item in filter(None, opts.split(',')):
            k, _, v = item.partition('=')
            kw[k] = int(v) if v.lstrip('-').isdigit() else v
        label = os.path.basename(path) + (f' [{kind} {opts}]' if kind else '')
        specs.append((label, (kind or 'nnfixed', kw)))
    if a.reference or not specs:
        specs += [('damage heuristic', ('damage', {})),
                  ('status heuristic', ('status', {}))]

    scope = 'boss battles only' if a.boss_only else 'every trainer'
    import nn_features_lean as _NF
    print(f'player team size {a.team_size}, f50 cap {_NF.FOE_ALIVE_CAP}')
    print(f'{a.runs} playthroughs, {scope}. Higher win / turns / faints '
          f'is better for the AI.\n')
    report([(label, measure(spec, a.runs, a.seed, a.boss_only,
                            team_size=a.team_size, procs=a.procs))
            for label, spec in specs])


if __name__ == '__main__':
    main()
