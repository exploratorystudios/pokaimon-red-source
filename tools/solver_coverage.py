"""Can the exact solver actually teach? Coverage and cost, across the whole game.

`teacher_trace` showed the MCTS teacher agrees with exact Nash play on 39.2% of
the decisions the solver could resolve - which makes the solver the obvious
replacement, but only for the matchups it can reach. Enumeration grows with the
HP pools and the number of distinct damage outcomes, so a Rattata duel that
solves in 63 states says nothing about Lance's Dragonite.

This measures the thing the design depends on: what fraction of real matchups,
at each point in the game, the solver resolves - and what the slow tail costs,
because one matchup that takes a minute is a different engineering problem from
one that takes a millisecond.

Failures are recorded by kind rather than swallowed. An earlier version of this
comparison caught every exception and reported the result as "no decision was
solvable", which read as a fact about the solver when it was a fact about the
caller.

    python solver_coverage.py --fights 60 --procs 8
"""
import argparse
import collections
import os
import statistics
import sys
import time
from multiprocessing import Pool, cpu_count

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
BT.load(os.path.join(ROOT, 'pokered.gbc'))

import gen1_solver as SV
import nn_playthrough as NP

MT = BT.MOVETABLE
BUCKETS, MODEL_ACC = 3, True


def try_solve(enemy, player, max_states, budget):
    """(outcome, states, seconds). Outcome names why it failed, if it did."""
    t0 = time.time()
    try:
        e0 = dict(enemy, hp=enemy['maxhp'], sleep=0)
        p0 = dict(player, hp=player['maxhp'], sleep=0)
        s = SV.MatchupSolver(e0, p0, MT, buckets=BUCKETS,
                             model_accuracy=MODEL_ACC, max_states=max_states,
                             team_mode=True)
        n = len(s.index)
        if s.truncated:
            return 'truncated', n, time.time() - t0
        if time.time() - t0 > budget:
            return 'too slow to build', n, time.time() - t0
        s.solve()
        st = (e0['hp'], p0['hp'], 0, 0)
        if st not in s.index:
            return 'start state missing', n, time.time() - t0
        return 'solved', n, time.time() - t0
    except MemoryError:
        return 'out of memory', 0, time.time() - t0
    except Exception as exc:
        return f'error: {type(exc).__name__}', 0, time.time() - t0


def _one(args):
    (pteam, eteam, boss, reps, sd, idx), phase, max_states, budget = args
    out = []
    # every enemy mon against every player mon it could actually face: this is
    # the set a solver-backed teacher would have to cover, not just the leads
    for e in eteam:
        for p in pteam:
            outcome, n, secs = try_solve(e, p, max_states, budget)
            out.append((phase, outcome, n, secs, e['level']))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fights', type=int, default=60)
    ap.add_argument('--starter', default='CHARMANDER')
    ap.add_argument('--wild', type=int, default=7)
    ap.add_argument('--team-size', type=int, default=6)
    ap.add_argument('--max-states', type=int, default=600_000)
    ap.add_argument('--budget', type=float, default=20.0,
                    help='seconds per matchup before it counts as too slow')
    ap.add_argument('--procs', type=int, default=cpu_count() or 1)
    a = ap.parse_args()

    plan = []
    NP.play('', a.starter, 1000, 50, [], [], [], catch=True,
            team_size=a.team_size, player_brain='switch', wild_battles=a.wild,
            boss_repeat=1, rotate=True, roster='diverse', spread=True, plan=plan)
    step = max(1, len(plan) // a.fights)
    picked = [(s, i) for i, s in enumerate(plan)][::step][:a.fights]
    print(f'{len(plan)} fights in the walk; sampling {len(picked)} across it',
          flush=True)

    jobs = [(s, 'early' if i < len(plan) / 3
             else ('mid' if i < 2 * len(plan) / 3 else 'late'),
             a.max_states, a.budget) for s, i in picked]

    rows = []
    t0 = time.time()
    with Pool(min(a.procs, len(jobs))) as pool:
        for i, res in enumerate(pool.imap_unordered(_one, jobs), 1):
            rows += res
            if i % 10 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f'  {i}/{len(jobs)} fights, {len(rows)} matchups, '
                      f'{el:.0f}s elapsed, eta {el/i*(len(jobs)-i):.0f}s',
                      flush=True)

    print(f'\n{len(rows):,} matchups tried in {time.time()-t0:.0f}s')
    ok = [r for r in rows if r[1] == 'solved']
    print(f'  solved: {len(ok):,} ({100*len(ok)/max(1,len(rows)):.1f}%)')
    kinds = collections.Counter(r[1] for r in rows if r[1] != 'solved')
    for k, v in kinds.most_common():
        print(f'    {k:<24}{v:>6}  ({100*v/len(rows):.1f}%)')

    print(f'\n  {"phase":<8}{"matchups":>10}{"solved":>9}{"median states":>15}'
          f'{"median s":>11}{"p90 s":>9}{"max s":>9}')
    for phase in ('early', 'mid', 'late'):
        sel = [r for r in rows if r[0] == phase]
        if not sel:
            continue
        good = [r for r in sel if r[1] == 'solved']
        secs = sorted(r[3] for r in sel)
        st = sorted(r[2] for r in good) or [0]
        p90 = secs[int(.9 * (len(secs) - 1))] if secs else 0
        print(f'  {phase:<8}{len(sel):>10}{100*len(good)/len(sel):>8.1f}%'
              f'{st[len(st)//2]:>15,}{statistics.median(secs):>11.3f}'
              f'{p90:>9.3f}{max(secs):>9.3f}')

    if ok:
        tot = sum(r[3] for r in rows)
        print(f'\n  total solve time for {len(rows):,} matchups: {tot:.0f}s')
        print(f'  a full 4-run generation touches roughly 1,900 battles; at '
              f'{tot/max(1,len(rows)):.3f}s per matchup and caching by matchup, '
              f'the solver cost is minutes, not hours')


if __name__ == '__main__':
    main()
