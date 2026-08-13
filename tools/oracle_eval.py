"""Who actually plays the move the exact solver plays?

The gen 3 rewrite recorded that its MCTS teacher scored 18.3% against a greedy
baseline's 28.3% - the search was worse than the rollout policy it samples
from. `gen3_mcts._guarded_best` exists to stop the search deviating from that
baseline without evidence.

Gen 1 has never checked. And gen 1 can check properly, because
`gen1_solver.MatchupSolver` solves a fixed matchup exactly: no evaluation
function, no tuned weights, +1/-1 on a faint. `solver_coverage.py` measured
100% of 841 real matchups solvable, so the ground truth is available.

So: play the battle with a neutral driver, and at every enemy decision ask each
candidate what it would do and whether that matches exact Nash play. Same
positions for every candidate, which is the only way the comparison means
anything.

Only decisions where switching is illegal are scored, because the solver has no
switch action and counting "the solver cannot express this" as a candidate's
error would flatter whichever candidate switches least.

    python oracle_eval.py --fights 40 --procs 8
"""
import argparse
import collections
import os
import random
import sys
import time
from multiprocessing import Pool, cpu_count

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
BT.load(os.path.join(ROOT, 'pokered.gbc'))

import ai_full_eval as FE
import gen1_mcts as MC
import gen1_solver as SV
import gen1_solver_brain as SB
import nn_playthrough as NP

MT = BT.MOVETABLE
BUCKETS, MODEL_ACC, MAX_STATES = 3, True, 600_000


class Oracle:
    """Exact Nash for the enemy, cached per matchup."""

    def __init__(self):
        self.cache = {}

    def best(self, enemy, player):
        key = (tuple(enemy['moves']), enemy['maxhp'], enemy['atk'],
               enemy['spc'], enemy['spe'], tuple(enemy['types']),
               enemy['level'], player['maxhp'], tuple(player['moves']),
               player['atk'], player['spc'], player['spe'])
        if key not in self.cache:
            try:
                s = SV.MatchupSolver(dict(enemy, hp=enemy['maxhp'], sleep=0),
                                     dict(player, hp=player['maxhp'], sleep=0),
                                     MT, buckets=BUCKETS,
                                     model_accuracy=MODEL_ACC,
                                     max_states=MAX_STATES, team_mode=True)
                if s.truncated:
                    self.cache[key] = None
                else:
                    s.solve()
                    self.cache[key] = s
            except Exception:
                self.cache[key] = None
        s = self.cache[key]
        if s is None:
            return None, 'unsolvable matchup'
        st = (enemy['hp'], player['hp'], enemy.get('sleep', 0),
              player.get('sleep', 0))
        if st not in s.index:
            return None, 'state outside the enumeration'
        x, _ = s.policy(st)
        # the Nash policy is a mixture; the argmax is the action it plays most,
        # and a mixture that is nearly uniform is reported so it can be excluded
        x = np.asarray(x, float)
        return int(np.argmax(x)), float(x.max())


class Probe:
    """Drives the battle, and puts every candidate on trial at each decision."""

    def __init__(self, oracle, iters, seed, include_switches=False):
        self.oracle = oracle
        self.include_switches = include_switches
        # the reference for switch-legal positions: solver values on both
        # sides of the choice. Approximate where exact Nash is exact, and
        # labelled as such wherever it is reported.
        self.ref = SB.SolverBrain(fallback=FE.SwitchBrain())
        self.driver = FE.StatusBrain()
        self.cands = [
            ('damage only', FE.DamageBrain()),
            ('+ status', FE.StatusBrain()),
            ('+ stages', FE.StageBrain()),
            ('+ switching', FE.SwitchBrain()),
            (f'MCTS {iters}', MC.MCTSBrain(iterations=iters,
                                           rollout_brain=FE.StatusBrain(),
                                           allow_switch=True, seed=seed,
                                           state_keyed=True, reuse_tree=True)),
            (f'MCTS {iters*6}', MC.MCTSBrain(iterations=iters * 6,
                                             rollout_brain=FE.StatusBrain(),
                                             allow_switch=True, seed=seed ^ 3,
                                             state_keyed=True,
                                             reuse_tree=True)),
        ]
        self.hits = collections.Counter()
        self.hits_by = collections.Counter()
        self.by_kind = collections.Counter()
        self.n = 0
        self.skipped = collections.Counter()
        self.mix = []

    def choose(self, side, other, rng):
        acts = BT.legal_actions(side, True)
        pick = self.driver.choose(side, other, rng)
        if len(acts) < 2:
            return pick
        switchable = any(isinstance(a, tuple) for a in acts)
        if switchable and not self.include_switches:
            return pick

        if not switchable:
            best, info = self.oracle.best(side.cur, other.cur)
            if best is None:
                self.skipped[info] += 1
                return pick
            target, self_scored = best, True
            self.mix.append(info)
        else:
            vals, racts = self.ref.scores(side, other)
            if vals is None:
                self.skipped['switch position: no solver value'] += 1
                return pick
            target, self_scored = racts[int(np.argmax(vals))], False

        self.n += 1
        self.by_kind['switch-legal' if switchable else 'move-only'] += 1
        for name, brain in self.cands:
            a = brain.choose(side, other, random.Random(self.n))
            same = (a == target if not isinstance(target, int)
                    else (isinstance(a, int) and a == target))
            if same:
                self.hits[name] += 1
                self.hits_by[(name, 'switch-legal' if switchable
                              else 'move-only')] += 1
        return pick


def _one(args):
    (pteam, eteam, boss, reps, sd, idx), iters, inc = args
    oracle = Oracle()
    pr = Probe(oracle, iters, sd + idx, include_switches=inc)
    ptm = [dict(m, stages=dict(m.get('stages', {})),
                moves=list(m['moves'])) for m in pteam]
    etm = [dict(m, stages=dict(m.get('stages', {})),
                moves=list(m['moves'])) for m in eteam]
    BT.run_battle(pr, FE.SwitchBrain(), etm, ptm, seed=sd * 977 + idx)
    return pr.hits, pr.n, pr.skipped, pr.mix, pr.hits_by, pr.by_kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fights', type=int, default=40)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--starter', default='CHARMANDER')
    ap.add_argument('--wild', type=int, default=7)
    ap.add_argument('--team-size', type=int, default=6)
    ap.add_argument('--include-switches', action='store_true',
                    help='also score positions where switching is legal, '
                         'against a solver-value reference rather than exact '
                         'Nash - the solver has no switch action')
    ap.add_argument('--procs', type=int, default=cpu_count() or 1)
    a = ap.parse_args()

    plan = []
    NP.play('', a.starter, 1000, 50, [], [], [], catch=True,
            team_size=a.team_size, player_brain='switch', wild_battles=a.wild,
            boss_repeat=1, rotate=True, roster='diverse', spread=True, plan=plan)
    step = max(1, len(plan) // a.fights)
    picked = plan[::step][:a.fights]
    print(f'{len(plan)} fights; probing {len(picked)} across the walk', flush=True)

    hits = collections.Counter()
    hits_by = collections.Counter()
    by_kind = collections.Counter()
    skipped = collections.Counter()
    mix = []
    n = 0
    t0 = time.time()
    with Pool(min(a.procs, len(picked))) as pool:
        for i, (h, k, sk, mx, hb, bk) in enumerate(pool.imap_unordered(
                _one, [(s, a.iters, a.include_switches) for s in picked]), 1):
            hits += h; n += k; skipped += sk; mix += mx
            hits_by += hb; by_kind += bk
            if i % 10 == 0 or i == len(picked):
                el = time.time() - t0
                print(f'  {i}/{len(picked)} fights, {n} scored decisions, '
                      f'{el:.0f}s elapsed, eta {el/i*(len(picked)-i):.0f}s',
                      flush=True)

    print(f'\n{n:,} move-only decisions scored against exact Nash play')
    for k, v in skipped.most_common():
        print(f'  skipped {v:,}: {k}')
    if not n:
        return
    kinds = [k for k in ('move-only', 'switch-legal') if by_kind[k]]
    head = ''.join(f'{k + " (" + str(by_kind[k]) + ")":>22}' for k in kinds)
    print(f'\n  {"candidate":<16}{"overall":>10}{head}')
    for name, _ in Probe(Oracle(), a.iters, 0).cands:
        row = ''.join(f'{100*hits_by[(name, k)]/by_kind[k]:>21.1f}%'
                      for k in kinds)
        print(f'  {name:<16}{100*hits[name]/n:>9.1f}%{row}')
    if by_kind['switch-legal']:
        print('\n  move-only is scored against exact Nash; switch-legal '
              'against\n  solver values with a one-hit switch-in cost, which '
              'is a model, not a proof')
    m = np.asarray(mix, float)
    print(f'\n  the Nash policy was a near-pure strategy '
          f'(top action >= 0.9) in {100*(m >= 0.9).mean():.1f}% of them, '
          f'so most of these decisions have a single right answer')


if __name__ == '__main__':
    main()
