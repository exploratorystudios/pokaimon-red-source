"""Evaluate a policy against the trainers it will actually face.

`nn_benchmark.py` fights `sample_team_pairs`, which draws from the 19-Pokemon
`POOL` at level 53-55. The AI ships against a level 14 Jigglypuff with Sing,
Pound and Disable. That gap is not academic: the shipped `nn60_c70` model picks
DISABLE on 100% of turns against Lass#3 - 1,800 consecutive decisions across six
battles, never once attacking, every battle running to the turn cap - and the
POOL benchmark scores it 33.8%, statistically tied with a model that plays the
fight correctly.

So this evaluates on the deployment distribution: real trainer parties, in game
order, against a player team carried forward by `rom_player`. It reports the
things that make a policy unplayable rather than merely suboptimal:

  stall rate     decisions spent on a non-damaging move while a damaging one
                 was available. A policy that never attacks cannot be detected
                 by win rate alone, because losing slowly and losing fast score
                 the same.
  turn-capped    battles that hit MAX_TURNS without resolving. In the ROM this
                 is the AI standing there doing nothing while the player waits.
  top move       share of the single most-chosen action. 100% is a locked
                 policy, whatever that action happens to be.

    python rom_eval.py models/nn60_c70.npz out/nn_model.npz --battles 120
"""
import argparse
import collections
import os
import sys
import time
from multiprocessing import Pool, cpu_count

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
BT.load(os.path.join(ROOT, 'pokered.gbc'))

import ai_full_eval as FE
import gen1_damage as G
import nn_playthrough as NP
from nnbrain_fixed import NNBrainFixed

MT = BT.MOVETABLE


class Audit:
    """Runs a brain and records whether it is actually fighting."""

    def __init__(self, inner):
        self.inner = inner
        self.n = self.stalled = 0
        # Stalling while ahead is a tempo choice; stalling while behind is the
        # failure mode - the AI is losing and declines to fight back. Splitting
        # them is the difference between "sometimes sets up" and "gives up".
        self.n_lose = self.stalled_lose = 0
        self.n_win = self.stalled_win = 0
        self.moves = collections.Counter()

    @staticmethod
    def _frac(team):
        tot = sum(m['maxhp'] for m in team.mons)
        return sum(m['hp'] for m in team.mons) / max(1, tot)

    def choose(self, side, other, rng):
        a = self.inner.choose(side, other, rng)
        me, foe = side.cur, other.cur
        dmg = [BT.expected_damage(MT[G.MOVES[mv]], me, foe)
               for mv in me['moves']]
        self.n += 1
        losing = self._frac(side) < self._frac(other)
        if losing:
            self.n_lose += 1
        else:
            self.n_win += 1
        if isinstance(a, tuple):
            self.moves['(switch)'] += 1
        else:
            self.moves[me['moves'][a]] += 1
            # a non-damaging pick while something could have hurt the target
            if dmg[a] <= 0 and max(dmg, default=0) > 0:
                self.stalled += 1
                if losing:
                    self.stalled_lose += 1
                else:
                    self.stalled_win += 1
        return a


def _one(args):
    (pteam, eteam, boss, reps, sd, idx), path = args
    au = Audit(NNBrainFixed(path))
    ptm = [dict(m, stages=dict(m.get('stages', {})), moves=list(m['moves']))
           for m in pteam]
    etm = [dict(m, stages=dict(m.get('stages', {})), moves=list(m['moves']))
           for m in eteam]
    r = BT.run_battle(au, FE.SwitchBrain(), etm, ptm, seed=sd * 977 + idx)
    return (int(r['enemy_won']), r['turns'], au.n, au.stalled, au.moves,
            int(r['turns'] >= BT.MAX_TURNS), au.n_lose, au.stalled_lose,
            au.n_win, au.stalled_win)


def evaluate(path, picked, procs):
    won = turns = n = stalled = capped = 0
    nl = sl = nw = sw = 0
    moves = collections.Counter()
    with Pool(min(procs, len(picked))) as pool:
        for w, t, dn, ds, mv, cap, dnl, dsl, dnw, dsw in pool.imap_unordered(
                _one, [(s, path) for s in picked]):
            won += w; turns += t; n += dn; stalled += ds
            capped += cap; moves.update(mv)
            nl += dnl; sl += dsl; nw += dnw; sw += dsw
    return dict(battles=len(picked), won=won, turns=turns / len(picked),
                decisions=n, stall=100 * stalled / max(1, n),
                stall_lose=100 * sl / max(1, nl),
                stall_win=100 * sw / max(1, nw),
                n_lose=nl, capped=capped, moves=moves)


def _name(path):
    d = os.path.basename(os.path.dirname(path))
    b = os.path.basename(path).replace('.npz', '')
    return f'{d}/{b}' if d else b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+')
    ap.add_argument('--battles', type=int, default=120)
    ap.add_argument('--starter', default='CHARMANDER')
    ap.add_argument('--wild', type=int, default=7)
    ap.add_argument('--team-size', type=int, default=6)
    ap.add_argument('--procs', type=int, default=cpu_count() or 1)
    a = ap.parse_args()

    plan = []
    NP.play('', a.starter, 1000, 50, [], [], [], catch=True,
            team_size=a.team_size, player_brain='switch', wild_battles=a.wild,
            boss_repeat=1, rotate=True, roster='diverse', spread=True,
            plan=plan)
    step = max(1, len(plan) // a.battles)
    picked = plan[::step][:a.battles]
    print(f'{len(picked)} real trainer battles sampled across the walk\n',
          flush=True)

    print(f'  {"model":<28}{"wins":>7}{"turns":>7}{"stall":>8}'
          f'{"stall|LOSING":>14}{"stall|ahead":>13}{"capped":>8}')
    for path in a.models:
        r = evaluate(path, picked, a.procs)
        name = a.label(path) if hasattr(a, 'label') else _name(path)
        print(f'  {name[:27]:<28}{100*r["won"]/r["battles"]:>6.1f}%'
              f'{r["turns"]:>7.1f}{r["stall"]:>7.1f}%'
              f'{r["stall_lose"]:>13.1f}%{r["stall_win"]:>12.1f}%'
              f'{r["capped"]:>8}')
    print('\n  stall        = non-damaging move chosen while a damaging one '
          'was available')
    print('  stall|LOSING = the same, restricted to positions where the AI is '
          'behind on HP')
    print('  capped       = battles that hit MAX_TURNS without resolving')


if __name__ == '__main__':
    main()
