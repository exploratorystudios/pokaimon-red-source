"""Does pruning dead actions make the teacher stronger? Paired, same battles.

`teacher_trace.py` showed pruning does not move agreement with a deep reference
search - but that reference is itself unpruned, so it makes the same wasted-turn
mistakes, and agreeing with it is not the goal. The goal is a teacher that
plays better, because the labels are its judgement.

So this measures play directly: the same fights, the same seeds, the same
player heuristic on the other side, once with the search pruned and once
without. Paired on the fight, so the comparison does not depend on which
trainers happened to be sampled.

    python prune_eval.py --battles 80 --iters 200 --procs 8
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
import gen1_mcts as MC
import nn_playthrough as NP


def _one(args):
    (pteam, eteam, boss, reps, sd, idx), iters = args
    out = {}
    for tag, prune in (('plain', False), ('pruned', True)):
        brain = MC.MCTSBrain(iterations=iters, rollout_brain=FE.StatusBrain(),
                             allow_switch=True, seed=sd + idx,
                             state_keyed=True, reuse_tree=True, prune=prune)
        ptm = [dict(m, stages=dict(m.get('stages', {})),
                    moves=list(m['moves'])) for m in pteam]
        etm = [dict(m, stages=dict(m.get('stages', {})),
                    moves=list(m['moves'])) for m in eteam]
        usage = {}
        r = BT.run_battle(brain, FE.SwitchBrain(), etm, ptm,
                          seed=sd * 977 + idx, usage=usage)
        # HP the enemy still had, as a finer signal than win/lose on a sample
        # this size: a loss with three Pokemon standing is not the same result
        # as a wipe, and win rate alone throws that away.
        left = sum(1 for hp, mx, st in r['e_hp'] if hp > 0)
        out[tag] = dict(won=int(r['enemy_won']), turns=r['turns'],
                        left=left, of=len(r['e_hp']), boss=int(boss))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upto', default='')
    ap.add_argument('--battles', type=int, default=80)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--starter', default='CHARMANDER')
    ap.add_argument('--wild', type=int, default=7)
    ap.add_argument('--team-size', type=int, default=6)
    ap.add_argument('--procs', type=int, default=cpu_count() or 1)
    a = ap.parse_args()

    plan = []
    NP.play(a.upto, a.starter, 1000, a.iters, [], [], [], catch=True,
            team_size=a.team_size, player_brain='switch', wild_battles=a.wild,
            boss_repeat=1, rotate=True, roster='diverse', spread=True,
            plan=plan)
    # spread the sample across the whole walk rather than taking a prefix, or
    # the answer is only about level 10 Pokemon with two moves each
    step = max(1, len(plan) // a.battles)
    picked = plan[::step][:a.battles]
    print(f'{len(plan)} fights available; evaluating {len(picked)} spread '
          f'across the walk at {a.iters} iterations', flush=True)

    agg = {t: collections.Counter() for t in ('plain', 'pruned')}
    n = 0
    t0 = time.time()
    with Pool(min(a.procs, len(picked))) as pool:
        for i, res in enumerate(pool.imap_unordered(
                _one, [(s, a.iters) for s in picked]), 1):
            n += 1
            for tag, d in res.items():
                for k, v in d.items():
                    agg[tag][k] += v
            if i % 20 == 0 or i == len(picked):
                el = time.time() - t0
                print(f'  {i}/{len(picked)}, {el:.0f}s elapsed, '
                      f'eta {el/i*(len(picked)-i):.0f}s', flush=True)

    print(f'\n{n} paired battles, enemy = MCTS, player = SwitchBrain')
    print(f'  {"":<10}{"enemy wins":>12}{"turns":>9}{"survivors":>12}')
    for tag in ('plain', 'pruned'):
        d = agg[tag]
        print(f'  {tag:<10}{100*d["won"]/n:>11.1f}%{d["turns"]/n:>9.1f}'
              f'{d["left"]/max(1,d["of"]):>11.1%}')
    dw = 100 * (agg['pruned']['won'] - agg['plain']['won']) / n
    print(f'\n  pruning is worth {dw:+.1f} points of enemy win rate '
          f'on these {n} battles')


if __name__ == '__main__':
    main()
