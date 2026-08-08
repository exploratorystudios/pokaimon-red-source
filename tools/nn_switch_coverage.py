"""How much of the teacher's choice does the 2-slot rolling window lose?

The output head is four moves plus `MAX_SWITCH` switch slots, and those slots
address the *living* bench (`nn_features_lean.live_bench`), so survivors slide
forward as teammates faint. Every member of a six-Pokemon party is therefore
reachable at some point in a battle - but at any single decision only the first
two living benchmates can be chosen.

This measures the cost of that directly: run the MCTS teacher over the real
trainer roster and count how often the action it actually wants is outside the
window. A label pointing at an unrepresentable action is dropped by
`nn_features.action_index`, so this is the fraction of the teacher's judgement
the head cannot record.

    python nn_switch_coverage.py --battles 60 --iters 200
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
import nn_features_lean as NF

BT.load(os.path.join(ROOT, 'pokered.gbc'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--battles', type=int, default=60)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--boss', action='store_true',
                    help='only the classes the ROM gives the good AI to - '
                         'these are the parties with five and six Pokemon')
    a = ap.parse_args()

    import ai_full_eval as FE
    import gen1_mcts as MC
    import nn_trainer_pipeline as TP

    pairs = TP.matchups(boss_only=a.boss)
    stats = collections.Counter()
    sizes = collections.Counter()

    for b in range(a.battles):
        label, eteam, pteam = pairs[b % len(pairs)]
        seed = 4000 + b
        mcts = MC.MCTSBrain(iterations=a.iters, rollout_brain=FE.StatusBrain(),
                            allow_switch=True, seed=seed, state_keyed=True,
                            reuse_tree=True)
        opp = FE.StatusBrain()
        rng = random.Random(seed)
        ernd, prnd = random.Random(seed ^ 0xE), random.Random(seed ^ 0x50)
        E, P = BT.Team(eteam), BT.Team(pteam)
        sizes[len(E.mons)] += 1
        turns = 0
        while turns < BT.MAX_TURNS and E.alive() and P.alive():
            turns += 1
            ea = mcts.choose(E, P, ernd)
            pa = opp.choose(P, E, prnd)
            stats['decisions'] += 1
            bench = NF.live_bench(E)
            stats['live_bench_total'] += len(bench)
            if len(bench) > NF.MAX_SWITCH:
                stats['window_smaller_than_bench'] += 1
            if isinstance(ea, tuple):
                stats['switches'] += 1
                if NF.action_index(E, ea) is None:
                    stats['switch_outside_window'] += 1
            if not BT.step(E, P, ea, pa, rng):
                break

    d = max(1, stats['decisions'])
    print(f'{a.battles} battles over the '
          f'{"boss" if a.boss else "full"} roster, {stats["decisions"]:,} '
          f'enemy decisions')
    print(f'  team sizes seen: {dict(sorted(sizes.items()))}')
    print(f'  mean living bench: {stats["live_bench_total"]/d:.2f} '
          f'(window is {NF.MAX_SWITCH})')
    print(f'  decisions where the bench exceeds the window: '
          f'{stats["window_smaller_than_bench"]:,} '
          f'({100*stats["window_smaller_than_bench"]/d:.1f}%)')
    s = max(1, stats['switches'])
    print(f'  teacher switched: {stats["switches"]:,} '
          f'({100*stats["switches"]/d:.1f}% of decisions)')
    print(f'  switches the head cannot record: '
          f'{stats["switch_outside_window"]:,} '
          f'({100*stats["switch_outside_window"]/s:.1f}% of switches, '
          f'{100*stats["switch_outside_window"]/d:.2f}% of all decisions)')
    print()
    lost = 100 * stats['switch_outside_window'] / d
    if lost < 1.0:
        print(f'VERDICT: the rolling window costs {lost:.2f}% of the teacher\'s '
              'decisions. Widening the head is not worth a format change.')
    else:
        print(f'VERDICT: {lost:.2f}% of decisions are unrepresentable. That is '
              'large enough to justify widening the head to 4 + 5.')


if __name__ == '__main__':
    main()
