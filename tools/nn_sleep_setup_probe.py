"""Does the AI spend a sleep window on setup when it actually has one?

The training pool makes this untestable by accident: the two Pokemon that carry
sleep (Jynx/Lovely Kiss, Gengar/Hypnosis) have no stat move, and the three that
carry setup (Charizard/Swords Dance, Cloyster/Screech, Raichu/Agility) have no
sleep. So "put them to sleep, then set up" is a state the teacher almost never
visits and the policy is never taught. Any conclusion drawn from pool battles
about sleep-window setup is a statement about the pool, not about the AI.

This builds Pokemon that carry both and measures three things separately:

  1. does it set up during the window, and does that scale with turns left
  2. does it still attack when attacking is required - a kill is available, or
     the window is about to close
  3. does it still attack when the target is awake and threatening

A good policy is not one that always sets up. It is one whose setup rate rises
with the length of the window and collapses to zero when a kill is on or the
window is one turn from ending.

    python nn_sleep_setup_probe.py out/nn_model.npz [--reference]

A model trained on the binary sleep indicator must be named `path:binsleep` so
it is fed the features it was trained on; scoring it through the graded
extractor would measure a train/serve mismatch instead of the feature.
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
import gen1_status as ST
import parallel_eval as PE
from nn_dataset_mcts import T, POOL

BT.load(os.path.join(ROOT, 'pokered.gbc'))

# Sleep and setup on the same moveset, which the training pool never pairs.
# Stats are copied from the pool entries so these are not simply stronger.
SLEEPER_SETUP = [
    # Jynx's stats, Lovely Kiss + Swords Dance, one physical and one special
    # attacker move so a boost has something to cash into.
    T('KissDancer', ('ICE', 'PSYCHIC_TYPE'), 55, 155, 110, 100, 165, 130,
      ['LOVELY_KISS', 'SWORDS_DANCE', 'BODY_SLAM', 'ICE_PUNCH']),
    # Gengar's stats, Hypnosis + Amnesia feeding Psychic.
    T('HypnoMind', ('GHOST', 'POISON'), 54, 140, 105, 100, 170, 150,
      ['HYPNOSIS', 'AMNESIA', 'PSYCHIC_M', 'NIGHT_SHADE']),
    # a defensive variant: sleep plus Screech to cut the target's Defence
    T('KissScreech', ('WATER', 'ICE'), 53, 150, 125, 180, 140, 100,
      ['LOVELY_KISS', 'SCREECH', 'BLIZZARD', 'BODY_SLAM']),
]


def is_setup(me, idx):
    """A stat move that helps: self offence up, or target defence down."""
    rec = BT.MOVETABLE[G.MOVES[me['moves'][idx]]]
    if rec['power']:
        return False
    eff = SG.stat_effect(rec)
    if eff is None:
        return False
    stat, delta, on_self, _ = eff
    if on_self and delta > 0:
        return True
    return (not on_self) and delta < 0


def best_damage(me, foe):
    return max((BT.expected_damage(BT.MOVETABLE[G.MOVES[m]], me, foe)
                for m in me['moves']), default=0.0)


def has_setup(me):
    return any(is_setup(me, i) for i in range(len(me['moves'])))


def probe(spec, eteams, pteams, seeds):
    s = collections.Counter()
    by_turns = collections.defaultdict(collections.Counter)
    for eteam in eteams:
        for pteam in pteams:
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
                    me, foe = E.cur, P.cur
                    if has_setup(me):
                        chose_setup = (not isinstance(ea, tuple)) and is_setup(me, ea)
                        asleep = foe['status'] == ST.SLEEP
                        k = foe.get('sleep_turns', 0) if asleep else 0
                        kill_on = best_damage(me, foe) >= foe['hp']
                        maxed = sum(v for v in me.get('stages', {}).values()
                                    if v > 0) >= 6
                        if asleep and not kill_on and not maxed:
                            s['window_open'] += 1
                            s['window_setup'] += chose_setup
                            by_turns[k]['n'] += 1
                            by_turns[k]['setup'] += chose_setup
                        if asleep and kill_on:
                            s['kill_on_asleep'] += 1
                            s['kill_on_asleep_setup'] += chose_setup
                        if not asleep:
                            s['awake'] += 1
                            s['awake_setup'] += chose_setup
                    if not BT.step(E, P, ea, pa, rng):
                        break
                if not P.alive() and E.alive():
                    s['wins'] += 1
                s['battles'] += 1
    return s, by_turns


def report(label, s, by_turns):
    print(f'\n=== {label} ===')
    n = max(1, s['battles'])
    print(f'{s["battles"]} battles, enemy win {100*s["wins"]/n:.0f}%')

    def pct(a, b):
        return f'{100*s[a]/s[b]:.1f}%' if s[b] else '     -'

    print(f'  free window, no kill available : {s["window_open"]:>5} turns, '
          f'setup {pct("window_setup", "window_open")}')
    print(f'  window open but a kill is on   : {s["kill_on_asleep"]:>5} turns, '
          f'setup {pct("kill_on_asleep_setup", "kill_on_asleep")}  '
          f'(should be 0.0%)')
    print(f'  target awake                   : {s["awake"]:>5} turns, '
          f'setup {pct("awake_setup", "awake")}')
    if s['window_open']:
        print('  setup rate by sleep turns remaining:')
        for k in sorted(by_turns):
            c = by_turns[k]
            if c['n']:
                print(f'    {k} turn(s) left: {c["setup"]:>4}/{c["n"]:<5} '
                      f'{100*c["setup"]/c["n"]:5.1f}%')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*')
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--reference', action='store_true',
                    help='also run the MCTS teacher and the stage heuristic')
    a = ap.parse_args()
    rng = random.Random(99)
    eteams = [[SLEEPER_SETUP[i]] + rng.sample(POOL, 2) for i in range(3)]
    pteams = [rng.sample(POOL, 3) for _ in range(2)]
    seeds = range(a.seeds)

    for spec_str in a.models:
        path, _, kind = spec_str.partition(':')
        kind = kind or 'nnfixed'
        s, bt = probe((kind, dict(model=os.path.abspath(path))),
                      eteams, pteams, seeds)
        label = os.path.basename(path) + (f' [{kind}]' if kind != 'nnfixed' else '')
        report(label, s, bt)
    if a.reference:
        for label, spec in (('stage heuristic', ('stage', {})),
                            ('MCTS-300 teacher', ('mcts', dict(iterations=300)))):
            s, bt = probe(spec, eteams, pteams, seeds)
            report(label, s, bt)


if __name__ == '__main__':
    main()
