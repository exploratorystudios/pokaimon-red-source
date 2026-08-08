"""How far does the player get? A gauntlet where attrition actually accumulates.

The existing playthrough metric heals the player at every chunk boundary, so
damage never carries and the AI cannot in principle stop a run. Worse, the
player's `hp_frac` was never decremented at all - `BT.Team` copies its Pokemon,
so the caller's dicts came back untouched and every battle started at full
health. Every brain therefore landed in a 15-23% band that barely cleared the
noise floor, because the metric was measuring per-battle friction rather than
whether the AI can end anything.

This carries HP and status forward across battles and heals **only in towns**,
which is where Pokemon Centres are. Faint a Pokemon and it stays fainted until
the next town. Lose the whole team and the run is over, and the chunk it ended
in is the score.

What it reports:

  wipes        how many times the AI knocked out the player's whole team,
               per run. This is the headline: a wipe is a real setback in the
               game - back to the Centre, progress lost - and it is the clearest
               statement that the AI beat someone rather than merely cost them
               a few HP.
  HP taken     average share of the party's health removed per battle, which
               accumulates now instead of resetting
  win%         per-battle win rate, kept for comparison with the old metric

A wipe is not treated as the end of the run, because it is not in the game: you
return to the last Centre and continue. Ending the run there made every brain
look identical, since they all wipe a level-10 team eventually.

    python nn_gauntlet.py out/nn_model.npz --runs 40 --reference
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
import gen1_status as ST
import parallel_eval as PE
import rom_player as RP
import rom_progression as RPG
from nn_playthrough import BOSSES, LEVEL_MARGIN


def is_town(map_const):
    """Towns and cities have Centres; Pokemon Centre stops count too."""
    return ('CITY' in map_const or 'TOWN' in map_const
            or 'POKECENTER' in map_const or 'PLATEAU' in map_const)


def _one(args):
    spec, seed, team_size, wild, heal_everywhere, player_spec = args
    player_brain = PE._build(player_spec)
    player = RP.Player(starter='CHARMANDER')
    rng = random.Random(seed)
    chunks = RPG.chunks(starter='CHARMANDER', all_rivals=True)
    agg = collections.Counter()
    reached = 0
    badges = 0
    battles = 0

    for ci, (map_const, fights, wild_mons) in enumerate(chunks):
        local = [m['level'] for _, _, mons in fights for m in mons]
        cap = max(local + player.levels() + [5]) + LEVEL_MARGIN
        near = [(lv, sp) for lv, sp in wild_mons if lv <= cap]
        player.consider_catch(near)
        player.grind(near, wild, rng)
        if heal_everywhere or is_town(map_const):
            player.heal()
        reached = ci + 1

        for label, idx, eteam in fights:
            # battle_mon() already returns None for a fainted Pokemon, so
            # battle_team's two lists stay aligned. Filtering pteam again here
            # desynchronised it from `parts` and wrote damage back onto the
            # wrong Pokemon.
            pteam, parts = player.battle_team(size=team_size, foe=eteam[0])
            if not pteam:
                # whole team down: back to the Centre, as the game does
                agg['wipes'] += 1
                player.heal()
                continue
            brain = PE._build(spec)
            before = sum(m['hp'] for m in pteam)
            maxhp = sum(m['maxhp'] for m in pteam)
            res = BT.run_battle(brain, player_brain, eteam, pteam,
                                seed=seed * 977 + battles)
            battles += 1
            agg['turns'] += res['turns']
            agg['enemy_wins'] += res['enemy_won']
            agg['faints'] += len(pteam) - res['p_left']

            # carry the damage forward - this is the whole point
            after = 0
            for pm, (hp, mx, status) in zip(parts, res['p_hp']):
                pm.hp_frac = hp / max(1, mx)
                pm.status = status
                after += hp
            agg['hp_removed'] += max(0, before - after) / max(1, maxhp)

            if not res['enemy_won']:
                player.award([(m['name'].upper(), m['level'])
                              for m in eteam], parts)
                if label.split('#')[0] in BOSSES and 'Gym' in map_const + label:
                    badges += 1
            if all(m.hp_frac <= 0 for m in player.team):
                # A wipe is not game over in Pokemon - you lose your progress
                # back to the last Centre and carry on. Counting it as the end
                # of the run made every brain look identical at chunk 7.
                agg['wipes'] += 1
                player.heal()

    agg['reached'] = reached
    agg['badges'] = badges
    agg['battles'] = battles
    return agg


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


def measure(spec, runs, seed0, procs=None, team_size=3, wild=3,
            heal_everywhere=False, player_spec=('status', {})):
    _check_parallelism(runs, procs or 1)
    jobs = [(spec, seed0 + r, team_size, wild, heal_everywhere, player_spec)
            for r in range(runs)]
    out = []
    procs = procs or 1
    if procs <= 1 or runs <= 1:
        out = [_one(j) for j in jobs]
    else:
        with Pool(min(procs, len(jobs))) as pool:
            out = list(pool.imap_unordered(_one, jobs))
    return out


def summarise(rows, total_chunks):
    n = max(1, len(rows))
    b = max(1, sum(r['battles'] for r in rows))
    return dict(
        reached=100.0 * sum(r['reached'] for r in rows) / n / total_chunks,
        badges=sum(r['badges'] for r in rows) / n,
        wipes=sum(r['wipes'] for r in rows) / n,
        win=100.0 * sum(r['enemy_wins'] for r in rows) / b,
        hp=100.0 * sum(r['hp_removed'] for r in rows) / b,
        faints=sum(r['faints'] for r in rows) / b,
        turns=sum(r['turns'] for r in rows) / b,
        battles=b // n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', help='path or path:brainkind')
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--seed', type=int, default=90000)
    ap.add_argument('--procs', type=int, default=cpu_count() or 1)
    ap.add_argument('--reference', action='store_true',
                    help='add the damage and status heuristics (cheap)')
    ap.add_argument('--teacher', action='store_true',
                    help='also run MCTS-300; roughly 15 CPU-minutes per run '
                         'against seconds for everything else')
    ap.add_argument('--heal-everywhere', action='store_true',
                    help='the old behaviour, for comparison')
    ap.add_argument('--player', default='status',
                    choices=['status', 'damage', 'stage', 'switch'],
                    help="who plays the player. 'damage' is the closest stand-in "
                         "for the ROM's own hard-mode AI: real damage "
                         "prediction, commit to the strongest move")
    a = ap.parse_args()

    total = len(RPG.chunks(starter='CHARMANDER', all_rivals=True))
    specs = []
    for m in a.models:
        path, _, kind = m.partition(':')
        specs.append((os.path.basename(path),
                      (kind or 'nnfixed', {'model': os.path.abspath(path)})))
    if a.reference or not specs:
        specs += [('damage heuristic', ('damage', {})),
                  ('status heuristic', ('status', {}))]
    if a.teacher:
        # MCTS is ~95% of the runtime here: every one of the 335 battles per run
        # costs a full search, against microseconds for a heuristic or a net.
        # It is opt-in so the cheap comparison is not held hostage to it.
        specs += [('MCTS-300', ('mcts', dict(iterations=300)))]

    mode = 'heal everywhere' if a.heal_everywhere else 'heal in towns only'
    print(f'player: {a.player} brain')
    print(f'{a.runs} runs over {total} chunks, {mode}. '
          f'Higher wipes / HP taken is better for the AI.\n')
    print(f'{"brain":<22}{"wipes/run":>11}{"HP taken":>10}{"win%":>7}'
          f'{"faints":>8}{"turns":>8}{"battles":>9}{"secs":>8}')
    import time
    for label, spec in specs:
        t0 = time.time()
        print(f'  running {label} ...', flush=True)
        s = summarise(measure(spec, a.runs, a.seed, a.procs,
                              heal_everywhere=a.heal_everywhere,
                              player_spec=(a.player, {})), total)
        print(f'{label:<22}{s["wipes"]:>11.2f}{s["hp"]:>9.1f}%{s["win"]:>6.1f}%'
              f'{s["faints"]:>8.2f}{s["turns"]:>8.1f}{s["battles"]:>9}'
              f'{time.time()-t0:>8.0f}s', flush=True)


if __name__ == '__main__':
    main()
