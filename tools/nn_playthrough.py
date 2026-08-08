"""Walk the game in order against a progressing player, recording enemy decisions.

Pallet Town through the Elite Four with a Charmander starter, or any prefix of
that with --upto. The player carries a team forward - experience, evolutions, catches -
and each trainer is fought in the order the game presents them, so the states
the enemy AI sees are the ones it will actually see in the ROM.

The enemy plays MCTS and records (features, visit counts) exactly as
`nn_dataset_mcts.RecordingBrain` does, so the output drops straight into
`run_all.py --skip-data`.

    python nn_playthrough.py --upto PEWTER_CITY --runs 20 --out out/slice.npz
    python nn_playthrough.py --upto PEWTER_CITY --runs 1 --trace

`--trace` prints the team state at every chunk, which is the thing to read
first: if the level curve does not track the game's own, nothing downstream
means anything.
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
import nn_contract as C
import rom_player as RP
import rom_progression as RPG
from nn_dataset_mcts import RecordingBrain
import rom_progression as _RPG

BOSSES = _RPG.hard_mode_classes()

# how far above the local trainers a player's catches and grinding may reach
LEVEL_MARGIN = 3


def play(upto, starter, seed, iters, X, Y, M, trace=False, catch=True,
         team_size=3, player_brain='status', wild_battles=3, boss_repeat=1,
         counts=None, progress=False, tag='', prov=None):
    """One playthrough. Returns (player, battles, wins for the enemy).

    Boss battles are replayed `boss_repeat` times to saturate the dataset with
    skilled-trainer states. Only the first pass is canonical: the repeats record
    decisions but award no experience and are not counted in the win rate, or
    the player would over-level on exactly the fights that matter and the curve
    calibrated against Brock would drift.
    """
    player = RP.Player(starter=starter, catch=catch)
    rng = random.Random(seed)
    battles = enemy_wins = 0

    for map_const, fights, wild in RPG.chunks(upto=upto, starter=starter, all_rivals=True):
        # A player's team tracks the local difficulty. Without a cap the walk
        # order hands them Diglett's Cave before Pewter, they farm level 29
        # Dugtrio, and arrive at Brock (party L12-14) at level 29. Encounters
        # above what the area itself fields are simply not what an on-curve
        # player is fighting there.
        local = [m['level'] for _, _, mons in fights for m in mons]
        cap = max(local + player.levels() + [5]) + LEVEL_MARGIN
        near = [(lv, sp) for lv, sp in wild if lv <= cap]
        player.consider_catch(near)
        player.grind(near, wild_battles, rng)
        player.heal()                      # a Centre between areas
        for label, idx, eteam in fights:
            # All three starter branches of a rival are fought for data, but the
            # player only ever chose one starter, so only that branch is real:
            # the others award no experience and do not count as progression.
            canonical = (not label.startswith('Rival')
                         or idx == RPG.rival_index(label.split('#')[0] + '#1',
                                                   ((idx - 1) // 3) * 3 + 1,
                                                   starter))
            pteam, participants = player.battle_team(size=team_size, foe=eteam[0])
            if not pteam:
                continue
            boss = label.split('#')[0] in BOSSES
            reps = boss_repeat if boss else 1
            for rep in range(reps):
                before = len(X)
                prov_start = before
                mcts = MC.MCTSBrain(iterations=iters,
                                    rollout_brain=FE.StatusBrain(),
                                    allow_switch=True,
                                    seed=seed + battles + 7919 * rep,
                                    state_keyed=True, reuse_tree=True)
                rec = RecordingBrain(mcts, X, Y, M)
                opp = (MC.MCTSBrain(iterations=iters,
                                    rollout_brain=FE.StatusBrain(),
                                    allow_switch=True, seed=seed ^ 0x5A5A,
                                    state_keyed=True, reuse_tree=True)
                       if player_brain == 'mcts' else FE.StatusBrain())
                # a fresh player team each pass; run_battle mutates its teams
                ptm = [dict(m, stages=dict(m.get('stages', {})),
                            moves=list(m['moves'])) for m in pteam]
                etm = [dict(m, stages=dict(m.get('stages', {})),
                            moves=list(m['moves'])) for m in eteam]
                r = BT.run_battle(rec, opp, etm, ptm,
                                  seed=seed * 977 + battles + 104729 * rep)
                if counts is not None:
                    counts['boss' if boss else 'regular'] += len(X) - before
                # Outcome is only known once the battle ends, so the rows it
                # produced are tagged retrospectively by index range.
                if prov is not None:
                    for _ in range(prov_start, len(X)):
                        prov.append((1 if boss else 0,
                                     1 if r['enemy_won'] else 0))
                if rep:
                    continue                  # repeats are data only
                battles += 1
                enemy_wins += r['enemy_won']
                beaten = [(m['name'].upper(), m['level']) for m in eteam]
                if not r['enemy_won'] and canonical:
                    player.award(beaten, participants)
                if trace:
                    res = 'LOSS' if r['enemy_won'] else 'win '
                    tag = ' [boss x%d]' % reps if boss else ''
                    print(f'    {label:<16} {res} vs {[m["name"] for m in eteam]}'
                          f'{tag}')
        if trace and fights:
            boss_lv = [m['level'] for l, i, mm in fights
                       if l.split('#')[0] in BOSSES for m in mm]
            top = max(player.levels())
            note = (f'  | boss L{max(boss_lv)} vs player L{top} '
                    f'({top - max(boss_lv):+d})') if boss_lv else ''
            print(f'  [{map_const}] top L{top}{note}')
        elif progress and fights:
            # one line per area, so a run that takes minutes is not silent
            print(f'{tag}{map_const:<24} {battles:>3} battles, '
                  f'{len(X):>6,} rows, top L{max(player.levels())}', flush=True)
    return player, battles, enemy_wins


def _run_one(args):
    """One playthrough in a worker. Returns arrays plus a summary.

    Playthroughs are sequential *internally* - team state carries forward - so
    the parallelism is across runs. Each worker gets its own interpreter and its
    own seed, and nothing has to survive pickling except the arrays.
    """
    (seed, upto, starter, iters, catch, team_size, player_brain,
     wild, boss_repeat, idx, narrate) = args
    X, Y, M, prov = [], [], [], []
    counts = collections.Counter()
    t0 = time.time()
    # only one worker narrates chunk by chunk; 32 of them interleaving is noise
    player, battles, wins = play(upto, starter, seed, iters, X, Y, M,
                                 trace=False, catch=catch, team_size=team_size,
                                 player_brain=player_brain, wild_battles=wild,
                                 boss_repeat=boss_repeat, counts=counts,
                                 progress=narrate, tag='    [run 0] ', prov=prov)
    print(f'  run {idx:>3} finished: {battles} battles, {len(X):,} rows, '
          f'top L{max(player.levels())}, {time.time()-t0:.0f}s', flush=True)
    return (np.array(X, np.float32), np.array(Y, np.float32),
            np.array(M, np.float32), battles, wins, max(player.levels()),
            counts['boss'], counts['regular'], np.array(prov, np.int8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upto', default='',
                    help='stop after this map constant; empty walks the whole '
                         'game through the Elite Four')
    ap.add_argument('--starter', default='CHARMANDER')
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--team-size', type=int, default=3)
    ap.add_argument('--no-catch', action='store_true',
                    help='solo starter, no wild captures')
    ap.add_argument('--player-brain', default='status', choices=['status', 'mcts'])
    ap.add_argument('--boss-repeat', type=int, default=3,
                    help='replay gym leaders, rivals and the other hard-mode '
                         'classes this many times for data (experience is '
                         'awarded once, so the level curve is unaffected)')
    ap.add_argument('--wild', type=int, default=3,
                    help='wild battles per route - the grinding knob, '
                         'calibrated against Brock (party L12-14): '
                         '0 -> L7, 2 -> L14, 3 -> L14-15, 8 -> L19, 16 -> L22')
    ap.add_argument('--out')
    ap.add_argument('--procs', type=int, default=cpu_count() or 1,
                    help='playthroughs run in parallel; one run is sequential '
                         'because team state carries forward')
    ap.add_argument('--trace', action='store_true')
    a = ap.parse_args()

    X, Y, M, PROV = [], [], [], []
    counts = collections.Counter()
    t0 = time.time()
    totals = []

    if a.trace or a.procs <= 1:
        for r in range(a.runs):
            if a.trace:
                print(f'--- run {r} ---')
            player, battles, wins = play(
                a.upto, a.starter, 1000 + r, a.iters, X, Y, M, trace=a.trace,
                catch=not a.no_catch, team_size=a.team_size,
                progress=(not a.trace and r == 0), tag='    [run 0] ',
                prov=PROV,
                player_brain=a.player_brain, wild_battles=a.wild,
                boss_repeat=a.boss_repeat, counts=counts)
            totals.append((battles, wins, max(player.levels())))
            if not a.trace:
                print(f'  run {r:>3} finished: {battles} battles, '
                      f'{len(X):,} rows total, top L{max(player.levels())}, '
                      f'{time.time()-t0:.0f}s', flush=True)
    else:
        jobs = [(1000 + r, a.upto, a.starter, a.iters, not a.no_catch,
                 a.team_size, a.player_brain, a.wild, a.boss_repeat, r, r == 0)
                for r in range(a.runs)]
        with Pool(min(a.procs, len(jobs))) as pool:
            done = 0
            for x, y, m, battles, wins, top, nb, nr, pv in pool.imap_unordered(
                    _run_one, jobs):
                if len(x):
                    X.append(x); Y.append(y); M.append(m); PROV.append(pv)
                counts['boss'] += nb
                counts['regular'] += nr
                totals.append((battles, wins, top))
                done += 1
                rows = sum(len(v) for v in X)
                el = time.time() - t0
                eta = el / done * (len(jobs) - done)
                print(f'  == {done}/{a.runs} runs, {rows:,} rows, {el:.0f}s '
                      f'elapsed, eta {eta:.0f}s', flush=True)
        X = [np.vstack(X)] if X else []
        Y = [np.vstack(Y)] if Y else []
        M = [np.vstack(M)] if M else []
        PROV = [np.vstack(PROV)] if PROV else []
        X, Y, M = (X[0] if X else []), (Y[0] if Y else []), (M[0] if M else [])
        PROV = PROV[0] if PROV else []

    b = sum(t[0] for t in totals)
    w = sum(t[1] for t in totals)
    print(f'\n{a.runs} playthroughs to {a.upto}, {b} battles, '
          f'{len(X):,} recorded decisions in {time.time()-t0:.0f}s')
    print(f'  enemy win rate across the stretch: {100*w/max(1,b):.1f}%')
    tot = max(1, counts['boss'] + counts['regular'])
    print(f'  decisions from boss battles: {counts["boss"]:,} '
          f'({100*counts["boss"]/tot:.1f}%), regular {counts["regular"]:,} '
          f'(--boss-repeat {a.boss_repeat})')
    lv = [t[2] for t in totals]
    print(f'  player top level at the end: min {min(lv)}, '
          f'median {sorted(lv)[len(lv)//2]}, max {max(lv)}')


    if a.out:
        X = np.array(X, np.float32); Y = np.array(Y, np.float32)
        M = np.array(M, np.float32)
        C.validate_dataset(X, Y, M, a.out)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        np.savez_compressed(a.out, X=X, Y=Y, M=M,
                            format_version=np.int64(C.FORMAT_VERSION),
                            feature_schema=np.str_(C.SCHEMA),
                            pool_version=np.int64(C.POOL_VERSION),
                            source=np.str_(f'playthrough:{a.starter}:{a.upto}'),
                            # per row: was it a boss battle, did the enemy win.
                            # Outcome-based filtering needs this and it cannot
                            # be recovered from the feature vector afterwards.
                            prov=np.asarray(PROV, np.int8))
        print(f'  wrote {a.out}: {len(X):,} rows')


if __name__ == '__main__':
    main()
