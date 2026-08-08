"""Training data and evaluation drawn from the trainers actually in the game.

`POOL` is 19 hand-picked level-55 Pokemon. The trainers the AI will face have a
median level of **26** and level-up movesets, so a policy selected on the pool is
selected on states it will rarely see. This runs the same MCTS teacher over the
real roster instead: 390 of the 391 parties in `data/trainers/parties.asm`,
built by `rom_trainers.py`, all of which the simulator now models faithfully.

Two things this fixes that more pool battles cannot:

  - **the distribution matches deployment.** Damage/HP ratios, movesets and
    speed tiers at level 26 are not the level-55 ones, and the feature vector is
    only partly scale-free.
  - **the benchmark stops saturating.** Six synthetic matchups had one column at
    100% for a greedy brain and two near the floor for everything; there are
    hundreds of real ones, and they span the difficulty range by construction.

Matchmaking pairs parties within a level band, because a level-11 Youngster
against Lance teaches nothing and measures nothing. `--boss` restricts to the
classes the ROM itself gives the good AI to.

    python nn_trainer_pipeline.py --battles 400 --iters 300 --out out/trainers.npz
    python nn_trainer_pipeline.py --eval out/nn_model.npz --seeds 40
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

import nn_contract as C

# The classes data/trainers/move_choices.asm gives the good AI to. Policy
# quality cannot show up against a Bug Catcher's Caterpie, so these are scored
# separately rather than averaged into the same number.
BOSS_CLASSES = {'Brock', 'Misty', 'LtSurge', 'Erika', 'Koga', 'Blaine',
                'Sabrina', 'Giovanni', 'Lorelei', 'Bruno', 'Agatha', 'Lance',
                'Rival1', 'Rival2', 'Rival3', 'ProfOak', 'Champion',
                'CooltrainerM', 'CooltrainerF', 'Channeler'}

LEVEL_BAND = 6      # pair parties whose mean levels are within this many levels


def _mean_level(mons):
    return sum(m['level'] for m in mons) / len(mons)


def matchups(seed=1234, boss_only=False, min_level=1):
    """Level-matched (enemy, player) party pairs from the real roster."""
    import rom_trainers as RT
    roster = RT.roster(min_level=min_level)
    if boss_only:
        roster = [r for r in roster if r[0] in BOSS_CLASSES]
    rng = random.Random(seed)
    by_level = sorted(roster, key=lambda r: _mean_level(r[2]))
    pairs = []
    for i, (cls, idx, mons) in enumerate(by_level):
        lo = _mean_level(mons) - LEVEL_BAND
        hi = _mean_level(mons) + LEVEL_BAND
        near = [r for j, r in enumerate(by_level)
                if j != i and lo <= _mean_level(r[2]) <= hi]
        if not near:
            continue
        opp = rng.choice(near)
        pairs.append((f'{cls}#{idx}', mons, opp[2]))
    rng.shuffle(pairs)
    return pairs


# --------------------------------------------------------------- generation
_W = {}


def _init(iters, boss_only, min_level):
    import gen1_battle as BT
    BT.load(os.path.join(ROOT, 'pokered.gbc'))
    import gen1_mcts as MC
    import ai_full_eval as FE
    import nn_dataset_mcts as DS
    _W.update(MC=MC, FE=FE, DS=DS, BT=BT, iters=iters,
              pairs=matchups(boss_only=boss_only, min_level=min_level))


def _battle(seed):
    MC, FE, DS, BT = _W['MC'], _W['FE'], _W['DS'], _W['BT']
    label, eteam, pteam = _W['pairs'][seed % len(_W['pairs'])]
    X, Y, M = [], [], []
    mcts = MC.MCTSBrain(iterations=_W['iters'], rollout_brain=FE.StatusBrain(),
                        allow_switch=True, seed=seed, state_keyed=True,
                        reuse_tree=True)
    rec = DS.RecordingBrain(mcts, X, Y, M)
    opp = [FE.DamageBrain(), FE.StatusBrain(), FE.StageBrain()][seed % 3]
    BT.run_battle(rec, opp, eteam, pteam, seed=seed)
    return (np.array(X, np.float32), np.array(Y, np.float32),
            np.array(M, np.float32))


def generate(battles, iters, procs, out, boss_only=False, min_level=1):
    seeds = [500_000 + i for i in range(battles)]
    print(f'{battles} battles over the real roster, {iters} iters, '
          f'{procs} processes', flush=True)
    t0 = time.time()
    X, Y, M = [], [], []
    done = 0
    with Pool(procs, initializer=_init,
              initargs=(iters, boss_only, min_level)) as pool:
        for x, y, m in pool.imap_unordered(_battle, seeds, chunksize=1):
            if len(x):
                X.append(x); Y.append(y); M.append(m)
            done += 1
            if done % 25 == 0:
                rows = sum(len(v) for v in X)
                el = time.time() - t0
                print(f'  {done}/{battles} battles, {rows:,} rows, {el:.0f}s '
                      f'(eta {el/done*(battles-done):.0f}s)', flush=True)
    X, Y, M = np.vstack(X), np.vstack(Y), np.vstack(M)
    C.validate_dataset(X, Y, M, out)
    np.savez_compressed(out, X=X, Y=Y, M=M,
                        format_version=np.int64(C.FORMAT_VERSION),
                        feature_schema=np.str_(C.SCHEMA),
                        pool_version=np.int64(C.POOL_VERSION),
                        source=np.str_('rom_trainers'))
    print(f'\nwrote {out}: {len(X):,} rows in {time.time()-t0:.0f}s')


# --------------------------------------------------------------- evaluation
_E = {}


def _eval_init(spec, oppspec, boss_only, min_level):
    import gen1_battle as BT
    BT.load(os.path.join(ROOT, 'pokered.gbc'))
    import parallel_eval as PE
    _E['brain'] = PE._build(spec)
    _E['opp'] = PE._build(oppspec)
    _E['BT'] = BT
    _E['pairs'] = matchups(boss_only=boss_only, min_level=min_level)


def _eval_one(args):
    i, seed = args
    BT = _E['BT']
    label, eteam, pteam = _E['pairs'][i]
    r = BT.run_battle(_E['brain'], _E['opp'], eteam, pteam, seed)
    return label, r['enemy_won'], r['turns']


def evaluate(spec, oppspec, seeds, procs, boss_only=False, min_level=1):
    """Win rate over every level-matched real matchup."""
    pairs = matchups(boss_only=boss_only, min_level=min_level)
    jobs = [(i, 9000 + s) for i in range(len(pairs)) for s in range(seeds)]
    with Pool(procs, initializer=_eval_init,
              initargs=(spec, oppspec, boss_only, min_level)) as pool:
        out = pool.map(_eval_one, jobs, chunksize=8)
    per = collections.defaultdict(lambda: [0, 0])
    wins = turns = 0
    for label, won, tn in out:
        per[label][0] += won
        per[label][1] += 1
        wins += won
        turns += tn
    return (100.0 * wins / len(out), turns / len(out),
            {k: 100.0 * v[0] / v[1] for k, v in per.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--battles', type=int, default=400)
    ap.add_argument('--iters', type=int, default=300)
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--out', default=os.path.join(ROOT, 'out/trainers_raw.npz'))
    ap.add_argument('--boss', action='store_true',
                    help='only the classes the ROM gives the good AI to')
    ap.add_argument('--min-level', type=int, default=1)
    ap.add_argument('--eval', help='score a model instead of generating')
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--kind', default='nnfixed')
    ap.add_argument('--worst', type=int, default=8,
                    help='how many worst matchups to list')
    a = ap.parse_args()

    if a.eval:
        for opp in ('damage', 'status'):
            wr, tn, per = evaluate((a.kind, {'model': os.path.abspath(a.eval)}),
                                   (opp, {}), a.seeds, a.procs,
                                   a.boss, a.min_level)
            tag = 'boss classes' if a.boss else 'all trainers'
            print(f'{os.path.basename(a.eval)} vs {opp:<7} ({tag}): '
                  f'{wr:.1f}% over {len(per)} matchups, {tn:.1f} turns')
            worst = sorted(per.items(), key=lambda kv: kv[1])[:a.worst]
            print('   worst: ' + ', '.join(f'{k} {v:.0f}%' for k, v in worst))
        return

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    generate(a.battles, a.iters, a.procs, a.out, a.boss, a.min_level)


if __name__ == '__main__':
    main()
