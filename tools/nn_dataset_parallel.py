"""Shardable, multi-core MCTS dataset generation.

Two levels of parallelism, because the two platforms people use differ:

  --procs N          processes on one machine (near-linear; battles are independent)
  --shard i --of K   split the work across K *machines*, each writing its own file

Shards use disjoint seed ranges, so the pieces are independent and can be
concatenated in any order with `--merge`.

GPU is of no use here. The network is ~2k parameters and trains in seconds; all
the time goes into MCTS rollouts, which are CPU-bound pure Python. Pick the
platform with the most cores, not the best accelerator.

    python nn_dataset_parallel.py --battles 800 --procs 8 --out data.npz
    python nn_dataset_parallel.py --battles 800 --shard 0 --of 4 --out part0.npz
    python nn_dataset_parallel.py --merge part0.npz part1.npz --out all.npz
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool, cpu_count

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import nn_contract as C

_W = {}


def _init(iters):
    import gen1_battle as BT
    import gen1_mcts as MC
    import ai_full_eval as FE
    import nn_dataset_mcts as DS
    BT.load(os.path.join(ROOT, 'pokered.gbc'))
    _W['MC'], _W['FE'], _W['DS'], _W['BT'] = MC, FE, DS, BT
    _W['iters'] = iters


def _battle(args):
    """One battle: MCTS acts and labels every state it reaches."""
    import random
    seed, iters = args
    MC, FE, DS, BT = _W['MC'], _W['FE'], _W['DS'], _W['BT']
    rng = random.Random(seed)
    X, Y, M = [], [], []
    mcts = MC.MCTSBrain(iterations=iters, rollout_brain=FE.StatusBrain(),
                        allow_switch=True, seed=seed, state_keyed=True,
                        reuse_tree=True)
    rec = DS.RecordingBrain(mcts, X, Y, M)
    opp = [FE.DamageBrain(), FE.StatusBrain(), FE.StageBrain()][seed % 3]
    eteam = rng.sample(DS.POOL, 3)
    pteam = rng.sample(DS.POOL, 3)
    BT.run_battle(rec, opp, eteam, pteam, seed=seed)
    return (np.array(X, np.float32), np.array(Y, np.float32),
            np.array(M, np.float32))


def merge(paths, out):
    Xs, Ys, Ms = [], [], []
    for p in paths:
        d = np.load(p)
        C.validate_archive(d, p)
        Xs.append(d['X']); Ys.append(d['Y']); Ms.append(d['M'])
    X, Y, M = np.vstack(Xs), np.vstack(Ys), np.vstack(Ms)
    C.validate_dataset(X, Y, M, out)
    np.savez_compressed(out, X=X, Y=Y, M=M, format_version=np.int64(C.FORMAT_VERSION),
                            feature_schema=np.str_(C.SCHEMA), pool_version=np.int64(C.POOL_VERSION))
    print(f'merged {len(paths)} shards -> {out}: {len(X):,} rows')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--battles', type=int, default=400)
    ap.add_argument('--iters', type=int, default=1000)
    ap.add_argument('--procs', type=int, default=0)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--of', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(ROOT, 'nn_big_dataset.npz'))
    ap.add_argument('--merge', nargs='*')
    a = ap.parse_args()

    if a.merge:
        merge(a.merge, a.out)
        return

    procs = a.procs or cpu_count()
    # disjoint seeds per shard, so machines never duplicate work
    seeds = [100_000 + i for i in range(a.battles) if i % a.of == a.shard]
    print(f'shard {a.shard+1}/{a.of}: {len(seeds)} battles, {a.iters} iters, '
          f'{procs} processes', flush=True)

    t0 = time.time()
    X, Y, M = [], [], []
    done = 0
    with Pool(procs, initializer=_init, initargs=(a.iters,)) as pool:
        for x, y, m in pool.imap_unordered(
                _battle, [(s, a.iters) for s in seeds], chunksize=1):
            if len(x):
                X.append(x); Y.append(y); M.append(m)
            done += 1
            if done % 25 == 0:
                rows = sum(len(v) for v in X)
                el = time.time() - t0
                print(f'  {done}/{len(seeds)} battles, {rows:,} rows, '
                      f'{el:.0f}s (eta {el/done*(len(seeds)-done):.0f}s)', flush=True)
                # checkpoint: a crash late in a long run should not cost it all
                np.savez_compressed(a.out + '.partial', X=np.vstack(X),
                                    Y=np.vstack(Y), M=np.vstack(M))

    X, Y, M = np.vstack(X), np.vstack(Y), np.vstack(M)
    C.validate_dataset(X, Y, M, a.out)
    np.savez_compressed(a.out, X=X, Y=Y, M=M, format_version=np.int64(C.FORMAT_VERSION),
                            feature_schema=np.str_(C.SCHEMA), pool_version=np.int64(C.POOL_VERSION))
    if os.path.exists(a.out + '.partial'):
        os.remove(a.out + '.partial')
    print(f'\nwrote {a.out}: {len(X):,} rows in {time.time()-t0:.0f}s')
    print(f'  {len(X)/max(1,time.time()-t0):.1f} rows/sec on {procs} cores')


if __name__ == '__main__':
    main()
