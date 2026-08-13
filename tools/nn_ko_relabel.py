"""Create the balanced KO-aware train/benchmark split used by the ROM model.

Fresh datasets already contain the corrected certain-KO feature and should use
the default path. ``--repair-dead-certain`` exists only to migrate historical
52-feature archives whose certain-KO column was identically zero. The winning
integrated recipe uses ``--repeat 1``: force available finishes, but do not
oversample them, because heavier repetition reduced full-battle win rate.
"""
import argparse
import numpy as np
import nn_contract as C

PM, NM = C.PER_MOVE, C.NMOVES


def repair_certain(X):
    X = X.copy()
    for j in range(NM):
        b = j * PM
        acc = np.clip(X[:, b + 4], 1e-6, 1.0)
        on_hit_min_ratio = X[:, b] / acc * 0.916
        X[:, b + 2] = ((acc >= 230 / 255.0) &
                       (on_hit_min_ratio >= 1.0) &
                       (X[:, b] > 0)).astype(np.float32)
    return X


def force_finishes(X, Y, M):
    Y = Y.copy(); changed = 0
    for i in range(len(X)):
        certain = [j for j in range(NM) if M[i, j] > 0 and X[i, j*PM+2] > .5]
        likely = [j for j in range(NM) if M[i, j] > 0 and X[i, j*PM+3] > .5]
        kos = certain or likely
        if not kos:
            continue
        pick = max(kos, key=lambda j: (X[i, j*PM], X[i, j*PM+4]))
        old = int(np.argmax(np.where(M[i] > 0, Y[i], -1e9)))
        changed += old != pick
        Y[i] = 0; Y[i, pick] = 1
    return Y, changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('train'); ap.add_argument('bench')
    ap.add_argument('--repeat', type=int, default=1,
                    help='KO-row copies in training; integrated recipe is 1')
    ap.add_argument('--repair-dead-certain', action='store_true',
                    help='only for historical datasets with feature 2 always zero')
    ap.add_argument('--no-force-finishes', action='store_true',
                    help='leave the labels alone. force_finishes rewrites any '
                         'label to the biggest available KO, which repairs an '
                         'MCTS teacher and overrides a solver one')
    ap.add_argument('--seed', type=int, default=8675309)
    a = ap.parse_args()
    if a.repeat < 1:
        raise SystemExit('--repeat must be >= 1')
    d = np.load(a.src)
    X = d['X'].astype(np.float32); Y = d['Y'].astype(np.float32)
    M = d['M'].astype(np.float32)
    C.validate_dataset(X, Y, M, a.src)
    dead = not np.any(X[:, 2:C.NMOVES*C.PER_MOVE:C.PER_MOVE] > .5)
    schema = str(d['feature_schema']) if 'feature_schema' in d else ''
    if dead and schema != C.SCHEMA and not a.repair_dead_certain:
        raise SystemExit('certain-KO feature is dead; regenerate data or pass '
                         '--repair-dead-certain for a historical archive')
    if a.repair_dead_certain:
        X = repair_certain(X)
    Y, changed = (Y, 0) if a.no_force_finishes else force_finishes(X, Y, M)
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(X)); cut = int(.8 * len(X))
    tr, te = order[:cut], order[cut:]
    ko = np.array([any(M[i,j] > 0 and (X[i,j*PM+2] > .5 or X[i,j*PM+3] > .5)
                       for j in range(NM)) for i in tr])
    hard = tr[ko]
    train_idx = rng.permutation(np.concatenate([tr] + [hard] * (a.repeat - 1)))
    meta = dict(format_version=np.int64(C.FORMAT_VERSION),
                feature_schema=np.str_(C.SCHEMA), pool_version=np.int64(C.POOL_VERSION), ko_repeat=np.int64(a.repeat),
                split_seed=np.int64(a.seed))
    # provenance is per row, so it follows the shuffle and the oversampling
    # rather than the file. Without this the benchmark cannot be broken down by
    # outcome, which is the one breakdown that says whether the policy is
    # learning from battles the enemy actually won.
    prov = d['prov'] if 'prov' in d and len(d['prov']) == len(X) else None
    ptr = {'prov': np.asarray(prov, np.int8)[train_idx]} if prov is not None else {}
    pte = {'prov': np.asarray(prov, np.int8)[te]} if prov is not None else {}
    np.savez_compressed(a.train, X=X[train_idx], Y=Y[train_idx], M=M[train_idx],
                        pipeline_stage=np.str_('ko_train'), **meta, **ptr)
    np.savez_compressed(a.bench, X=X[te], Y=Y[te], M=M[te],
                        pipeline_stage=np.str_('ko_benchmark'), **meta, **pte)
    C.validate_dataset(X[train_idx], Y[train_idx], M[train_idx], a.train)
    certain = sum(any(X[i,j*PM+2] > .5 and M[i,j] > 0 for j in range(NM)) for i in range(len(X)))
    likely = sum(any(X[i,j*PM+3] > .5 and M[i,j] > 0 for j in range(NM)) for i in range(len(X)))
    mode = 'historical repair' if a.repair_dead_certain else 'fresh exact feature'
    print(f'rows {len(X):,}; mode: {mode}; certain-KO {certain:,}; expected-KO {likely:,}')
    print(f'forced labels changed {changed:,}; train {len(train_idx):,}; held out {len(te):,}')
    if prov is None:
        print('no per-row provenance carried through; outcome breakdowns will '
              'not be available on this split')
    else:
        p = np.asarray(prov)
        print(f'provenance carried: {100*(p[:,1]==1).mean():.1f}% of rows from '
              f'battles the enemy won, {100*(p[:,0]==1).mean():.1f}% from bosses')

if __name__ == '__main__':
    main()
