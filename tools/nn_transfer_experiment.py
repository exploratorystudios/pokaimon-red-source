"""Does one distribution's policy transfer to another, and in which direction?

Given a trainer-roster dataset (3b) and a playthrough dataset (3d), this trains
five arms and scores every one of them on all three metrics, because this
project has repeatedly been misled by scoring a model on a distribution it was
not trained for:

  B          trainer roster only
  D          playthrough only
  B->D       B fine-tuned on the playthrough set
  D->B       D fine-tuned on the trainer set
  MIX        both datasets concatenated and shuffled

MIX is not padding. Sequential fine-tuning is the thing being asked about, but
it is also the arm most exposed to catastrophic forgetting - the second dataset
can simply overwrite the first - and a shuffled mixture is the standard control
that says whether the ordering mattered at all or whether having both is what
helped. Without it, "B->D beat B" cannot be distinguished from "more data beat
less data".

Fine-tuning uses a lower learning rate than the from-scratch arms; the default
here is a fifth. Warm starts read the float weights `nn_train_ce.py` now stores,
so no arm begins from quantization error.

    python nn_transfer_experiment.py trainers_raw.npz playthrough_raw.npz --out out/transfer
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import nn_contract as C


def sh(*args, quiet=True):
    cmd = [sys.executable, *map(str, args)]
    subprocess.run(cmd, cwd=HERE, check=True,
                   stdout=subprocess.DEVNULL if quiet else None)


def prepare(raw, out, tag):
    """annotate -> KO relabel, the standard path, per dataset."""
    annot = os.path.join(out, f'{tag}.annot.npz')
    train = os.path.join(out, f'{tag}.train.npz')
    bench = os.path.join(out, f'{tag}.bench.npz')
    sh(os.path.join(HERE, 'nn_annotate.py'), raw, annot)
    sh(os.path.join(HERE, 'nn_ko_relabel.py'), annot, train, bench, '--repeat', 1)
    return train, bench


def merge(paths, out_path):
    Xs, Ys, Ms = [], [], []
    for p in paths:
        d = np.load(p)
        Xs.append(d['X']); Ys.append(d['Y']); Ms.append(d['M'])
    X, Y, M = np.vstack(Xs), np.vstack(Ys), np.vstack(Ms)
    rng = np.random.default_rng(20260806)
    idx = rng.permutation(len(X))
    # ko_repeat and split_seed are not decoration: nn_train_ce.load() reads
    # ko_repeat to refuse oversampled sets, and dies without it.
    np.savez_compressed(out_path, X=X[idx], Y=Y[idx], M=M[idx],
                        pipeline_stage=np.str_('ko_train'),
                        format_version=np.int64(C.FORMAT_VERSION),
                        feature_schema=np.str_(C.SCHEMA),
                        pool_version=np.int64(C.POOL_VERSION),
                        ko_repeat=np.int64(1),
                        split_seed=np.int64(8675309))
    return out_path, len(X)


def train(data, model, epochs, lr, init=None):
    args = [os.path.join(HERE, 'nn_train_ce.py'), data, model,
            '--hidden', C.NHIDDEN, '--epochs', epochs, '--onehot', '--lr', lr]
    if init:
        args += ['--init', init]
    sh(*args)
    return model


def score(model, seeds, procs, playthrough_runs):
    """All three metrics. A model is only understood against all of them."""
    import nn_sleep_ablation as AB
    import nn_trainer_pipeline as TP
    import nn_playthrough_eval as PE2
    from parallel_eval import sample_team_pairs

    out = {}
    pairs = sample_team_pairs(6, seed=2468)
    r = AB.score(model, 'nnfixed', seeds, pairs, procs)
    out['pool'] = round(r['mean_win'], 1)

    wr, _, _ = TP.evaluate(('nnfixed', {'model': model}), ('status', {}),
                           2, procs)
    out['roster'] = round(wr, 1)

    a = PE2.measure(('nnfixed', {'model': model}), playthrough_runs, 5000, True)
    n = max(1, a['battles'])
    out['play_win'] = round(100 * a['wins'] / n, 1)
    out['play_turns'] = round(a['turns'] / n, 1)
    out['play_faints'] = round(a['faints'] / n, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('trainers_raw', help='raw dataset from nn_trainer_pipeline')
    ap.add_argument('playthrough_raw', help='raw dataset from nn_playthrough')
    ap.add_argument('--out', default=os.path.join(ROOT, 'out/transfer'))
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--finetune-epochs', type=int, default=150)
    ap.add_argument('--lr', type=float, default=0.05)
    ap.add_argument('--finetune-lr', type=float, default=0.01)
    ap.add_argument('--seeds', type=int, default=40)
    ap.add_argument('--play-runs', type=int, default=2)
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    a = ap.parse_args()
    # subprocesses run with cwd=tools/, so any relative input path would break
    a.trainers_raw = os.path.abspath(a.trainers_raw)
    a.playthrough_raw = os.path.abspath(a.playthrough_raw)
    a.out = os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)

    for path in (a.trainers_raw, a.playthrough_raw):
        d = np.load(path)
        C.validate_archive(d, path)
        C.check_pool_version(d, path)
        src = str(d['source']) if 'source' in d else 'pool'
        print(f'{os.path.basename(path):<28}{d["X"].shape[0]:>8,} rows  ({src})')

    b_train, _ = prepare(a.trainers_raw, a.out, 'B')
    d_train, _ = prepare(a.playthrough_raw, a.out, 'D')
    mix_train, nmix = merge([b_train, d_train],
                            os.path.join(a.out, 'MIX.train.npz'))
    print(f'{"mixed":<28}{nmix:>8,} rows\n')

    models = {}
    print('training B (trainer roster only)', flush=True)
    models['B'] = train(b_train, os.path.join(a.out, 'B.npz'), a.epochs, a.lr)
    print('training D (playthrough only)', flush=True)
    models['D'] = train(d_train, os.path.join(a.out, 'D.npz'), a.epochs, a.lr)
    print('fine-tuning B on the playthrough set', flush=True)
    models['B->D'] = train(d_train, os.path.join(a.out, 'B_to_D.npz'),
                           a.finetune_epochs, a.finetune_lr, init=models['B'])
    print('fine-tuning D on the trainer set', flush=True)
    models['D->B'] = train(b_train, os.path.join(a.out, 'D_to_B.npz'),
                           a.finetune_epochs, a.finetune_lr, init=models['D'])
    print('training MIX (both, shuffled)', flush=True)
    models['MIX'] = train(mix_train, os.path.join(a.out, 'MIX.npz'),
                          a.epochs, a.lr)

    print('\nscoring every arm on every metric', flush=True)
    rows = {}
    for name, path in models.items():
        rows[name] = score(os.path.abspath(path), a.seeds, a.procs, a.play_runs)
        print(f'  {name} done', flush=True)

    print(f'\n{"arm":<8}{"POOL":>8}{"roster":>9}{"play win":>10}'
          f'{"turns":>8}{"faints":>9}')
    for name in ('B', 'D', 'B->D', 'D->B', 'MIX'):
        r = rows[name]
        print(f'{name:<8}{r["pool"]:>7.1f}%{r["roster"]:>8.1f}%'
              f'{r["play_win"]:>9.1f}%{r["play_turns"]:>8.1f}{r["play_faints"]:>9.2f}')

    with open(os.path.join(a.out, 'transfer.json'), 'w') as f:
        json.dump(rows, f, indent=2)
    print(f'\nwrote {os.path.join(a.out, "transfer.json")}')
    print('Read across the row, not down a column: an arm that wins one metric '
          'and loses the other two has specialised, not improved.')


if __name__ == '__main__':
    main()
