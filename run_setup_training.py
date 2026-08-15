"""Train a setup-capable policy from the heuristic teacher, end to end.

`run_all.py` is the canonical pipeline and this changes exactly one stage of it:
the teacher. Everything downstream - annotate, KO-relabel, masked one-hot CE,
fixed-point validation, assembly export - is the same code and the same
`nn_contract` schema, so the resulting weights drop into the ROM unchanged.

Why a different teacher at all: §"The sleep window" measured the MCTS teacher
spending 0.3% of its free turns on stat moves. A search that never sets up
cannot teach setup no matter how many battles it plays, so the ceiling on
setup behaviour is a property of the teacher, not of the data volume.

Two deviations from `run_all.py`, both forced by the label format:

  --min-confidence 0   heuristic labels are one-hot, so a confidence filter
                       either keeps every row or drops every row. Passing the
                       0.60 default here would be measuring nothing.
  --epochs 400         unchanged, but the row count is ~30x smaller than a
                       production MCTS collection, so the model is smaller-data
                       rather than differently-shaped. Treat the result as a
                       behavioural probe first and a candidate second.

    python run_setup_training.py --battles 200
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(ROOT, 'tools')
sys.path.insert(0, TOOLS)
import nn_contract as C


def run(*args):
    cmd = [sys.executable, *map(str, args)]
    print('  $', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--battles', type=int, default=200)
    ap.add_argument('--teacher', default='setup')
    ap.add_argument('--epochs', type=int, default=400)
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--out', default=os.path.join(ROOT, 'out_setup'))
    ap.add_argument('--skip-data', action='store_true')
    ap.add_argument('--probe-runs', type=int, default=2)
    ap.add_argument('--balance', action='store_true',
                    help='inverse-frequency weighting on the class of action '
                         'the teacher chose')
    ap.add_argument('--balance-alpha', type=float, default=0.5)
    ap.add_argument('--soft', action='store_true',
                    help="train on the teacher's score margins rather than a "
                         'one-hot on its choice')
    ap.add_argument('--temp', type=float, default=0.5,
                    help='temperature on the teacher margins when --soft')
    ap.add_argument('--eval-seeds', type=int, default=8,
                    help='battle seeds for the win-rate gate. The setup probe '
                         'is a diagnostic; win rate over the 391 real matchups '
                         'is what decides whether a model ships, and omitting '
                         'it once cost a full round of tuning against a metric '
                         'that rewarded setup and ignored losing.')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    raw = os.path.join(a.out, 'raw.npz')
    clean = os.path.join(a.out, 'annot.npz')
    train = os.path.join(a.out, 'train.npz')
    bench = os.path.join(a.out, 'bench.npz')
    model = os.path.join(a.out, 'nn_model.npz')
    weights = os.path.join(a.out, 'ai_policy_weights.asm')
    results = os.path.join(a.out, 'results.json')

    if not a.skip_data:
        gen = [os.path.join(TOOLS, 'nn_setup_dataset.py'), '--battles',
               a.battles, '--teacher', a.teacher, '--procs', a.procs,
               '--out', raw]
        if a.soft:
            gen.append('--soft')
        run(*gen)
    run(os.path.join(TOOLS, 'nn_annotate.py'), raw, clean)
    run(os.path.join(TOOLS, 'nn_ko_relabel.py'), clean, train, bench,
        '--repeat', '1')
    tr = [os.path.join(TOOLS, 'nn_train_ce.py'), train, model,
          '--hidden', C.NHIDDEN, '--epochs', a.epochs]
    tr += ['--temp', a.temp] if a.soft else ['--onehot']
    if a.balance:
        tr += ['--balance', '--balance-alpha', a.balance_alpha]
    run(*tr)

    import numpy as np
    C.validate_model(np.load(model), model)
    run(os.path.join(TOOLS, 'nn_benchmark.py'), model, bench,
        '--json', results, '--procs', a.procs, '--team-pairs', 6,
        '--battle-seeds', a.eval_seeds)
    run(os.path.join(TOOLS, 'nn_fixed_sim.py'), model, bench)
    run(os.path.join(TOOLS, 'nn_export.py'), model, weights)

    # the gate: does it actually win, on the roster it will be deployed against?
    run(os.path.join(TOOLS, 'nn_trainer_pipeline.py'), '--eval', model,
        '--seeds', a.eval_seeds, '--procs', a.procs)

    # the diagnostic: does the student keep the teacher's setup?
    run(os.path.join(TOOLS, 'nn_setup_probe.py'), model,
        '--brains', f'status,stage,{a.teacher}', '--runs', a.probe_runs)


if __name__ == '__main__':
    main()
