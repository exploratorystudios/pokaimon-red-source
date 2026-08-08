"""Canonical remote training pipeline for the integrated Pokémon Red NN.

Produces only ROM-compatible 60→40→6 int8 models. The order is deliberate:
MCTS data -> balanced forced-finish split -> one-hot masked CE -> fixed-point
holdout and battle benchmarks -> assembly export. Nothing is integrated here;
returned artifacts are validated again in the ROM repository.
"""
import argparse, hashlib, json, os, subprocess, sys
import numpy as np

ROOT=os.path.dirname(os.path.abspath(__file__)); TOOLS=os.path.join(ROOT,'tools')
sys.path.insert(0,TOOLS)
import nn_contract as C


def run(*args):
    cmd=[sys.executable,*map(str,args)]; print('  $',' '.join(cmd),flush=True)
    subprocess.run(cmd,cwd=ROOT,check=True)


def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--battles',type=int,default=400)
    ap.add_argument('--iters',type=int,default=1000)
    ap.add_argument('--procs',type=int,default=os.cpu_count() or 1)
    ap.add_argument('--eval-seeds',type=int,default=80)
    ap.add_argument('--team-pairs',type=int,default=6)
    ap.add_argument('--epochs',type=int,default=400)
    ap.add_argument('--out',default=os.path.join(ROOT,'out'))
    ap.add_argument('--skip-data',action='store_true')
    ap.add_argument('--repair-dead-certain',action='store_true',
                    help='only when importing a historical pre-rom52_v1 dataset')
    ap.add_argument('--skip-battles',action='store_true')
    ap.add_argument('--min-confidence',type=float,default=0.60,
                    help='drop labels the search never committed to. Visit '
                         'shares below this are noise rather than judgement, '
                         'and the policy amplifies them: the playthrough model '
                         'switched on 57%% of turns from labels that chose '
                         'switch 27%% of the time. 0.45 measured +17%% wipes '
                         'and -23 turns per battle; 0 restores the old path.')
    a=ap.parse_args(); os.makedirs(a.out,exist_ok=True)
    raw=os.path.join(a.out,'nn_dataset_raw.npz')
    clean=os.path.join(a.out,'nn_dataset_annot.npz')
    train=os.path.join(a.out,'nn_train.npz')
    bench=os.path.join(a.out,'nn_benchmark.npz')
    model=os.path.join(a.out,'nn_model.npz')
    weights=os.path.join(a.out,'ai_policy_weights.asm')
    results=os.path.join(a.out,'results.json')

    if not a.skip_data:
        run(os.path.join(TOOLS,'nn_dataset_parallel.py'),'--battles',a.battles,
            '--iters',a.iters,'--procs',a.procs,'--out',raw)
    if not os.path.exists(raw):
        raise SystemExit(f'missing {raw}; generate it or place merged shards there')
    d=np.load(raw); C.validate_dataset(d['X'],d['Y'],d['M'],raw)

    # annotate before relabeling, exactly as run_auto.py does. Skipping this was
    # worth 31.6% of the enemy's sleep-window turns spent re-casting sleep on an
    # already-sleeping target: a move with zero landing chance, no damage and no
    # stat effect, which does nothing at all. The labels teach it, so mask them.
    annot=[os.path.join(TOOLS,'nn_annotate.py'),raw,clean]
    if a.min_confidence>0: annot.append(f'--min-confidence={a.min_confidence}')
    run(*annot)

    relabel=[os.path.join(TOOLS,'nn_ko_relabel.py'),clean,train,bench,'--repeat','1']
    if a.repair_dead_certain: relabel.append('--repair-dead-certain')
    run(*relabel)
    run(os.path.join(TOOLS,'nn_train_ce.py'),train,model,'--hidden',C.NHIDDEN,
        '--epochs',a.epochs,'--onehot')
    C.validate_model(np.load(model),model)
    bench_cmd=[os.path.join(TOOLS,'nn_benchmark.py'),model,bench,'--json',results,
               '--procs',a.procs,'--team-pairs',a.team_pairs]
    if not a.skip_battles: bench_cmd += ['--battle-seeds',a.eval_seeds]
    run(*bench_cmd)
    run(os.path.join(TOOLS,'nn_fixed_sim.py'),model,bench)
    run(os.path.join(TOOLS,'nn_export.py'),model,weights)

    manifest={'format':C.SCHEMA,'topology':[C.NFEAT,C.NHIDDEN,C.NOUT],
              'input_q':C.INPUT_Q,'input_clamp':C.IN_CLAMP,
              'min_confidence':a.min_confidence,
              'artifacts':{os.path.basename(p):{'bytes':os.path.getsize(p),'sha256':sha256(p)}
                           for p in (raw,clean,train,bench,model,weights,results)}}
    with open(os.path.join(a.out,'manifest.json'),'w') as f: json.dump(manifest,f,indent=2)
    print()
    print(f'ROM-compatible artifacts in {a.out}')
    for name,meta in manifest['artifacts'].items():
        print(f'  {name:<24}{meta["bytes"]:>10,}  {meta["sha256"][:16]}…')

if __name__=='__main__': main()
