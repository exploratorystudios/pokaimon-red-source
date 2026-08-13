"""Build the self-contained ROM52 remote-training tarball reproducibly."""
import hashlib, json, os, sys, tarfile, tempfile
from pathlib import Path

sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import nn_contract as C

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'pokered_ai_remote.tar.gz'


def digest(path):
    h=hashlib.sha256(); h.update(path.read_bytes()); return h.hexdigest()


def main():
    roots=[ROOT/'run_all.py',ROOT/'REMOTE_TRAINING.md',
           ROOT/'tools'/'build_training_bundle.py',
           ROOT/'notebooks'/'pokered_ai_training.ipynb',
           ROOT/'notebooks'/'pokered_solver_training.ipynb']
    tools=[]
    for p in (ROOT/'tools').glob('*.py'):
        if (p.name.startswith(('nn_','nnbrain','gen1_')) or
                p.name in ('ai_full_eval.py','parallel_eval.py','run_auto.py')):
            tools.append(p)
    tools.append(ROOT/'tools'/'move_table.json')
    # the solver teacher and the tools that justify it. `gen1_solver*.py` is
    # already caught by the gen1_ prefix; these are not, and a bundle without
    # them ships a --teacher solver flag whose evidence cannot be reproduced.
    tools+=[ROOT/'tools'/'oracle_eval.py', ROOT/'tools'/'solver_coverage.py',
            ROOT/'tools'/'teacher_eval.py', ROOT/'tools'/'teacher_trace.py',
            ROOT/'tools'/'prune_eval.py']
    tools+=[ROOT/'tools'/'rom_trainers.py',ROOT/'tools'/'rom_progression.py',
            ROOT/'tools'/'rom_player.py']
    constants=[ROOT/'constants'/n for n in
               ('move_constants.asm','move_effect_constants.asm','type_constants.asm')]
    data=list((ROOT/'data'/'types').glob('*'))
    # the real trainer roster: nn_trainer_pipeline.py rebuilds all 391 parties
    # from these, so they have to travel with the bundle
    data+=[ROOT/'data'/'trainers'/'parties.asm',
           ROOT/'data'/'pokemon'/'evos_moves.asm']
    data+=sorted((ROOT/'data'/'pokemon'/'base_stats').glob('*.asm'))
    constants=constants+[ROOT/'constants'/'pokemon_constants.asm',
                         ROOT/'constants'/'trainer_constants.asm']
    # the progression model: where trainers stand, in what order, and what is
    # catchable on the way
    data+=[ROOT/'data'/'growth_rates.asm',
           ROOT/'data'/'maps'/'town_map_order.asm',
           ROOT/'data'/'trainers'/'move_choices.asm',
           ROOT/'data'/'maps'/'badge_maps.asm']
    data+=sorted((ROOT/'data'/'maps'/'objects').glob('*.asm'))
    data+=sorted((ROOT/'data'/'wild'/'maps').glob('*.asm'))
    files=sorted(set(roots+tools+constants+data),key=lambda p:str(p))
    for p in files:
        if not p.is_file(): raise SystemExit(f'missing bundle input {p}')
    with tempfile.TemporaryDirectory(prefix='pokered-rom52-') as td:
        stage=Path(td)
        manifest={'format':C.SCHEMA,'topology':[C.NFEAT,C.NHIDDEN,C.NOUT],
                  'input_q':C.INPUT_Q,'input_clamp':C.IN_CLAMP,'files':{}}
        for src in files:
            rel=src.relative_to(ROOT)
            if rel==Path('REMOTE_TRAINING.md'): rel=Path('README.md')
            dst=stage/rel; dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(src.read_bytes())
            manifest['files'][str(rel)]={'bytes':dst.stat().st_size,'sha256':digest(dst)}
        (stage/'BUNDLE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
        with tarfile.open(OUT,'w:gz',format=tarfile.PAX_FORMAT) as tf:
            for p in sorted(stage.rglob('*')):
                tf.add(p,arcname='./'+str(p.relative_to(stage)),recursive=False)
    print(f'wrote {OUT} ({OUT.stat().st_size:,} bytes, {len(files)} source files)')

if __name__=='__main__': main()
