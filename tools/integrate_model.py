"""Integrate a trained model into the ROM: export, build, verify, patch.

    python tools/integrate_model.py out/nn_model.npz
    python tools/integrate_model.py out/nn_model.npz --patch scratch.ips

Every step that can silently produce a plausible-but-wrong ROM has a check in
front of it, because this project has been burned by exactly that four times:

  1. the model must satisfy nn_contract (shape, dtype, positive scales)
  2. the built ROM's AIPolicyForward must reproduce nnbrain_fixed *for this
     model*, score for score - the weights are baked into the ROM, so a
     difftest against the previous model proves nothing
  3. AIPolicyStatusBits must still agree with nn_features_lean.status_bits,
     which is what guards the feature semantics the model was trained on
  4. the base ROM must be vanilla, or the IPS patch will encode someone else's
     changes as well

Nothing is written to PokAImon_Red.ips unless all four pass.
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import numpy as np
import nn_contract as C

VANILLA_SHA1 = 'ea9bcae617fdf159b045185467ae58b2e4a48b9a'
WEIGHTS = os.path.join(ROOT, 'data/battle/ai_policy_weights.asm')


def sh(*args, **kw):
    print('  $', ' '.join(map(str, args)), flush=True)
    return subprocess.run(list(map(str, args)), cwd=ROOT, check=True, **kw)


def sha1(path):
    h = hashlib.sha1()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def step(n, text):
    print(f'\n[{n}] {text}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--rom', default=os.path.join(ROOT, 'pokered.gbc'))
    ap.add_argument('--base', default=os.path.join(ROOT, 'PkmnRed.gb'))
    ap.add_argument('--patch', default=os.path.join(ROOT, 'PokAImon_Red.ips'))
    ap.add_argument('--cases', type=int, default=200,
                    help='difftest vectors against the built ROM')
    ap.add_argument('--skip-build', action='store_true')
    a = ap.parse_args()

    step(1, f'validate {a.model} against {C.SCHEMA}')
    m = np.load(a.model)
    C.validate_model(m, a.model)
    print(f'  {C.NFEAT} -> {C.NHIDDEN} -> {C.NOUT} int8, contract OK')

    step(2, 'export weights')
    backup = WEIGHTS + '.prev'
    if os.path.exists(WEIGHTS):
        shutil.copyfile(WEIGHTS, backup)
        print(f'  previous weights kept at {os.path.relpath(backup, ROOT)}')
    sh(sys.executable, os.path.join(HERE, 'nn_export.py'), a.model, WEIGHTS)

    if not a.skip_build:
        step(3, 'build the ROM')
        sh('make', 'pokered.gbc')
    print(f'  {os.path.relpath(a.rom, ROOT)} sha1 {sha1(a.rom)}')

    step(4, 'differential test: ROM AIPolicyForward vs nnbrain_fixed, this model')
    out = sh(sys.executable, os.path.join(HERE, 'nn_policy_difftest.py'),
             a.cases, a.rom, a.model, capture_output=True, text=True).stdout
    print('  ' + '\n  '.join(l.strip() for l in out.splitlines()
                             if 'match' in l or 'error' in l or 'decision' in l))
    exact = argmax = None
    for line in out.splitlines():
        if 'exact score match' in line:
            exact = line.split(':')[1].strip()
        if 'argmax match' in line:
            argmax = line.split(':')[1].strip()
    if exact is None or exact.split('/')[0] != exact.split('/')[1]:
        raise SystemExit(f'ABORT: ROM arithmetic disagrees with the model ({exact})')

    step(5, 'differential test: AIPolicyStatusBits vs nn_features_lean')
    sh(sys.executable, os.path.join(HERE, 'nn_status_difftest.py'),
       stdout=subprocess.DEVNULL)
    print('  status feature semantics match')

    step(6, 'build the IPS patch')
    base = sha1(a.base)
    if base != VANILLA_SHA1:
        raise SystemExit(f'ABORT: {a.base} is not the vanilla ROM ({base})')
    sh(sys.executable, os.path.join(HERE, 'make_ips.py'), a.base, a.rom, a.patch)

    print(f'\nintegrated {os.path.basename(a.model)}')
    print(f'  {os.path.basename(a.rom):<24} {sha1(a.rom)}')
    print(f'  {os.path.basename(a.patch):<24} {os.path.getsize(a.patch):,} bytes')
    print(f'  argmax agreement {argmax}')
    print('\nRemaining check is behavioural, not arithmetic: run')
    print('  tools/nn_sleep_probe.py 30 <model>   # asleep_wasted should be ~0%')


if __name__ == '__main__':
    main()
