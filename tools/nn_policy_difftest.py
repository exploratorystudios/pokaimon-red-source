"""Differential test: the ROM's AIPolicyForward against the Python model.

Drives the real routine under PyBoy by writing an input vector into the SRAM
scratch buffer, hijacking PC to call it, and reading back the six scores. Those
are compared against tools/nnbrain_fixed.py, which mirrors the same arithmetic.

Two things are checked, and they are not the same thing:
  - exact score agreement, which catches arithmetic bugs
  - argmax agreement, which is what actually changes the AI's play

Also measures cost, by calling the routine a fixed number of times and dividing,
since a single call is shorter than the frame granularity PyBoy reports.

Usage: python nn_policy_difftest.py [n_cases] [rom]
"""
import os
import sys

import numpy as np
from pyboy import PyBoy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from nnbrain_fixed import NNBrainFixed, INPUT_Q, IN_CLAMP

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
ROM = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'pokered.gbc')
MODEL = (sys.argv[3] if len(sys.argv) > 3 else
         os.path.join(ROOT, 'models/nn52_ko.npz'))

POLICY_BANK = None
TRAP, STUB = 0xC000, 0xC010
SRAM_IN = 0xA000              # sSpriteBuffer0
OUT = None                    # resolved from pokered.sym
import nn_contract as _C
NFEAT, NOUT = _C.NFEAT, _C.NOUT


def syms():
    out = {}
    with open(os.path.join(ROOT, 'pokered.sym')) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and ':' in parts[0]:
                bank, addr = parts[0].split(':')
                out[parts[1]] = (int(bank, 16), int(addr, 16))
    return out


def boot(rom, fwd, reps):
    pb = PyBoy(rom, window='null', sound_emulated=False)
    for _ in range(400):
        pb.tick(1, False)
    m = pb.memory
    m[0xFFFF] = 0
    m[0xFF0F] = 0
    # trap: mark completion, then spin
    for i, b in enumerate([0x3E, 0xAA, 0xEA, 0x00, 0xC1, 0x18, 0xFE]):
        m[TRAP + i] = b
    # stub: call the policy `reps` times so the cost is measurable above the
    # frame granularity, then jump to the trap
    stub = [0x06, reps]                                   # ld b, reps
    stub += [0xC5, 0xCD, fwd & 0xFF, fwd >> 8, 0xC1]      # push bc/call/pop bc
    stub += [0x05, 0x20, 0xF8]                            # dec b / jr nz, push bc
    stub += [0xC3, TRAP & 0xFF, TRAP >> 8]
    for i, b in enumerate(stub):
        m[STUB + i] = b
    return pb


def sram_on(m):
    m[0x0000] = 0x0A          # RAMG enable
    m[0x4000] = 0x00          # bank 0


def run(pb, x, fwd, reps, policy_bank, out_addr, budget=600):
    m, rf = pb.memory, pb.register_file
    sram_on(m)
    for i in range(NFEAT):
        m[SRAM_IN + i] = int(x[i])
    m[0xC100] = 0
    m[0x2000] = policy_bank
    m[0xFFB8] = policy_bank
    sp = 0xDFF0
    m[sp], m[sp + 1] = TRAP & 0xFF, TRAP >> 8
    rf.SP, rf.PC = sp, STUB
    frames = 0
    for _ in range(budget):
        pb.tick(1, False)
        frames += 1
        if m[0xC100] == 0xAA:
            break
    else:
        return None, frames
    scores = []
    for j in range(NOUT):
        b0, b1, b2 = m[out_addr + 3 * j], m[out_addr + 3 * j + 1], m[out_addr + 3 * j + 2]
        v = b0 | (b1 << 8) | (b2 << 16)
        if v & 0x800000:
            v -= 1 << 24
        scores.append(v)
    return scores, frames


def main():
    s = syms()
    policy_bank, fwd = s['AIPolicyForward']
    out_addr = s['wAIPolicyOutput'][1]
    brain = NNBrainFixed(MODEL)
    ds = (sys.argv[4] if len(sys.argv) > 4 else
          os.path.join(ROOT, 'models/nn60_bench.npz'))
    d = np.load(ds)
    X = d['X']
    rng = np.random.default_rng(4242)
    idx = rng.choice(len(X), size=N, replace=False)

    print(f'ROM {ROM}\n  AIPolicyForward at {policy_bank:02x}:{fwd:04x}, {N} cases')

    pb = boot(ROM, fwd, reps=1)
    exact = argmax_ok = 0
    worst = 0
    fails = []
    for k, i in enumerate(idx):
        xq = np.clip(np.round(X[i] * (1 << INPUT_Q)), 0, IN_CLAMP).astype(int)
        want = brain.scores(X[i])
        got, _ = run(pb, xq, fwd, 1, policy_bank, out_addr)
        if got is None:
            fails.append((i, 'timeout'))
            continue
        diff = max(abs(int(a) - int(b)) for a, b in zip(got, want))
        worst = max(worst, diff)
        if diff == 0:
            exact += 1
        elif len(fails) < 3:
            fails.append((i, f'want {list(map(int, want))} got {got}'))
        if int(np.argmax(got)) == int(np.argmax(want)):
            argmax_ok += 1
    pb.stop(save=False)

    print(f'\n  exact score match : {exact}/{N}')
    print(f'  argmax match      : {argmax_ok}/{N}')
    print(f'  worst score error : {worst}')
    for i, why in fails[:3]:
        print(f'    case {i}: {why}')

    # cost, measured by difference so the harness overhead cancels
    print('\n  measuring cost...')
    timings = {}
    for reps in (1, 9):
        pb = boot(ROM, fwd, reps=reps)
        xq = np.clip(np.round(X[idx[0]] * 64), 0, IN_CLAMP).astype(int)
        _, fr = run(pb, xq, fwd, reps, policy_bank, out_addr, budget=4000)
        timings[reps] = fr
        pb.stop(save=False)
    per = (timings[9] - timings[1]) / 8.0
    print(f'  {timings[1]} frames for 1 call, {timings[9]} for 9')
    print(f'  -> {per:.2f} frames per decision '
          f'({per * 1000 / 59.7:.0f} ms, {per * 70224:,.0f} cycles)')
    print(f'  -> {per * 70224 / 2320:,.0f} cycles per multiply-accumulate')
    return 0 if exact == N else 1


if __name__ == '__main__':
    sys.exit(main())
