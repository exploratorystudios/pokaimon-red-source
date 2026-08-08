"""Differential test for AIPolicyStatusBits against nn_features_lean.status_bits.

The feature extractor has no differential test of its own, and the graded sleep
counter is a change to it, so this covers exactly the routine that changed:
drive the real AIPolicyStatusBits under PyBoy over every status byte the game
can produce, and compare the three bytes it writes against the Python feature
quantised the way nnbrain_fixed does it.
"""
import os, sys
import numpy as np
from pyboy import PyBoy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gen1_status as ST
import nn_features_lean as NF

ROM = os.path.join(ROOT, 'pokered.gbc')
TRAP, STUB, SCRATCH = 0xC000, 0xC010, 0xA100
PSN, BRN, FRZ, PAR = 3, 4, 5, 6


def syms():
    out = {}
    for line in open(os.path.join(ROOT, 'pokered.sym')):
        p = line.split()
        if len(p) >= 2 and ':' in p[0]:
            bank, addr = p[0].split(':')
            out[p[1]] = (int(bank, 16), int(addr, 16))
    return out


def boot():
    pb = PyBoy(ROM, window='null', sound_emulated=False)
    for _ in range(400):
        pb.tick(1, False)
    m = pb.memory
    m[0xFFFF] = 0; m[0xFF0F] = 0
    for i, b in enumerate([0x3E, 0xAA, 0xEA, 0x00, 0xC1, 0x18, 0xFE]):
        m[TRAP + i] = b
    return pb


def call(pb, bank, addr, status):
    m, rf = pb.memory, pb.register_file
    m[0x0000] = 0x0A; m[0x4000] = 0x00           # SRAM on, bank 0
    for i in range(3):
        m[SCRATCH + i] = 0xEE
    stub = [0x3E, status,                        # ld a, status
            0x21, SCRATCH & 0xFF, SCRATCH >> 8,  # ld hl, SCRATCH
            0xCD, addr & 0xFF, addr >> 8,        # call AIPolicyStatusBits
            0xC3, TRAP & 0xFF, TRAP >> 8]
    for i, b in enumerate(stub):
        m[STUB + i] = b
    m[0xC100] = 0
    m[0x2000] = bank; m[0xFFB8] = bank
    sp = 0xDFF0
    m[sp], m[sp + 1] = TRAP & 0xFF, TRAP >> 8
    rf.SP, rf.PC = sp, STUB
    for _ in range(60):
        pb.tick(1, False)
        if m[0xC100] == 0xAA:
            return [m[SCRATCH + i] for i in range(3)]
    return None


def expected(status_byte):
    """What nn_features_lean.status_bits produces, quantised to Q6."""
    slp = status_byte & 0b111
    if slp:
        mon = dict(status=ST.SLEEP, sleep_turns=slp)
    elif status_byte & (1 << PAR):
        mon = dict(status=ST.PARALYSIS)
    elif status_byte & (1 << BRN):
        mon = dict(status=ST.BURN)
    elif status_byte & (1 << FRZ):
        mon = dict(status=ST.FREEZE)
    elif status_byte & (1 << PSN):
        mon = dict(status=ST.POISON)
    else:
        mon = dict(status=ST.NONE)
    s = mon['status']
    slpf = mon.get('sleep_turns', 0) / 7.0 if s == ST.SLEEP else 0.0
    vals = [slpf,
            1.0 if s == ST.PARALYSIS else 0.0,
            1.0 if s in (ST.POISON, ST.BURN, ST.FREEZE) else 0.0]
    return [int(np.clip(round(v * 64), 0, 96)) for v in vals]


def main():
    s = syms()
    bank, addr = s['AIPolicyStatusBits']
    pb = boot()
    cases = list(range(8)) + [1 << PSN, 1 << BRN, 1 << FRZ, 1 << PAR]
    # gen-1 statuses are mutually exclusive, so a byte with both sleep turns
    # and a poison/burn bit is unreachable and not worth an expectation.
    bad = 0
    print(f'AIPolicyStatusBits at {bank:02x}:{addr:04x}')
    for st in cases:
        got = call(pb, bank, addr, st)
        want = expected(st)
        ok = got == want
        bad += not ok
        print(f'  status ${st:02x} (slp {st & 7}): rom {got}  python {want}  '
              f'{"ok" if ok else "MISMATCH"}')
    pb.stop(save=False)
    print(f'\n{len(cases) - bad}/{len(cases)} match')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
