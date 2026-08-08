"""Differential test for AIPolicyStageFeatures against nn_features_lean.

The stage extractor is the newest ROM code and the easiest to get silently
wrong: the ROM stores the mods as attack, defence, **speed, special** while the
feature order is attack, defence, **special, speed**. Swap them and every
number still looks plausible while the policy reads the wrong column.

Drives the real routine under PyBoy over a spread of stage combinations and
compares all eight bytes against the Python encoding, (stage + 6) / 12 in Q6.
"""
import itertools
import os
import sys

import numpy as np
from pyboy import PyBoy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

ROM = os.path.join(ROOT, 'pokered.gbc')
TRAP, STUB = 0xC000, 0xC010
IN_BASE = 0xA000            # sSpriteBuffer0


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
    m[0xFFFF] = 0
    m[0xFF0F] = 0
    for i, b in enumerate([0x3E, 0xAA, 0xEA, 0x00, 0xC1, 0x18, 0xFE]):
        m[TRAP + i] = b
    return pb


def call(pb, bank, addr, emods, pmods, S):
    m, rf = pb.memory, pb.register_file
    m[0x0000] = 0x0A
    m[0x4000] = 0x00                       # SRAM on, bank 0
    for i in range(8):
        m[IN_BASE + 52 + i] = 0xEE
    for i, v in enumerate(emods):
        m[S['wEnemyMonStatMods'][1] + i] = v
    for i, v in enumerate(pmods):
        m[S['wPlayerMonStatMods'][1] + i] = v
    stub = [0xCD, addr & 0xFF, addr >> 8,
            0xC3, TRAP & 0xFF, TRAP >> 8]
    for i, b in enumerate(stub):
        m[STUB + i] = b
    m[0xC100] = 0
    m[0x2000] = bank
    m[0xFFB8] = bank
    sp = 0xDFF0
    m[sp], m[sp + 1] = TRAP & 0xFF, TRAP >> 8
    rf.SP, rf.PC = sp, STUB
    for _ in range(80):
        pb.tick(1, False)
        if m[0xC100] == 0xAA:
            return [m[IN_BASE + 52 + i] for i in range(8)]
    return None


def expected(emods, pmods):
    """Python side: (stage + 6) / 12 in Q6, feature order atk, dfn, spc, spe."""
    out = []
    for mods in (emods, pmods):
        atk, dfn, spe, spc = mods[:4]          # ROM order
        for mod in (atk, dfn, spc, spe):       # feature order
            stage = mod - 7
            out.append(int(np.clip(round((stage + 6) / 12.0 * 64), 0, 96)))
    return out


def main():
    S = syms()
    bank, addr = S['AIPolicyStageFeatures']
    pb = boot()
    cases = [
        ([7, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7]),      # all neutral
        ([13, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7]),     # +6 attack
        ([1, 7, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7]),      # -6 attack
        ([7, 1, 7, 7, 7, 7], [7, 7, 7, 7, 7, 7]),      # -6 defence
        ([7, 7, 13, 7, 7, 7], [7, 7, 7, 7, 7, 7]),     # +6 SPEED (ROM slot 3)
        ([7, 7, 7, 13, 7, 7], [7, 7, 7, 7, 7, 7]),     # +6 SPECIAL (ROM slot 4)
        ([9, 5, 10, 4, 7, 7], [3, 11, 6, 12, 7, 7]),   # mixed, both sides
    ]
    bad = 0
    print(f'AIPolicyStageFeatures at {bank:02x}:{addr:04x}')
    for emods, pmods in cases:
        got = call(pb, bank, addr, emods, pmods, S)
        want = expected(emods, pmods)
        ok = got == want
        bad += not ok
        print(f'  enemy {emods[:4]} player {pmods[:4]}')
        print(f'    rom {got}\n    py  {want}  {"ok" if ok else "MISMATCH"}')
    pb.stop(save=False)
    print(f'\n{len(cases) - bad}/{len(cases)} match')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
