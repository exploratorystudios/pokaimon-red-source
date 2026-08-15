"""Differential test: the ROM's AIPolicyGuardArm against the Python rule.

`nn_policy_difftest.py` covers the matmul and `nn_status_difftest.py` covers the
status bits. The dead-move guard is a third piece of hand-written assembly that
changes which move the trainer picks, and an error in it is silent - a wrong
liveness bit does not crash, it just makes the AI refuse a move it should have
taken, or take one it should have refused.

Drives the real routine under PyBoy over randomised feature buffers, then
compares the mask it writes to `wAIPolicyEnd` against the same rule evaluated in
Python: a move is live when feature 0 (expected damage), 5 (heal), 6 (status
landing chance), 7, 8 or 9 (the three stat-effect classes) is nonzero.

Cases are drawn to hit the boundaries deliberately: all-dead buffers (the mask
must come out zero so the guard disables itself), single-live-move buffers, and
buffers where only one of the six live columns is set.

    python nn_guard_difftest.py [n_cases] [rom]
"""
import os
import random
import sys

from pyboy import PyBoy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import nn_contract as C

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ROM = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'pokered.gbc')

TRAP, STUB = 0xC000, 0xC010
SRAM_IN = 0xA000              # sSpriteBuffer0
NMOVES, PER_MOVE = 4, 10
LIVE_COLS = (0, 5, 6, 7, 8, 9)


def syms():
    out = {}
    with open(os.path.join(ROOT, 'pokered.sym')) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and ':' in parts[0]:
                bank, addr = parts[0].split(':')
                out[parts[1]] = (int(bank, 16), int(addr, 16))
    return out


def boot(rom, fn):
    pb = PyBoy(rom, window='null', sound_emulated=False)
    for _ in range(400):
        pb.tick(1, False)
    m = pb.memory
    m[0xFFFF] = 0
    m[0xFF0F] = 0
    for i, b in enumerate([0x3E, 0xAA, 0xEA, 0x00, 0xC1, 0x18, 0xFE]):
        m[TRAP + i] = b
    stub = [0xCD, fn & 0xFF, fn >> 8]
    stub += [0xC3, TRAP & 0xFF, TRAP >> 8]
    for i, b in enumerate(stub):
        m[STUB + i] = b
    return pb


def expected_mask(buf):
    """The Python statement of the same rule."""
    mask = 0
    for i in range(NMOVES):
        base = i * PER_MOVE
        if any(buf[base + c] for c in LIVE_COLS):
            mask |= 1 << i
    return mask


def make_case(rng, kind):
    buf = [0] * (NMOVES * PER_MOVE)
    if kind == 'all_dead':
        # only the columns that do NOT confer life may be set
        for i in range(NMOVES):
            for c in (1, 2, 3, 4):
                buf[i * PER_MOVE + c] = rng.randint(0, 64)
        return buf
    if kind == 'one_column':
        # exactly one live column on exactly one move
        i = rng.randrange(NMOVES)
        buf[i * PER_MOVE + rng.choice(LIVE_COLS)] = rng.randint(1, 64)
        return buf
    for i in range(NMOVES):
        for c in range(PER_MOVE):
            if rng.random() < 0.4:
                buf[i * PER_MOVE + c] = rng.randint(0, 64)
    return buf


def main():
    s = syms()
    if 'AIPolicyGuardArm' not in s:
        raise SystemExit('AIPolicyGuardArm not in pokered.sym - rebuild the ROM')
    bank, addr = s['AIPolicyGuardArm']
    end_bank, end_addr = s['wAIPolicyEnd']

    pb = boot(ROM, addr)
    m, rf = pb.memory, pb.register_file
    rng = random.Random(20260815)
    kinds = ['random'] * (N - 2 * (N // 4)) + ['all_dead'] * (N // 4) \
        + ['one_column'] * (N // 4)
    rng.shuffle(kinds)

    bad = 0
    checked = 0
    for kind in kinds:
        buf = make_case(rng, kind)
        m[0x0000] = 0x0A
        m[0x4000] = 0x00
        for i, v in enumerate(buf):
            m[SRAM_IN + i] = v
        m[0xC100] = 0
        m[0x2000] = bank
        m[0xFFB8] = bank
        sp = 0xDFF0
        m[sp], m[sp + 1] = TRAP & 0xFF, TRAP >> 8
        rf.SP, rf.PC = sp, STUB
        for _ in range(600):
            pb.tick(1, False)
            if m[0xC100] == 0xAA:
                break
        else:
            raise SystemExit('routine did not return')
        got = m[end_addr]
        want = expected_mask(buf)
        checked += 1
        if got != want:
            bad += 1
            if bad <= 5:
                print(f'  {kind}: ROM mask {got:04b} != python {want:04b}')
    pb.stop(save=False)
    print(f'{checked - bad}/{checked} exact'
          + ('' if bad else '  (guard matches the Python rule)'))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
