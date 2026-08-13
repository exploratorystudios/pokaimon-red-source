"""Unit-test AIPolicyPickSwitch on hardware against nn_features_lean.live_bench.

`nn_policy_difftest.py` proves the ROM's forward pass matches the Python model,
but says nothing about the routine that turns its two switch logits into a party
slot. That mapping is the part most likely to be wrong and least likely to fail
loudly: a rolling window over the *living* bench is not the same as a party
index, and getting it off by one sends out the wrong Pokemon rather than
crashing.

Each case sets up an enemy party (which slots exist, which have fainted, which
is active), writes the six output scores directly, calls AIPolicyPickSwitch
under PyBoy, and compares wAIPolicySwitchTarget against what live_bench says the
window should address.

    python tools/nn_switch_difftest.py [cases] [rom]
"""
import os
import random
import sys

from pyboy import PyBoy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

CASES = int(sys.argv[1]) if len(sys.argv) > 1 else 300
ROM = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'pokered.gbc')

TRAP, STUB = 0xC000, 0xC010
PARTYMON_STRUCT_LENGTH = 44
NUM_MOVES, NOUT = 4, 6


def syms():
    out = {}
    with open(os.path.join(ROOT, 'pokered.sym')) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and ':' in p[0]:
                b, a = p[0].split(':')
                out[p[1]] = (int(b, 16), int(a, 16))
    return out


def s24(v):
    """Three little-endian bytes of a signed 24-bit value."""
    v &= 0xFFFFFF
    return v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF


def main():
    S = syms()
    bank, pick = S['AIPolicyPickSwitch']
    target = S['wAIPolicySwitchTarget'][1]
    out_addr = S['wAIPolicyOutput'][1]
    acc = S['wAIPolicyAcc'][1]
    count = S['wEnemyPartyCount'][1]
    pos = S['wEnemyMonPartyPos'][1]
    mon1hp = S['wEnemyMon1HP'][1]

    pb = PyBoy(ROM, window='null', sound_emulated=False)
    for _ in range(400):
        pb.tick(1, False)
    m, rf = pb.memory, pb.register_file
    m[0xFFFF] = 0
    m[0xFF0F] = 0
    for i, b in enumerate([0x3E, 0xAA, 0xEA, 0x00, 0xC1, 0x18, 0xFE]):
        m[TRAP + i] = b
    stub = [0xCD, pick & 0xFF, pick >> 8, 0xC3, TRAP & 0xFF, TRAP >> 8]
    for i, b in enumerate(stub):
        m[STUB + i] = b

    rng = random.Random(7)
    bad = 0
    fired = 0
    for case in range(CASES):
        n = rng.randint(1, 6)
        active = rng.randrange(n)
        hp = [0 if rng.random() < 0.35 else rng.randint(1, 200) for _ in range(n)]
        hp[active] = max(1, hp[active])          # the active one is alive
        best = rng.randint(-40000, 40000)        # winning move's score
        scores = [rng.randint(-60000, 60000) for _ in range(NOUT)]

        m[count] = n
        m[pos] = active
        for i in range(6):
            base = mon1hp + i * PARTYMON_STRUCT_LENGTH
            v = hp[i] if i < n else 0
            m[base], m[base + 1] = (v >> 8) & 0xFF, v & 0xFF
        for i in range(NOUT):
            lo, mid, hi = s24(scores[i])
            m[out_addr + 3 * i] = lo
            m[out_addr + 3 * i + 1] = mid
            m[out_addr + 3 * i + 2] = hi
        lo, mid, hi = s24(best)
        m[acc], m[acc + 1], m[acc + 2] = lo, mid, hi
        m[target] = 0xEE                          # poison, must be overwritten

        m[0x2000] = bank
        m[0xFFB8] = bank
        sp = 0xDFF0
        m[sp], m[sp + 1] = TRAP & 0xFF, TRAP >> 8
        m[0xC100] = 0
        rf.SP, rf.PC = sp, STUB
        for _ in range(60):
            pb.tick(1, False)
            if m[0xC100] == 0xAA:
                break
        else:
            print(f'case {case}: routine did not return')
            bad += 1
            continue

        # what the contract says should happen
        live_bench = [i for i in range(n) if i != active and hp[i] > 0]
        want, cur = 0, best
        for w in range(NOUT - NUM_MOVES):
            if w < len(live_bench) and scores[NUM_MOVES + w] > cur:
                want = live_bench[w] + 1
                cur = scores[NUM_MOVES + w]
        got = m[target]
        if got != want:
            bad += 1
            if bad <= 5:
                print(f'case {case}: n={n} active={active} hp={hp}')
                print(f'   scores={scores} best={best}')
                print(f'   live_bench={live_bench} want={want} got={got}')
        if want:
            fired += 1

    pb.stop(save=False)
    print(f'\n{CASES} cases, switch chosen in {fired} '
          f'({100*fired/CASES:.0f}%), mismatches {bad}')
    if bad:
        print('FAIL')
        return 1
    print('PASS: ROM switch slot mapping matches live_bench')
    return 0


if __name__ == '__main__':
    sys.exit(main())
