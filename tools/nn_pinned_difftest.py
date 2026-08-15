"""Differential test: AIPolicyEffectPinned against the Python pin predicate.

The rom60_v3 change makes a stat-effect column read zero once its stage is
pinned, so the columns describe what a move would *accomplish* rather than what
it does in the abstract. That is two implementations of one predicate - one in
`nn_features_lean.extract`, one in hand-written assembly - and a disagreement is
silent: the AI simply keeps or drops a move it should not have, and the only
symptom is a battle that does not end.

The assembly derives the stat index arithmetically (the effect constants run
attack, defence, speed, special, accuracy, evasion, matching the stat-mod byte
order), which is compact and exactly the sort of thing that is wrong by one for
a single stat and right for the other five. So every effect in all four ranges
is driven against every stage value on both sides.

    python nn_pinned_difftest.py [rom]
"""
import os
import sys

from pyboy import PyBoy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gen1_battle as BT
import gen1_stages as SG

ROM = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'pokered.gbc')
TRAP, STUB, RESULT = 0xC000, 0xC010, 0xC101

E = SG.EFFECTS
# (first effect of the range, targets_self, sign)
RANGES = [
    (E['ATTACK_UP1_EFFECT'], True, +1),
    (E['ATTACK_UP2_EFFECT'], True, +1),
    (E['ATTACK_DOWN1_EFFECT'], False, -1),
    (E['ATTACK_DOWN2_EFFECT'], False, -1),
]
STAT_ORDER = [SG.ATTACK, SG.DEFENSE, SG.SPEED, SG.SPECIAL, SG.ACCURACY,
              SG.EVASION]


def syms():
    out = {}
    with open(os.path.join(ROOT, 'pokered.sym')) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and ':' in p[0]:
                bank, addr = p[0].split(':')
                out[p[1]] = (int(bank, 16), int(addr, 16))
    return out


def boot(fn):
    pb = PyBoy(ROM, window='null', sound_emulated=False)
    for _ in range(400):
        pb.tick(1, False)
    m = pb.memory
    m[0xFFFF] = 0
    m[0xFF0F] = 0
    for i, b in enumerate([0x3E, 0xAA, 0xEA, 0x00, 0xC1, 0x18, 0xFE]):
        m[TRAP + i] = b
    # call the routine, then turn the carry flag into a byte we can read back
    stub = [0xCD, fn & 0xFF, fn >> 8,
            0x3E, 0x00,                      # ld a, 0
            0x8F,                            # adc a, a  -> a = carry
            0xEA, RESULT & 0xFF, RESULT >> 8,
            0xC3, TRAP & 0xFF, TRAP >> 8]
    for i, b in enumerate(stub):
        m[STUB + i] = b
    return pb


def main():
    s = syms()
    if 'AIPolicyEffectPinned' not in s:
        raise SystemExit('AIPolicyEffectPinned missing - rebuild the ROM')
    bank, addr = s['AIPolicyEffectPinned']
    eff_addr = s['wEnemyMoveEffect'][1]
    emods = s['wEnemyMonStatMods'][1]
    pmods = s['wPlayerMonStatMods'][1]

    pb = boot(addr)
    m, rf = pb.memory, pb.register_file
    checked = bad = 0

    for base, on_self, sign in RANGES:
        for idx in range(6):                 # the six stats, in ROM order
            for stage in (-6, -3, 0, 3, 6):
                effect = base + idx
                # neutral everywhere, then the stat under test on the right side
                for j in range(6):
                    m[emods + j] = 7
                    m[pmods + j] = 7
                tgt = emods if on_self else pmods
                m[tgt + idx] = stage + 7

                m[eff_addr] = effect
                m[0xC100] = 0
                m[RESULT] = 0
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
                got = m[RESULT] == 1

                want = (stage >= 6) if sign > 0 else (stage <= -6)
                checked += 1
                if got != want:
                    bad += 1
                    if bad <= 6:
                        print(f'  effect ${effect:02X} stat {STAT_ORDER[idx]} '
                              f'stage {stage:+d}: rom={got} python={want}')

    # a damaging move with no stat effect must never report pinned
    for effect in (0x00, 0x20):
        m[eff_addr] = effect
        m[0xC100] = 0
        m[RESULT] = 0
        m[0x2000] = bank
        m[0xFFB8] = bank
        sp = 0xDFF0
        m[sp], m[sp + 1] = TRAP & 0xFF, TRAP >> 8
        rf.SP, rf.PC = sp, STUB
        for _ in range(600):
            pb.tick(1, False)
            if m[0xC100] == 0xAA:
                break
        checked += 1
        if m[RESULT] == 1:
            bad += 1
            print(f'  non-stat effect ${effect:02X} reported pinned')

    pb.stop(save=False)
    print(f'{checked - bad}/{checked} exact'
          + ('' if bad else '  (ROM pin predicate matches Python)'))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
