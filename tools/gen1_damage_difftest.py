"""Differential test: host-side damage model vs the real ROM.

Generates randomised battle states, runs each through the ROM's actual
GetDamageVarsForEnemyAttack -> CalculateDamage -> AdjustDamageForMoveType chain
under PyBoy, runs the same state through tools/gen1_damage.py, and compares
wDamage byte-for-byte.

Usage: python gen1_damage_difftest.py [n_cases] [rom_path]
"""
import logging, os, random, sys
logging.disable(logging.WARNING)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

import gen1_damage as G
from pyboy import PyBoy

ROM = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'pokered.gbc')
N = int(sys.argv[1]) if len(sys.argv) > 1 else 400

DMG_BANK = 0x0F
GET_VARS, CALC_DMG, ADJUST = 0x5e75, 0x5f65, 0x63a5
TRAP, MARK, STUB = 0xC000, 0xC100, 0xC010

# Resolved from pokered.sym by name, never hardcoded. These addresses were
# literals until the learned policy added 22 bytes of WRAM ahead of them and
# silently shifted every one - the harness then wrote its inputs into unrelated
# variables and the ROM returned damage 0 for every case, which reads as "the
# host model is wrong" rather than "the harness is aimed at the wrong bytes".
# That is lesson 1 in AI_IMPROVEMENT_NOTES section 6, recurring.
_WRAM_NAMES = dict(
    EType1='wEnemyMonType1', EType2='wEnemyMonType2', ELevel='wEnemyMonLevel',
    EAtk='wEnemyMonAttack', ESpc='wEnemyMonSpecial',
    PType1='wBattleMonType1', PType2='wBattleMonType2',
    PDef='wBattleMonDefense', PSpc='wBattleMonSpecial',
    DmgMult='wDamageMultipliers', Crit='wCriticalHitOrOHKO',
    MoveMissed='wMoveMissed', PBS3='wPlayerBattleStatus3',
    Damage='wDamage', EMoveNum='wEnemyMoveNum')


def _wram_symbols():
    out = {}
    path = os.path.join(ROOT, 'pokered.sym')
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and ':' in parts[0]:
                bank, addr = parts[0].split(':')
                out[parts[1]] = int(addr, 16)
    missing = [n for n in _WRAM_NAMES.values() if n not in out]
    if missing:
        raise SystemExit(f'pokered.sym is missing {missing}; rebuild the ROM')
    return {k: out[v] for k, v in _WRAM_NAMES.items()}


W = _wram_symbols()

HAS_LIGHT_SCREEN_UP, HAS_REFLECT_UP = 1, 2


def boot(rom):
    pb = PyBoy(rom, window='null', sound_emulated=False)
    for _ in range(400):
        pb.tick(1, False)
    m = pb.memory
    m[0xFFFF] = 0; m[0xFF0F] = 0
    for i, b in enumerate([0x3E, 0xAA, 0xEA, MARK & 0xFF, MARK >> 8, 0x18, 0xFE]):
        m[TRAP + i] = b
    for i, b in enumerate([0xCD, GET_VARS & 0xFF, GET_VARS >> 8,
                           0xCD, CALC_DMG & 0xFF, CALC_DMG >> 8,
                           0xCD, ADJUST & 0xFF, ADJUST >> 8,
                           0xC3, TRAP & 0xFF, TRAP >> 8]):
        m[STUB + i] = b
    return pb


def w16(m, a, v):
    m[a], m[a + 1] = (v >> 8) & 0xFF, v & 0xFF


def run_rom(pb, case, move_rec):
    m, rf = pb.memory, pb.register_file
    for i, b in enumerate([move_rec['num'], move_rec['effect'], move_rec['power'],
                           move_rec['type'], move_rec['acc'], move_rec['pp']]):
        m[W['EMoveNum'] + i] = b
    m[W['ELevel']] = case['level']
    m[W['EType1']], m[W['EType2']] = case['atk_types']
    m[W['PType1']], m[W['PType2']] = case['def_types']
    w16(m, W['EAtk'], case['atk']); w16(m, W['ESpc'], case['spc'])
    w16(m, W['PDef'], case['dfn']); w16(m, W['PSpc'], case['tspc'])
    m[0xFFF3] = 1              # hWhoseTurn: the enemy is the attacker
    for i in range(6):         # clear wPlayerMove* so a stale effect cannot leak in
        m[0xcfd2 + i] = 0
    m[W['Crit']] = 0
    m[W['MoveMissed']] = 0
    m[W['DmgMult']] = 0
    w16(m, W['Damage'], 0)
    m[W['PBS3']] = ((1 << HAS_REFLECT_UP) if case['reflect'] else 0) | \
                   ((1 << HAS_LIGHT_SCREEN_UP) if case['light_screen'] else 0)
    m[MARK] = 0
    m[0x2000] = DMG_BANK; m[0xFFB8] = DMG_BANK
    sp = 0xDFF0; m[sp] = TRAP & 0xFF; m[sp + 1] = TRAP >> 8
    rf.SP, rf.PC = sp, STUB
    for _ in range(40):
        pb.tick(1, False)
        if m[MARK] == 0xAA:
            break
    else:
        return None
    return dict(damage=(m[W['Damage']] << 8) | m[W['Damage'] + 1],
                missed=m[W['MoveMissed']], multipliers=m[W['DmgMult']])


def main():
    rng = random.Random(12345)
    moves = G.load_move_table(ROM)
    # only moves that actually go through the damage chain
    usable = [i for i, mv in moves.items()
              if mv['power'] > 0 and mv['effect'] != G.OHKO_EFFECT
              and mv['type'] in set(G.TYPES.values())]
    all_types = sorted({t for t in G.TYPES.values() if t < 0x1A})

    pb = boot(ROM)
    mismatches, checked, skipped = [], 0, 0
    for _ in range(N):
        mid = rng.choice(usable)

        def stat():
            r = rng.random()
            if r < 0.55:
                return rng.randint(1, 255)      # fits in a byte, no scaling
            if r < 0.85:
                return rng.randint(256, 1023)   # forces the /4 scaling path
            return rng.randint(1024, 4000)      # scaled value still wraps 8 bits
        case = dict(
            level=rng.choice([1, 2, 3, rng.randint(2, 100), 99, 100]),
            atk=stat(), spc=stat(), dfn=stat(), tspc=stat(),
            atk_types=(rng.choice(all_types), rng.choice(all_types)),
            def_types=(rng.choice(all_types), rng.choice(all_types)),
            reflect=rng.random() < 0.2, light_screen=rng.random() < 0.2,
        )
        mv = moves[mid]
        try:
            host = G.enemy_move_damage(
                mv, case['level'], case['atk'], case['spc'], case['dfn'],
                case['tspc'], case['atk_types'], case['def_types'],
                crit=False, reflect=case['reflect'],
                light_screen=case['light_screen'])
        except ZeroDivisionError:
            skipped += 1      # the ROM would freeze; not a valid comparison
            continue
        rom = run_rom(pb, case, mv)
        if rom is None:
            mismatches.append((case, mid, 'ROM DID NOT RETURN', None))
            continue
        checked += 1
        if (rom['damage'] != host['damage'] or rom['missed'] != host['missed']
                or rom['multipliers'] != host['multipliers']):
            mismatches.append((case, mid, rom, host))
    pb.stop(save=False)

    print(f'checked {checked} cases ({skipped} skipped as ROM-freeze states)')
    if not mismatches:
        print('ALL MATCH - host model agrees with the ROM')
        return 0
    print(f'{len(mismatches)} MISMATCHES; first few:')
    for case, mid, rom, host in mismatches[:8]:
        name = {v: k for k, v in G.MOVES.items()}.get(mid, mid)
        print(f'  move={name} lvl={case["level"]} atk={case["atk"]} spc={case["spc"]} '
              f'def={case["dfn"]} tspc={case["tspc"]}')
        print(f'    atk_types={case["atk_types"]} def_types={case["def_types"]} '
              f'refl={case["reflect"]} ls={case["light_screen"]}')
        print(f'    ROM ={rom}')
        print(f'    host={host}')
    return 1


if __name__ == '__main__':
    sys.exit(main())
