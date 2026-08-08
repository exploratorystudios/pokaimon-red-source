"""Host-side reimplementation of Pokemon Red's damage calculation.

Mirrors engine/battle/core.asm:
  GetDamageVarsForEnemyAttack -> CalculateDamage -> AdjustDamageForMoveType

for the enemy's turn (hWhoseTurn = 1). Written to reproduce the ROM's integer
behaviour exactly, including the places where it truncates to 8/16/24 bits, so
it can be used as a fast oracle for search and training.

Verified against the ROM by tools/gen1_damage_difftest.py.
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SPECIAL_TYPE_THRESHOLD = 0x14   # types >= SPECIAL are special attacks
MIN_NEUTRAL_DAMAGE = 2
MAX_NEUTRAL_DAMAGE = 999
DAMAGE_CAP = MAX_NEUTRAL_DAMAGE - MIN_NEUTRAL_DAMAGE   # 997

EXPLODE_EFFECT = 0x07
TWO_TO_FIVE_ATTACKS_EFFECT = 0x1D
EFFECT_1E = 0x1E
OHKO_EFFECT = 0x26

EFFECTIVENESS = {'SUPER_EFFECTIVE': 20, 'MORE_EFFECTIVE': 15, 'EFFECTIVE': 10,
                 'NOT_VERY_EFFECTIVE': 5, 'NO_EFFECT': 0}


def _parse_consts(path):
    vals, cur = {}, 0
    for line in open(path):
        line = line.split(';')[0]
        m = re.match(r'\s*const_def\s*(\S+)?', line)
        if m:
            cur = int(m.group(1).replace('$', '0x'), 0) if m.group(1) else 0
            continue
        m = re.match(r'\s*const_next\s+(\S+)', line)
        if m:
            cur = int(m.group(1).replace('$', '0x'), 0)
            continue
        m = re.match(r'\s*(?:const|trainer_const)\s+(\w+)', line)
        if m:
            vals[m.group(1)] = cur
            cur += 1
            continue
        if re.match(r'\s*const_skip', line):
            cur += 1
    return vals


TYPES = _parse_consts(os.path.join(ROOT, 'constants/type_constants.asm'))
MOVES = _parse_consts(os.path.join(ROOT, 'constants/move_constants.asm'))


def _load_type_chart():
    chart = []
    path = os.path.join(ROOT, 'data/types/type_matchups.asm')
    for line in open(path):
        m = re.match(r'\s*db\s+(\w+),\s*(\w+),\s*(\w+)', line)
        if m and m.group(3) in EFFECTIVENESS:
            chart.append((TYPES[m.group(1)], TYPES[m.group(2)],
                          EFFECTIVENESS[m.group(3)]))
    return chart


TYPE_CHART = _load_type_chart()


def load_move_table(rom_path):
    """Read the Moves table from a built ROM (bank $0E, 6 bytes each).

    Falls back to tools/move_table.json if the ROM is absent, so the host-side
    tooling can run anywhere without shipping a game image - the table is 990
    bytes of move stats, which is all the simulator actually needs from it.
    """
    if not os.path.exists(rom_path):
        import json
        alt = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           'move_table.json')
        with open(alt) as f:
            raw = json.load(f)
        return {int(k): v for k, v in raw.items()}
    data = open(rom_path, 'rb').read()
    base = 0x0E * 0x4000
    table = {}
    for move_id in range(1, 166):
        off = base + (move_id - 1) * 6
        anim, effect, power, mtype, acc, pp = data[off:off + 6]
        table[move_id] = dict(num=anim, effect=effect, power=power,
                              type=mtype, acc=acc, pp=pp)
    return table


def _get_damage_vars(atk_stat, def_stat, level, power, move_type, crit,
                     reflect, light_screen):
    """GetDamageVarsForEnemyAttack. Returns (attack, defense, power, level) bytes."""
    if move_type >= SPECIAL_TYPE_THRESHOLD:
        defense = def_stat
        if light_screen:
            defense = (defense * 2) & 0xFFFF   # not capped at MAX_STAT_VALUE
        attack = atk_stat
    else:
        defense = def_stat
        if reflect:
            defense = (defense * 2) & 0xFFFF
        attack = atk_stat

    # if either stat needs more than 8 bits, both are divided by 4
    if (attack >> 8) or (defense >> 8):
        defense = (defense & 0xFFFF) >> 2
        attack = (attack & 0xFFFF) >> 2
        if (attack & 0xFFFF) == 0:
            attack = 1                       # bumped up to 1, low byte only
    b = attack & 0xFF                        # only the low byte survives
    c = defense & 0xFF
    e = (level * 2) & 0xFF if crit else level
    return b, c, power, e


def _calculate_damage(attack, defense, power, level, effect, damage_in=0):
    """CalculateDamage. Returns the running damage value."""
    if effect == EXPLODE_EFFECT:
        defense >>= 1
        if defense == 0:
            defense = 1
    if effect not in (TWO_TO_FIVE_ATTACKS_EFFECT, EFFECT_1E):
        if effect == OHKO_EFFECT:
            raise ValueError('OHKO moves jump into move-effect code; handle separately')
        if power == 0:
            return damage_in

    if defense == 0:
        raise ZeroDivisionError('defense scaled to 0 - the ROM freezes here')

    # dividend = level * 2, as a 32-bit big-endian value
    dividend = (level * 2) & 0x1FF
    quotient = dividend // 5
    # "Add 2" is two INC [HL] on the low byte only: it wraps without carrying
    quotient = (quotient & ~0xFF) | ((quotient + 2) & 0xFF)

    # multiplicand is only the low 3 bytes each time (hMultiplicand = hProduct+1)
    product = (quotient & 0xFFFFFF) * power
    product = (product & 0xFFFFFF) * attack
    product &= 0xFFFFFFFF

    quotient = product // defense
    quotient //= 50

    quotient += damage_in          # wDamage is 0 on a fresh calculation
    damage = DAMAGE_CAP if quotient > DAMAGE_CAP else quotient
    return (damage + MIN_NEUTRAL_DAMAGE) & 0xFFFF


def _adjust_for_move_type(damage, move_type, attacker_types, defender_types):
    """AdjustDamageForMoveType. Returns (damage, missed, effectiveness_byte)."""
    missed = 0
    mult_byte = 0
    if move_type in attacker_types:
        damage = (damage + (damage >> 1)) & 0xFFFF     # floor(1.5x) STAB
        mult_byte |= 0x80

    for atk_t, def_t, mult in TYPE_CHART:
        if atk_t != move_type:
            continue
        # each table entry applies at most once, so single-typed mons
        # are not counted twice
        if def_t == defender_types[0] or def_t == defender_types[1]:
            mult_byte = (mult_byte & 0x80) | mult
            damage = ((damage & 0xFFFFFF) * mult) // 10
            damage &= 0xFFFF
            if damage == 0:
                missed = 1
    return damage, missed, mult_byte


SPECIAL_DAMAGE_EFFECT = 0x29
TWO_TO_FIVE_ATTACKS = 0x1D
CHARGE_EFFECT = 0x27
FLY_EFFECT = 0x2B
SONICBOOM_DAMAGE = 20
DRAGON_RAGE_DAMAGE = 40


def type_multiplier(move_type, defender_types):
    """Product of the type chart entries, scaled by 10 (10 = neutral)."""
    eff = 10
    for atk_t, def_t, mult in TYPE_CHART:
        if atk_t != move_type:
            continue
        if def_t == defender_types[0] or def_t == defender_types[1]:
            eff = (eff * mult) // 10
    return eff


def ai_damage_estimate(move, level, atk_stat, spc_stat, def_stat, target_spc,
                       attacker_types, defender_types, **kw):
    """Damage estimate for search and AI use.

    enemy_move_damage() faithfully reproduces CalculateDamage, but that routine
    does not produce the real number for fixed-damage moves: Seismic Toss and
    friends have 1 base power and their true damage is applied later by the move
    effect handler. This mirrors what the ROM's own AIPredictMoveDamage does -
    fixed damage substituted, multi-hit counted as three hits, two-turn moves
    halved - so the search sees damage the game will actually deal.
    """
    effect = move['effect']
    if effect == OHKO_EFFECT:
        return 0
    if effect == SPECIAL_DAMAGE_EFFECT:
        if type_multiplier(move['type'], defender_types) == 0:
            return 0                      # immunity still applies (Night Shade vs Normal)
        if move['num'] == MOVES.get('SONICBOOM'):
            return SONICBOOM_DAMAGE
        if move['num'] == MOVES.get('DRAGON_RAGE'):
            return DRAGON_RAGE_DAMAGE
        return level                      # Seismic Toss, Night Shade, Psywave
    r = enemy_move_damage(move, level, atk_stat, spc_stat, def_stat, target_spc,
                          attacker_types, defender_types, **kw)
    dmg = r['damage']
    if effect == TWO_TO_FIVE_ATTACKS:
        dmg *= 3                          # three hits on average
    elif effect in (CHARGE_EFFECT, FLY_EFFECT):
        dmg //= 2                         # spread over a charging turn
    return dmg


MIN_ROLL, MAX_ROLL = 217, 255


def damage_rolls(base, effect):
    """Every damage value the roll can produce, from RandomizeDamage.

    Damage is multiplied by R/255 for R uniform on [217, 255] - but only when it
    is at least 2, and fixed-damage moves never reach the routine at all.
    """
    if base <= 1 or effect == SPECIAL_DAMAGE_EFFECT:
        return [base]
    return [(base * r) // 255 for r in range(MIN_ROLL, MAX_ROLL + 1)]


def damage_outcomes(move, level, atk_stat, spc_stat, def_stat, target_spc,
                    attacker_types, defender_types, buckets=3,
                    model_accuracy=True, **kw):
    """Probability distribution over damage: [(probability, damage), ...].

    The roll is bucketed into `buckets` groups so the state graph stays finite;
    a miss contributes a zero-damage outcome with probability 1 - acc/256 (gen 1
    checks `random < accuracy` on a byte, so even 255 accuracy misses 1/256).
    """
    base = ai_damage_estimate(move, level, atk_stat, spc_stat, def_stat,
                              target_spc, attacker_types, defender_types, **kw)
    hit_p = min(1.0, move['acc'] / 256.0) if model_accuracy else 1.0
    outs = []
    if hit_p < 1.0:
        outs.append((1.0 - hit_p, 0))
    rolls = damage_rolls(base, move['effect'])
    if len(rolls) <= 1 or buckets <= 1:
        outs.append((hit_p, base if len(rolls) <= 1 else rolls[len(rolls) // 2]))
        return outs
    n = len(rolls)
    k = min(buckets, n)
    for i in range(k):
        lo, hi = (i * n) // k, ((i + 1) * n) // k
        group = rolls[lo:hi]
        if not group:
            continue
        outs.append((hit_p * len(group) / n,
                     int(round(sum(group) / len(group)))))
    return outs


def enemy_move_damage(move, level, atk_stat, spc_stat, def_stat, target_spc,
                      attacker_types, defender_types, crit=False,
                      reflect=False, light_screen=False):
    """Full chain for an enemy attack. `move` is a dict from load_move_table."""
    power, mtype, effect = move['power'], move['type'], move['effect']
    if effect == OHKO_EFFECT:
        return dict(damage=0, missed=0, multipliers=0, ohko=True)

    special = mtype >= SPECIAL_TYPE_THRESHOLD
    atk = spc_stat if special else atk_stat
    dfn = target_spc if special else def_stat

    if power == 0 and effect not in (TWO_TO_FIVE_ATTACKS_EFFECT, EFFECT_1E):
        return dict(damage=0, missed=0, multipliers=0, ohko=False)

    b, c, d, e = _get_damage_vars(atk, dfn, level, power, mtype, crit,
                                  reflect, light_screen)
    dmg = _calculate_damage(b, c, d, e, effect)
    dmg, missed, mult = _adjust_for_move_type(dmg, mtype, attacker_types,
                                              defender_types)
    return dict(damage=dmg, missed=missed, multipliers=mult, ohko=False)
