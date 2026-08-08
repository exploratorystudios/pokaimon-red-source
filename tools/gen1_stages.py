"""Gen-1 stat stages, read from the ROM.

`StatModifierRatios` in engine/battle/effects.asm maps stage -6..+6 onto
numerator/denominator pairs from 0.25x to 4.00x. Stages are applied to the raw
stat and capped at MAX_STAT_VALUE.

Stat stages are the mechanic most likely to matter after status, because they
change the damage numbers themselves: one Screech doubles every subsequent hit,
so unlike a status roll the effect compounds across the whole battle. A policy
that cannot see stages will mispredict every decision after the first one lands.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_damage as G

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_STAT_VALUE = 999

# stage -6..+6 -> (numerator, denominator), straight out of StatModifierRatios
RATIOS = [(25, 100), (28, 100), (33, 100), (40, 100), (50, 100), (66, 100),
          (1, 1), (15, 10), (2, 1), (25, 10), (3, 1), (35, 10), (4, 1)]

ATTACK, DEFENSE, SPEED, SPECIAL, ACCURACY, EVASION = range(6)
STAT_NAMES = {ATTACK: 'atk', DEFENSE: 'dfn', SPEED: 'spe', SPECIAL: 'spc',
              ACCURACY: 'acc', EVASION: 'eva'}


def _parse_effects():
    vals, cur = {}, 0
    path = os.path.join(ROOT, 'constants/move_effect_constants.asm')
    for line in open(path):
        line = line.split(';')[0]
        m = re.match(r'\s*const_def\s*(\S+)?', line)
        if m:
            cur = int(m.group(1).replace('$', '0x'), 0) if m.group(1) else 0
            continue
        m = re.match(r'\s*const\s+(\w+)', line)
        if m:
            vals[m.group(1)] = cur
            cur += 1
            continue
        if re.match(r'\s*const_skip', line):
            cur += 1
    return vals


EFFECTS = _parse_effects()


def _build_map():
    """effect id -> (stat, delta, targets_self, is_side_effect)."""
    out = {}
    order = [('ATTACK', ATTACK), ('DEFENSE', DEFENSE), ('SPEED', SPEED),
             ('SPECIAL', SPECIAL), ('ACCURACY', ACCURACY), ('EVASION', EVASION)]
    for name, stat in order:
        for mag in (1, 2):
            up = EFFECTS.get(f'{name}_UP{mag}_EFFECT')
            dn = EFFECTS.get(f'{name}_DOWN{mag}_EFFECT')
            if up is not None:
                out[up] = (stat, mag, True, False)      # raises the user
            if dn is not None:
                out[dn] = (stat, -mag, False, False)    # lowers the target
        side = EFFECTS.get(f'{name}_DOWN_SIDE_EFFECT')
        if side is not None:
            out[side] = (stat, -1, False, True)
    return out


STAT_EFFECTS = _build_map()
SIDE_EFFECT_CHANCE = 85 / 256.0     # gen 1 rolls 1/3 for stat-drop side effects


def stat_effect(move):
    """(stat, delta, self, side) this move applies, or None."""
    return STAT_EFFECTS.get(move['effect'])


def apply_stage(mon, stat, delta):
    """Clamped to -6..+6. Returns True if anything actually changed."""
    stages = mon.setdefault('stages', {})
    cur = stages.get(stat, 0)
    new = max(-6, min(6, cur + delta))
    stages[stat] = new
    return new != cur


def modify(value, stage):
    num, den = RATIOS[stage + 6]
    return max(1, min(MAX_STAT_VALUE, value * num // den))


def effective(mon, key, base=None):
    """Stat after stages. `key` is one of atk/dfn/spc/spe."""
    stat = {'atk': ATTACK, 'dfn': DEFENSE, 'spc': SPECIAL, 'spe': SPEED}[key]
    raw = base if base is not None else mon[key]
    return modify(raw, mon.get('stages', {}).get(stat, 0))


def accuracy_multiplier(attacker, defender):
    """Accuracy stages on the attacker, evasion stages on the defender."""
    acc = attacker.get('stages', {}).get(ACCURACY, 0)
    eva = defender.get('stages', {}).get(EVASION, 0)
    an, ad = RATIOS[acc + 6]
    en, ed = RATIOS[-eva + 6]      # higher evasion lowers the chance to hit
    return (an / ad) * (en / ed)


def describe(mon):
    st = mon.get('stages', {})
    parts = [f'{STAT_NAMES[k]}{v:+d}' for k, v in sorted(st.items()) if v]
    return ','.join(parts) if parts else '-'
