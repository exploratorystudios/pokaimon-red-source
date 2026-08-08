"""Gen-1 status conditions, faithful to the ROM.

Read out of engine/battle/effects.asm, move_effects/paralyze.asm and core.asm:

  sleep      counter of 1-7 turns (BattleRandom & 7, rerolled on 0); the target
             cannot act at all while it lasts
  paralysis  25% chance to lose the turn, and Speed is quartered
  burn       Attack is halved, 1/16 max HP per turn
  poison     1/16 max HP per turn
  freeze     cannot act; in gen 1 there is effectively no natural thaw

Landing rules, all of which matter:
  - nothing lands on a target that already has any status
  - secondary effects fail when the move's type matches either of the target's
    types (Body Slam cannot paralyse a Normal-type, Ice Beam cannot freeze an
    Ice-type) - FreezeBurnParalyzeEffect returns early on a type match
  - Thunder Wave specifically fails against Ground-types
  - side effects land 10% of the time, or 30% for the "extra effective" variants
  - primary status moves roll accuracy normally
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_damage as G

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# status ids used by the host model (the ROM packs these into one byte)
NONE, SLEEP, POISON, BURN, FREEZE, PARALYSIS = range(6)
NAMES = {NONE: '-', SLEEP: 'SLP', POISON: 'PSN', BURN: 'BRN',
         FREEZE: 'FRZ', PARALYSIS: 'PAR'}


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
E = EFFECTS.get

# primary status moves: land on an accuracy roll
PRIMARY = {E('EFFECT_01'): SLEEP, E('SLEEP_EFFECT'): SLEEP,
           E('POISON_EFFECT'): POISON, E('PARALYZE_EFFECT'): PARALYSIS}
# secondary effects: 10% normally, 30% for the "2" variants
SIDE_10 = {E('POISON_SIDE_EFFECT1'): POISON, E('BURN_SIDE_EFFECT1'): BURN,
           E('FREEZE_SIDE_EFFECT1'): FREEZE, E('PARALYZE_SIDE_EFFECT1'): PARALYSIS}
SIDE_30 = {E('POISON_SIDE_EFFECT2'): POISON, E('BURN_SIDE_EFFECT2'): BURN,
           E('FREEZE_SIDE_EFFECT2'): FREEZE, E('PARALYZE_SIDE_EFFECT2'): PARALYSIS}

ELECTRIC = G.TYPES['ELECTRIC']
GROUND = G.TYPES['GROUND']
POISON_TYPE = G.TYPES['POISON']


def status_from_move(move):
    """(status, probability, is_primary) this move can inflict, or None."""
    eff = move['effect']
    if eff in PRIMARY:
        return PRIMARY[eff], min(1.0, move['acc'] / 256.0), True
    if eff in SIDE_10:
        return SIDE_10[eff], 26 / 256.0, False      # `ld b, 10 percent + 1`
    if eff in SIDE_30:
        return SIDE_30[eff], 77 / 256.0, False      # `ld b, 30 percent + 1`
    return None


def landing_chance(move, defender_status, defender_types):
    """Probability this move applies its status to the target."""
    info = status_from_move(move)
    if info is None:
        return 0.0, NONE
    status, prob, primary = info
    if defender_status != NONE:
        return 0.0, status          # nothing lands on an already-statused mon
    if not primary:
        # FreezeBurnParalyzeEffect bails when the move type matches a target type
        if move['type'] in defender_types:
            return 0.0, status
    else:
        # Thunder Wave does nothing to Ground-types
        if move['type'] == ELECTRIC and GROUND in defender_types:
            return 0.0, status
        # a type the move cannot touch at all cannot be statused by it either
        if G.type_multiplier(move['type'], defender_types) == 0:
            return 0.0, status
    if status == POISON and POISON_TYPE in defender_types:
        return 0.0, status          # poison-types cannot be poisoned
    return prob, status


def roll_sleep_turns(rng):
    """BattleRandom & SLP_MASK, rerolled while zero: 1-7 turns."""
    while True:
        n = rng.randrange(256) & 0b111
        if n:
            return n


def can_act(mon, rng):
    """False if this status costs the turn. Decrements the sleep counter."""
    st = mon.get('status', NONE)
    if st == SLEEP:
        mon['sleep_turns'] = mon.get('sleep_turns', 0) - 1
        if mon['sleep_turns'] <= 0:
            mon['status'] = NONE    # wakes up, but still loses this turn
        return False
    if st == FREEZE:
        return False
    if st == PARALYSIS:
        return rng.randrange(256) >= 64   # `cp 25 percent; jr nc` - 25% loss
    return True


def effective_speed(mon):
    spe = mon['spe']
    if mon.get('status') == PARALYSIS:
        spe //= 4
    return max(1, spe)


def effective_attack(mon):
    atk = mon['atk']
    if mon.get('status') == BURN:
        atk //= 2
    return max(1, atk)


def residual_damage(mon):
    """Burn and poison chip 1/16 of max HP at the end of the turn."""
    if mon.get('status') in (POISON, BURN):
        return max(1, mon['maxhp'] // 16)
    return 0


def apply_status(target, status, rng):
    target['status'] = status
    if status == SLEEP:
        target['sleep_turns'] = roll_sleep_turns(rng)


def describe(mon):
    st = mon.get('status', NONE)
    if st == SLEEP:
        return f'SLP({mon.get("sleep_turns", 0)})'
    return NAMES.get(st, '-')
