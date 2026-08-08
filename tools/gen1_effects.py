"""Gen-1 move mechanics the base simulator did not model.

`gen1_battle.py` modelled damage, primary/side status, stat stages and
switching. That covers the hand-picked training pool, but only **27% of the 391
real trainer parties**: 55% of the Pokemon the AI will actually face carry at
least one move that fell through, and a move that falls through is not skipped -
it is resolved as something else, so the teacher learns a strategy the ROM will
not reproduce.

This module adds the rest. Everything here is per-battle *volatile* state,
which in gen 1 is cleared on switch out (unlike status, which persists).

Faithful to gen 1 including its bugs, because the ROM has the bugs:

  - **Focus Energy divides the critical-hit rate by 4** instead of multiplying
    it. It makes crits rarer. This is the single most famous gen-1 move bug.
  - **Whirlwind and Roar always fail against a trainer.** They are 90 of the
    unmodelled occurrences in the real roster and the correct implementation is
    to do nothing at all.
  - **Crit rate is base Speed / 512**, doubled again for high-crit moves, and it
    ignores the attacker's Speed *stage*.
  - Sleep costs the turn it wakes on; confusion is checked before the move and
    can consume the turn.

Approximations, all deliberate and all in the direction of not inventing
information:

  - multi-hit rolls one accuracy check and then applies the per-hit damage n
    times, rather than rolling damage per hit
  - trapping locks the target for the duration rather than modelling the
    attacker's lock as well
  - Bide accumulates the damage actually taken and returns double
  - Metronome picks uniformly from the damaging moves it could legally roll
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_damage as G
import gen1_stages as SG
import gen1_status as ST

E = ST.EFFECTS.get

# --- effect ids, resolved once -------------------------------------------
CONFUSION = E('CONFUSION_EFFECT')
CONFUSION_SIDE = E('CONFUSION_SIDE_EFFECT')
MULTI_HIT = E('TWO_TO_FIVE_ATTACKS_EFFECT')
TWICE = E('ATTACK_TWICE_EFFECT')
TWINEEDLE = E('TWINEEDLE_EFFECT')
RECOIL = E('RECOIL_EFFECT')
FOCUS_ENERGY = E('FOCUS_ENERGY_EFFECT')
FORCED_SWITCH = E('SWITCH_AND_TELEPORT_EFFECT')
TRAPPING = E('TRAPPING_EFFECT')
EXPLODE = E('EXPLODE_EFFECT')
MIRROR_MOVE = E('MIRROR_MOVE_EFFECT')
RAGE = E('RAGE_EFFECT')
LEECH_SEED = E('LEECH_SEED_EFFECT')
PAY_DAY = E('PAY_DAY_EFFECT')
CHARGE = E('CHARGE_EFFECT')
FLY = E('FLY_EFFECT')
LIGHT_SCREEN = E('LIGHT_SCREEN_EFFECT')
REFLECT = E('REFLECT_EFFECT')
OHKO = E('OHKO_EFFECT')
HYPER_BEAM = E('HYPER_BEAM_EFFECT')
THRASH = E('THRASH_PETAL_DANCE_EFFECT')
BIDE = E('BIDE_EFFECT')
DREAM_EATER = E('DREAM_EATER_EFFECT')
JUMP_KICK = E('JUMP_KICK_EFFECT')
METRONOME = E('METRONOME_EFFECT')
MIST = E('MIST_EFFECT')
HAZE = E('HAZE_EFFECT')
CONVERSION = E('CONVERSION_EFFECT')
SUPER_FANG = E('SUPER_FANG_EFFECT')
SWIFT = E('SWIFT_EFFECT')

# Moves with a 1-in-8 base critical rate rather than 1-in-512-ish.
HIGH_CRIT = {'KARATE_CHOP', 'RAZOR_LEAF', 'CRABHAMMER', 'SLASH'}

# Effects that resolve as an ordinary damaging move once their extra is applied.
DAMAGE_MULTIPLIER = {MULTI_HIT: 3.0, TWICE: 2.0, TWINEEDLE: 2.0}

VOLATILE = ('confused', 'trapped', 'trap_dmg', 'recharge', 'charging',
            'thrash', 'bide', 'bide_dmg', 'seeded', 'reflect', 'light_screen',
            'mist', 'rage', 'last_move', 'invulnerable')


def init(mon):
    """Volatile state starts empty and is cleared on switch out."""
    mon['confused'] = 0
    mon['trapped'] = 0
    mon['trap_dmg'] = 0
    mon['recharge'] = False
    mon['charging'] = None
    mon['thrash'] = 0
    mon['bide'] = 0
    mon['bide_dmg'] = 0
    mon['seeded'] = False
    mon['reflect'] = False
    mon['light_screen'] = False
    mon['mist'] = False
    mon['rage'] = False
    mon['last_move'] = None
    mon['invulnerable'] = False
    return mon


def base_speed(mon):
    """Recover base Speed from the computed stat, for the crit formula.

    Trainer parties are built from base stats so this is exact for them; for the
    hand-written pool it inverts the gen-1 stat formula with the standard enemy
    Speed DV of 8. Crit rate is base/512, so small errors here move the rate by
    fractions of a percent.
    """
    if 'base_spe' in mon:
        return mon['base_spe']
    lvl = max(1, mon['level'])
    est = (mon['spe'] - 5) * 100 // (2 * lvl) - 8
    return max(5, min(255, est))


def crit_chance(mon, move_name):
    """Gen-1 critical rate. Focus Energy makes it *worse*; that is the bug."""
    rate = base_speed(mon) // 2
    if move_name in HIGH_CRIT:
        rate *= 8
    if mon.get('rage_focus') or mon.get('focus_energy'):
        rate //= 4                       # gen-1 bug: should have been rate *= 4
    return min(255, rate) / 256.0


def confusion_self_damage(mon):
    """A 40-power typeless physical hit on yourself, no STAB, no type chart."""
    atk = SG.effective(mon, 'atk', ST.effective_attack(mon))
    dfn = SG.effective(mon, 'dfn')
    d = (((2 * mon['level'] // 5 + 2) * 40 * atk // max(1, dfn)) // 50) + 2
    return max(1, d)


def start_confusion(target, rng):
    """1-4 further turns, and it does not stack."""
    if not target.get('confused'):
        target['confused'] = rng.randrange(1, 5)


def pre_move(mon, rng):
    """State checks that happen before the move is chosen to resolve.

    Returns (can_act, tag). A False means the turn is consumed. Order follows
    the ROM: recharge, then the multi-turn locks, then confusion.
    """
    if mon.get('recharge'):
        mon['recharge'] = False
        return False, 'recharge'
    if mon.get('trapped', 0) > 0:
        mon['trapped'] -= 1
        return False, 'trapped'
    if mon.get('confused', 0) > 0:
        mon['confused'] -= 1
        if rng.randrange(256) < 128:          # 50%
            mon['hp'] = max(0, mon['hp'] - confusion_self_damage(mon))
            return False, 'confused'
    return True, None


def screen_divisor(defender, move):
    """Reflect halves physical damage taken, Light Screen halves special.

    Gen 1 splits physical/special by *type*, not per move, at
    `SPECIAL_TYPE_THRESHOLD`.
    """
    if move['type'] >= G.SPECIAL_TYPE_THRESHOLD:
        return 2 if defender.get('light_screen') else 1
    return 2 if defender.get('reflect') else 1


def end_of_turn(mon, other):
    """Leech Seed, after burn/poison chip. Returns HP drained to `other`."""
    if not mon.get('seeded') or mon['hp'] <= 0:
        return 0
    drain = max(1, mon['maxhp'] // 16)
    drain = min(drain, mon['hp'])
    mon['hp'] -= drain
    if other['hp'] > 0:
        other['hp'] = min(other['maxhp'], other['hp'] + drain)
    return drain


def multi_hit_count(effect, rng):
    """2-5 hits at 37.5/37.5/12.5/12.5, or exactly 2 for the double hitters."""
    if effect in (TWICE, TWINEEDLE):
        return 2
    r = rng.randrange(8)
    if r < 3:
        return 2
    if r < 6:
        return 3
    return 4 if r == 6 else 5


def trap_turns(rng):
    return rng.randrange(2, 6)


def expected_multiplier(effect):
    """What `expected_damage` should scale a move by, for the feature vector.

    Without this a multi-hit move reports one hit's damage and the policy sees
    Fury Attack as a 15-power move, which is what made 108 real trainer Pokemon
    unlearnable rather than merely mis-scored.
    """
    return DAMAGE_MULTIPLIER.get(effect, 1.0)
