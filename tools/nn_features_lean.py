"""Canonical 60-feature extractor mirrored by the Pokémon Red ROM.

Layout:
    0..39   four moves × ten values: expected damage/current HP,
            expected damage/max HP, certain KO conditional on landing at
            accuracy >= 230, expected KO, accuracy, heal, status chance,
            self offence boost, other self boost, and target stat drop
    40,41   acting side and opponent HP fractions
    42..47  acting side then opponent: remaining sleep turns / 7, paralysis,
            other status
    48      acting side moves first (including a Speed tie)
    49,50   living Pokémon on each side divided by three
    51      best bench matchup relative to the current matchup
    52..59  acting side then opponent: attack, defence, special and speed
            stages, each divided by 6

The output contract reserves six logits: four moves and two switch slots. The
ROM trainer currently consumes the four move logits. Values are ratios clipped
to the Q6 input domain by the fixed-point brain and by assembly.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT
import gen1_damage as G
import gen1_stages as SG
import gen1_status as ST

# Zero a stat-effect column once its stage is pinned. Off by default: turning
# it on is a change to what the columns *mean*, so it needs a SCHEMA bump, the
# matching change to AIPolicyEffectFeatures in engine/battle/trainer_ai.asm,
# and a retrain. See AI_IMPROVEMENT_NOTES.md "The capped stat move lock".
# rom60_v3: a stat-effect column reads zero once its stage is pinned, so the
# columns report what a move would *accomplish* rather than what it does in the
# abstract. Mirrored by AIPolicyEffectPinned in engine/battle/ai_policy.asm.
PIN_AWARE = os.environ.get('NN_PIN_AWARE', '1') == '1'

# Separately: report no stat effect for moves that only touch accuracy or
# evasion, neither of which has a stage column. UNPROVEN - every position where
# it changed the classification turned out to be one where the AI had no live
# move at all, so it moved no measured behaviour. Kept separate from PIN_AWARE
# so an unproven change is not bundled into a schema bump with a proven one.
BLIND_STATS = os.environ.get('NN_BLIND_STATS') == '1'

NMOVES = 4
MAX_SWITCH = 2
# Feature 50 is the *opponent's* living count over three. Every dataset ever
# generated capped the player at three Pokemon (`team_size=3`), so the trained
# range is exactly {1/3, 2/3, 1} and the model has never seen a value above 1.0.
#
# The ROM already agrees: `AIPolicyThirdsQ6` clamps its argument at 3 before
# scaling, so a six-Pokemon player still reports 63/64. Capping here makes the
# host say the same thing instead of emitting 4/3, 5/3 or 2.0 for a party the
# model was never trained on - it keeps host and ROM aligned rather than fixing
# a ROM bug, and it holds if `team_size` is ever raised during generation.
#
# It is deliberately NOT a rescale to alive/party_size. Feature 49 spans to 2.0
# in training (the enemy side was always real parties), which shows the pair was
# learned as counts over three rather than as fractions. Rescaling would send
# 0.5 for a player at three-of-six and the model would read that as 1.5 Pokemon
# left, corrupting the cases that are correct today.
#
# NOTE the same clamp is wrong for feature 49 and the ROM applies it there too:
# the enemy side *was* trained across parties of one to six, so clamping costs
# real information. That is a ROM-side bug, measured at 0.60% of all decisions
# (3.48% of the 15.8% of states where the enemy has four or more alive).
#
# Every existing dataset has max(f50) == 1.0 exactly, so this is a no-op on all
# recorded data: no regeneration, no retraining, no SCHEMA bump. Set to None to
# restore the raw ratio for A/B measurement.
_cap_env = os.environ.get('NN_FOE_ALIVE_CAP', '1.0')
FOE_ALIVE_CAP = None if _cap_env.lower() in ('none', 'off', '') else float(_cap_env)
NOUT = NMOVES + MAX_SWITCH
PER_MOVE = 10
NFEAT = NMOVES * PER_MOVE + 20


def _clip(x, hi=1.5):
    return max(0.0, min(hi, x))


def incoming(me, foe):
    """The foe's best expected damage against us."""
    return max((BT.expected_damage(BT.MOVETABLE[G.MOVES[m]], foe, me)
                for m in foe['moves']), default=0.0)


def _matchup(me, foe):
    out = max((BT.expected_damage(BT.MOVETABLE[G.MOVES[m]], me, foe)
               for m in me['moves']), default=0.0)
    inc = max((BT.expected_damage(BT.MOVETABLE[G.MOVES[m]], foe, me)
               for m in foe['moves']), default=0.0)
    return out / max(1e-6, inc)


def extract(side, other):
    """Feature vector for the side about to act."""
    me, foe = side.cur, other.cur
    f = []
    for i in range(NMOVES):
        if i >= len(me['moves']):
            f += [0.0] * PER_MOVE
            continue
        rec = BT.MOVETABLE[G.MOVES[me['moves'][i]]]
        exp = BT.expected_damage(rec, me, foe)
        dist = BT._dist_for(rec, me, foe) if rec['power'] else ((1.0, 0),)
        # The distribution includes a zero-damage miss outcome. The ROM's
        # certain-KO feature instead asks for minimum damage *when the move
        # lands*, and only enables it for raw accuracy >= 230. Including the
        # miss made this feature identically zero in every training row while
        # the ROM supplied nonzero values, leaving its learned weights random.
        on_hit = [d for _, d in dist if d > 0]
        worst = min(on_hit, default=0) if rec['acc'] >= 230 else 0
        chance, _ = ST.landing_chance(rec, foe['status'], tuple(foe['types']))
        # stat effects, properly represented. The previous single flag only
        # fired for self-boosts to Attack/Special, so Screech, Growl, Leer,
        # Agility, Sand-Attack and String Shot were indistinguishable from a
        # move that does nothing - 22% of the teacher's choices were invisible,
        # and no amount of capacity could recover them.
        eff = SG.stat_effect(rec)
        off_up = other_up = foe_down = 0.0
        # Side effects are skipped: those ride on damaging moves, which stay
        # live on their damage column regardless, so a pinned side effect can
        # never drive a lock. The ROM's AIPolicyEffectPinned skips them too, and
        # keeping the two in step matters more than the extra fidelity.
        if eff is not None and PIN_AWARE and not eff[3]:
            # A boost whose stage is already pinned at +-6 does nothing, and
            # with the columns held constant nothing downstream can tell. The
            # ROM guard reads these columns, so a capped Defense Curl reads
            # live forever and the policy can lock on it - measured as a
            # 300-turn Geodude that curled at defence +6 and never attacked
            # while holding a usable Rock Throw. Zeroing the column here makes
            # the guard agree with gen1_battle.dead_move and lets the policy
            # see that the move has become worthless.
            _stat, _delta, _self, _side = eff
            _tgt = me if _self else foe
            _cur = _tgt.get('stages', {}).get(_stat, 0)
            if (_delta > 0 and _cur >= 6) or (_delta < 0 and _cur <= -6):
                eff = None
            elif BLIND_STATS and _stat in (SG.ACCURACY, SG.EVASION):
                # Accuracy and evasion have no stage column on either side, so
                # a move that only touches them leaves the feature vector
                # *identically* unchanged. A deterministic policy on unchanged
                # inputs repeats forever, and that is not a tuning problem: it
                # is a fixed point. Sand-Attack was the single largest cause of
                # 300-turn stat runs that survived the pin fix. Reporting no
                # stat effect makes the move read dead, so the guard masks it
                # and it is only ever chosen when nothing else is live.
                #
                # The cost is that the AI will not use Sand-Attack, Smokescreen,
                # Minimize or Double Team on purpose. It could not reason about
                # them anyway - nothing downstream can see the result - so
                # declining is strictly better than looping on them.
                eff = None
        if eff is not None:
            stat, delta, on_self, is_side = eff
            mag = min(1.0, abs(delta) / 2.0) * (0.4 if is_side else 1.0)
            if on_self and delta > 0:
                if stat in (SG.ATTACK, SG.SPECIAL):
                    off_up = mag
                else:
                    other_up = mag
            elif not on_self and delta < 0:
                foe_down = mag
        f += [
            _clip(exp / max(1, foe['hp'])),
            _clip(exp / max(1, foe['maxhp'])),
            1.0 if worst >= foe['hp'] and worst > 0 else 0.0,
            1.0 if exp >= foe['hp'] and exp > 0 else 0.0,
            rec['acc'] / 255.0,
            1.0 if rec['effect'] == BT.HEAL_EFFECT else 0.0,
            chance,
            off_up,
            other_up,
            foe_down,
        ]

    def status_bits(m):
        # Sleep is graded, not a bit: how many turns the target still cannot act
        # is the whole difference between a free window worth spending and a
        # turn that is already over. Gen 1 keeps that counter in the low three
        # bits of the same status byte the flag came from, so it costs nothing
        # to read on either side. 0 when awake, so this strictly refines the old
        # indicator rather than replacing it with something unrelated.
        s = m['status']
        slp = m.get('sleep_turns', 0) / 7.0 if s == ST.SLEEP else 0.0
        return [slp,
                1.0 if s == ST.PARALYSIS else 0.0,
                1.0 if s in (ST.POISON, ST.BURN, ST.FREEZE) else 0.0]

    def stage_bits(m):
        """(stage + 6) / 12, so 0.5 is neutral and drops survive.

        The obvious encoding, stage/6, puts drops on the negative half of the
        range - and the Q6 input domain is **unsigned**, clamped at 0. The
        fixed-point brain the ROM mirrors therefore mapped every negative stage
        to exactly zero, making Screech, Leer and Growl invisible to the shipped
        model while the float model trained on them. Shifting to [0, 1] costs
        half the resolution per stage and keeps the whole range.
        """
        st = m.get('stages', {})
        return [(st.get(k, 0) + 6) / 12.0 for k in (SG.ATTACK, SG.DEFENSE,
                                                    SG.SPECIAL, SG.SPEED)]

    bench = [side.mons[i] for i in side.alive() if i != side.active]
    cur_ratio = _matchup(me, foe)
    best_bench = max((_matchup(b, foe) for b in bench), default=cur_ratio)

    # how hard the opponent hits us. Without this the policy cannot tell a safe
    # turn from a lethal one, which is the information every setup, heal and
    # switch decision actually turns on - and the residual disagreement with the
    # teacher was concentrated exactly there.
    f += [me['hp'] / me['maxhp'], foe['hp'] / foe['maxhp']]
    f += status_bits(me) + status_bits(foe)
    f += [1.0 if BT.effective_speed(me) >= BT.effective_speed(foe) else 0.0]
    foe_alive = len(other.alive()) / 3.0
    if FOE_ALIVE_CAP is not None:
        foe_alive = min(foe_alive, FOE_ALIVE_CAP)
    f += [len(side.alive()) / 3.0, foe_alive]
    f += [_clip(best_bench / max(1e-6, cur_ratio), 3.0) / 3.0]
    # 52..59: stat stages, four per side, normalised to [-1, 1]. This function
    # existed and was never called: the policy could not see a boost or a drop,
    # so it could not learn that a stat move at the +-6 cap does nothing, and
    # 85% of the stat moves it used were exactly that.
    f += stage_bits(me) + stage_bits(foe)
    return f


def live_bench(side):
    """Living, non-active team members in slot order - a rolling window.

    The two switch slots address *this* list, not raw team positions, so as
    Pokemon faint the survivors slide forward into the window and every member
    of a six-Pokemon party becomes reachable over the course of a battle without
    widening the output head.

    This also fixes a plain bug: the previous version indexed all non-active
    slots including **fainted** ones, so a dead teammate squatted on a switch
    slot that `action_for_index` then refused to use, while a living one was
    pushed past MAX_SWITCH and became unaddressable. That wasted head capacity
    even on three-Pokemon teams.
    """
    return [i for i in side.alive() if i != side.active]


def action_index(side, act):
    """Map an action onto a fixed output slot.

    Switch targets are indexed by position in the rolling window, so the head
    means the same thing regardless of which Pokemon happens to be active.
    """
    if not isinstance(act, tuple):
        return act if act < NMOVES else None
    bench = live_bench(side)
    if act[1] not in bench:
        return None
    pos = bench.index(act[1])
    return NMOVES + pos if pos < MAX_SWITCH else None


def action_for_index(side, idx):
    if idx < NMOVES:
        return idx if idx < len(side.cur['moves']) else None
    bench = live_bench(side)
    pos = idx - NMOVES
    if pos >= len(bench):
        return None
    return ('switch', bench[pos])
