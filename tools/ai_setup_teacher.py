"""A heuristic teacher that sets up, and only when the boost gets cashed.

`ai_full_eval.StageBrain` is the incumbent, and §"Sleep windows and setup moves"
measured it **backwards**: it set up on 1.0% of free sleep-window turns and
23.8% of turns where the target was awake and able to punish it. The cause is
one line - it estimates the incoming threat as the foe's best expected damage
regardless of whether the foe can actually move. A sleeping foe therefore looks
exactly as dangerous as an awake one, so the `safe` gate fails during the one
window where setup is free, and passes later once HP has been traded away.

Three strokes are taken from pokecrystal's `AI_Setup` (engine/battle/ai/scoring.asm):

  1. **Stat-*up* moves are a turn-1 decision.** Crystal gates them on
     `wEnemyTurnsTaken == 0` and almost always discourages them afterwards. A
     boost is paid for once and earns over the rest of the Pokemon's stay, so
     its value falls with every turn already spent. Here that is `SETUP_WINDOW`
     turns rather than exactly one, because we can afford to check safety
     properly instead of rolling `AI_50_50`.
  2. **Stat-*down* moves are gated on the foe's turns instead** (`wPlayerTurnsTaken`),
     which is the same argument from the other side: Screech earns for as long
     as *that* Pokemon stays in.
  3. **Otherwise, discourage.** Crystal's default for a stat move is +2 score
     (worse), not neutral. The equivalent here is that everything outside the
     window falls through to the status/damage layers untouched.

What crystal cannot afford and this adds, because §"Never score on one matchup"
and the `converted` metric both say the boost has to be *spent*:

  - the threat estimate discounts a foe that cannot act (asleep, frozen) and
    scales a paralysed one, so a free window reads as free;
  - a boost must strictly reduce turns-to-kill, and we must survive long enough
    to take those turns. Swords Dance that leaves a 2HKO a 2HKO is a wasted
    turn with a stat change attached, which is exactly what `converted` catches;
  - a boost must be cashable at all - Swords Dance on a mon whose only damaging
    moves are special is dead weight (crystal's `_attacks_on`, ported).

Switching is deliberately absent. This is a setup teacher; `SwitchBrain` owns
that axis and mixing them makes the probe unable to attribute anything.

Used as a teacher (not a rollout policy): `_turns_out` is stored on the mon dict
so search clones inherit it, but a rollout that starts mid-battle still begins
its count from the real value rather than zero.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai_full_eval as FE
import gen1_battle as BT
import gen1_damage as G
import gen1_stages as SG
import gen1_status as ST

rec_of = FE.rec_of

# A paralysed Pokemon fails to move a quarter of the time; a frozen one never
# thaws in Gen 1 without a fire move, so the window is the rest of the battle.
PARALYSIS_ACT = 0.75
FREEZE_TURNS = 8


def is_special(rec):
    return rec['type'] >= G.SPECIAL_TYPE_THRESHOLD


def free_turns(foe):
    """Turns the foe provably cannot act for, from this side of the turn."""
    if foe.get('status') == ST.FREEZE:
        return FREEZE_TURNS
    if foe.get('status') == ST.SLEEP:
        return max(0, foe.get('sleep_turns', 0))
    return 0


def threat(me, foe):
    """Expected damage per turn the foe deals us, discounted by whether it can
    actually move. This is the line `StageBrain` gets wrong."""
    raw = max((BT.expected_damage(rec_of(foe, j), foe, me)
               for j in range(len(foe['moves']))), default=0.0)
    if free_turns(foe) > 0:
        return 0.0
    if foe.get('status') == ST.PARALYSIS:
        return raw * PARALYSIS_ACT
    return raw


def turns_to_kill(me, foe):
    """How many of our turns the foe has left, at our current best damage."""
    dmg = max((BT.expected_damage(rec_of(me, i), me, foe)
               for i in range(len(me['moves']))), default=0.0)
    if dmg <= 0:
        return math.inf
    return math.ceil(foe['hp'] / dmg)


def with_stage(mon, stat, delta):
    """A shallow view of `mon` with one stage moved, for a what-if damage call."""
    st = dict(mon.get('stages', {}))
    st[stat] = max(-6, min(6, st.get(stat, 0) + delta))
    view = dict(mon)
    view['stages'] = st
    return view


class SetupBrain(FE.StatusBrain):
    """Set up early, only when safe, and only when the boost changes the count."""

    label = '+ setup (crystal-gated)'

    SETUP_WINDOW = 2      # crystal uses 1; free windows extend it (see below)
    SAFE_HP = 0.60        # StageBrain used 0.70, which a chip hit already breaks
    MAX_SETUP = 4         # total own positive stages before we stop
    SURVIVE_MARGIN = 1    # turns of slack we need beyond the boosted kill count

    # ---- bookkeeping -----------------------------------------------------

    @staticmethod
    def turns_out(mon):
        return mon.get('_turns_out', 0)

    @staticmethod
    def note_turn(mon):
        mon['_turns_out'] = mon.get('_turns_out', 0) + 1

    # ---- the gate --------------------------------------------------------

    def window_open(self, me, foe):
        """Stroke 1: setup is an early-in-the-stay decision.

        A free window reopens it: if the foe cannot act for k turns, the boost
        is being bought with a turn that was already free, and how long we have
        been out stops mattering.
        """
        return self.turns_out(me) < self.SETUP_WINDOW or free_turns(foe) > 0

    def foe_window_open(self, foe):
        """Stroke 2: a drop on the foe earns over *its* stay, not ours."""
        return self.turns_out(foe) < self.SETUP_WINDOW or free_turns(foe) > 0

    def safe(self, me, foe):
        inc = threat(me, foe)
        if inc <= 0:
            return True                       # it cannot hit back at all
        if me['hp'] / me['maxhp'] < self.SAFE_HP:
            return False
        return inc * (self.SURVIVE_MARGIN + 1) < me['hp']

    def attacks_on(self, me, want_special):
        """Ported from crystal's `_attacks_on`: can this boost ever be spent?"""
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            if rec['power'] and is_special(rec) == want_special:
                return True
        return False

    def pays_off(self, me, foe, stat, delta, on_self):
        """Does the boost strictly shorten the fight, and do we live to take it?

        This is the clause `converted` exists to police. A boost that leaves
        turns-to-kill unchanged is a wasted turn with a stat change attached.
        """
        before = turns_to_kill(me, foe)
        if before <= 1:
            return False                      # already lethal next turn
        if on_self:
            after = turns_to_kill(with_stage(me, stat, delta), foe)
        else:
            after = turns_to_kill(me, with_stage(foe, stat, delta))
        if not (after < before):
            return False
        inc = threat(me, foe)
        if inc <= 0:
            return True                       # free turns; nothing to outlive
        survive = me['hp'] / inc
        return survive > after + 1 + self.SURVIVE_MARGIN

    def setup_candidate(self, me, foe):
        """The best legal, cashable, paying setup move, or None."""
        own = sum(v for v in me.get('stages', {}).values() if v > 0)
        best, best_gain = None, 0
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            if rec['power'] != 0:
                continue                      # a boost, not an attack with a rider
            eff = SG.stat_effect(rec)
            if eff is None:
                continue
            stat, delta, on_self, side_effect = eff
            if side_effect:
                continue
            target = me if on_self else foe
            cur = target.get('stages', {}).get(stat, 0)
            if (delta > 0 and cur >= 6) or (delta < 0 and cur <= -6):
                continue                      # already pinned; `dead_move` agrees

            if on_self and delta > 0:
                if own >= self.MAX_SETUP or not self.window_open(me, foe):
                    continue
                if stat == SG.ATTACK and not self.attacks_on(me, False):
                    continue
                if stat == SG.SPECIAL and not self.attacks_on(me, True):
                    continue
                if stat == SG.SPEED:
                    # Speed only buys the turn order, and only if it flips it.
                    if BT.effective_speed(me) >= BT.effective_speed(foe):
                        continue
                    if SG.modify(me['spe'], min(6, cur + delta)) <= foe['spe']:
                        continue
                    gain = 1
                    if gain > best_gain:
                        best, best_gain = i, gain
                    continue
                if stat in (SG.DEFENSE, SG.ACCURACY, SG.EVASION):
                    continue                  # not modelled well enough to trust
            elif not on_self and delta < 0:
                if not self.foe_window_open(foe):
                    continue
                if stat == SG.DEFENSE and not self.attacks_on(me, False):
                    continue
                if stat == SG.SPECIAL and not self.attacks_on(me, True):
                    continue
                if stat not in (SG.DEFENSE, SG.SPECIAL):
                    continue
            else:
                continue

            if not self.pays_off(me, foe, stat, delta, on_self):
                continue
            before = turns_to_kill(me, foe)
            after = (turns_to_kill(with_stage(me, stat, delta), foe) if on_self
                     else turns_to_kill(me, with_stage(foe, stat, delta)))
            gain = (before - after) if before != math.inf else 1
            if gain > best_gain:
                best, best_gain = i, gain
        return best

    # ---- the decision ----------------------------------------------------

    MASK_DEAD = True

    def undead(self, side, other, act):
        """Never hand back a move `BT.dead_move` calls provably useless.

        This is not a setup rule and it is not an opinion about which real move
        is better - the distinction §"the sleep window" draws between the two
        things worth doing and not doing. It exists because the probe found all
        three incumbent brains spending 298 of 300 turns hitting a Gastly with
        Tackle: `best_damage` returns slot 0 when every option reads zero, and
        nothing downstream notices. That single failure is most of the measured
        stall, and it is orthogonal to setup, so it is ablatable.
        """
        if not self.MASK_DEAD or not isinstance(act, int):
            return act
        me, foe = side.cur, other.cur
        if not BT.dead_move(me, foe, act):
            return act
        live = [i for i in range(len(me['moves']))
                if not BT.dead_move(me, foe, i)]
        if not live:
            return act                        # the position really is that bad
        return max(live, key=lambda i: BT.expected_damage(rec_of(me, i), me, foe))

    def choose(self, side, other, rng):
        me, foe = side.cur, other.cur
        self.note_turn(me)

        best, v = self.best_damage(me, foe)
        if v[best] >= foe['hp']:
            return best                       # never pass up a kill

        if self.safe(me, foe):
            cand = self.setup_candidate(me, foe)
            if cand is not None:
                return cand
        return self.undead(side, other,
                           FE.StatusBrain.choose(self, side, other, rng))


class SetupOnlyBrain(SetupBrain):
    """Ablation: setup gating without the status layer under it.

    Isolates how much of any measured change is the setup rules rather than
    sleep/paralysis play, which `StatusBrain` already had.
    """

    label = 'setup, no status'

    def choose(self, side, other, rng):
        me, foe = side.cur, other.cur
        self.note_turn(me)
        best, v = self.best_damage(me, foe)
        if v[best] >= foe['hp']:
            return best
        if self.safe(me, foe):
            cand = self.setup_candidate(me, foe)
            if cand is not None:
                return cand
        return self.undead(side, other, best)


class SetupNoMaskBrain(SetupBrain):
    """Ablation: the setup gate without the dead-move mask, to attribute stall."""

    label = 'setup, dead moves unmasked'
    MASK_DEAD = False


class MaskOnlyBrain(SetupBrain):
    """Ablation: the dead-move mask alone, no setup gate at all.

    The control that says how much of any stall improvement is setup and how
    much is simply not hitting Ghosts with Tackle.
    """

    label = 'status + dead-move mask'

    def setup_candidate(self, me, foe):
        return None


BRAINS = {
    'damage': FE.DamageBrain,
    'status': FE.StatusBrain,
    'stage': FE.StageBrain,
    'setup': SetupBrain,
    'setup_only': SetupOnlyBrain,
    'setup_nomask': SetupNoMaskBrain,
    'maskonly': MaskOnlyBrain,
}
