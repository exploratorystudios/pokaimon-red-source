"""pokecrystal's trainer AI, ported to Gen 1 as additive scoring layers.

`ai_setup_teacher.SetupBrain` took three *rules* from `AI_Setup`. This takes the
**architecture**, which is the part that actually makes crystal's AI good:

  - every move starts at score 20 and **lower is better**;
  - independent layers each add or subtract, and never return early;
  - `AIDiscourageMove` adds 10, which is a dismissal rather than a veto - a
    dismissed move is still chosen if everything else is dismissed harder;
  - the final pick is uniform among the lowest-scoring moves.

That composition is why crystal can hold several opinions at once ("this is my
strongest attack" and "I am too hurt to be stalling") and settle them by
arithmetic. A cascade of hard gates, which is what `SetupBrain` is, has to rank
its rules by hand and gets the interaction wrong whenever two fire together.

The layer that matters most for setup is `AI_Smart_EvasionUp`'s HP ladder, which
crystal applies to its setup moves and which is *graded*, not a threshold:

    full HP          70% greatly encourage (100% if the foe is on a clock)
    50-100%          20% greatly encourage
    25-50%           4% greatly encourage, else 50% discourage
    below 25%        always greatly discourage

`SetupBrain.SAFE_HP = 0.60` is a cliff cutting through the middle of that ramp.
The ladder also says the thing the cliff cannot: setup is worth *most* at full
HP, which is the same claim `AI_Setup`'s turn-1 gate makes from the other
direction. Together they say "set up on the turn you come in, at full health",
which is the actual policy.

`StallMoves` is ported verbatim from `data/battle/ai/stall_moves.asm` - every
entry is already a Gen 1 move, because crystal inherited the list.

Layers can be selected and ablated:

    CrystalBrain()                       # the default trainer stack
    CrystalBrain(layers=('basic', 'aggressive'))
    CrystalBrain(deterministic=True)     # take each roll's majority branch

`deterministic=True` replaces every `Random` check with its more likely outcome.
Teaching wants that: crystal's rolls exist to keep a human opponent guessing,
and as label noise they are pure loss.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ai_full_eval as FE
import ai_setup_teacher as SU
import gen1_battle as BT
import gen1_damage as G
import gen1_stages as SG
import gen1_status as ST

rec_of = FE.rec_of

BASE_SCORE = 20
DISCOURAGE = 10          # AIDiscourageMove

# data/battle/ai/stall_moves.asm, verbatim. AI_Opportunist discourages these
# when its own HP is low: a boost you will not live to spend is a wasted turn.
STALL_MOVES = {
    'SWORDS_DANCE', 'TAIL_WHIP', 'LEER', 'GROWL', 'DISABLE', 'MIST', 'COUNTER',
    'LEECH_SEED', 'GROWTH', 'STRING_SHOT', 'MEDITATE', 'AGILITY', 'RAGE',
    'MIMIC', 'SCREECH', 'HARDEN', 'WITHDRAW', 'DEFENSE_CURL', 'BARRIER',
    'LIGHT_SCREEN', 'HAZE', 'REFLECT', 'FOCUS_ENERGY', 'BIDE', 'AMNESIA',
    'TRANSFORM',
}

# stat-up moves get the AI_Smart_EvasionUp ladder; these are the Gen 1 ones
# whose boost feeds damage or survival rather than accuracy games.
SETUP_STATS = (SG.ATTACK, SG.SPECIAL, SG.DEFENSE, SG.SPEED, SG.EVASION)


def clocked(foe):
    """Is the foe on a timer we win by running out?

    Crystal checks Toxic and Leech Seed here and greatly encourages setup when
    either is on. Gen 1's equivalents are poison and a sleep counter: in both
    cases the foe's position is deteriorating whether or not we attack, so a
    turn spent boosting costs nothing it was going to keep.
    """
    return (foe.get('status') in (ST.POISON,)
            or SU.free_turns(foe) > 0
            or foe.get('seeded', False))


class CrystalBrain:
    """The crystal scoring stack over Gen 1 moves."""

    label = 'crystal scoring stack'

    DEFAULT_LAYERS = ('basic', 'setup', 'types', 'smart', 'opportunist',
                      'aggressive', 'status', 'risky')

    def __init__(self, layers=None, deterministic=True, offensive=False):
        self.layers = tuple(layers) if layers else self.DEFAULT_LAYERS
        if offensive and 'offensive' not in self.layers:
            self.layers = self.layers + ('offensive',)
        self.deterministic = deterministic

    # ---- crystal's random gates ------------------------------------------

    def roll(self, rng, p):
        """`call Random / cp N percent` - True means the branch was taken."""
        if self.deterministic:
            return p >= 0.5
        return rng.random() < p

    # ---- helpers ---------------------------------------------------------

    @staticmethod
    def hp_frac(mon):
        return mon['hp'] / max(1, mon['maxhp'])

    def encourage(self, scores, i, n=1):
        scores[i] -= n

    def discourage(self, scores, i, n=1):
        scores[i] += n

    def dismiss(self, scores, i):
        scores[i] += DISCOURAGE

    # ---- the layers ------------------------------------------------------

    def layer_basic(self, me, foe, scores, rng):
        """AI_Basic: dismiss redundant moves and status moves that cannot land.

        `BT.dead_move` is the Gen 1 stand-in for `AI_Redundant` plus the
        StatusOnlyEffects check, and is strictly better informed than either:
        it asks the state rather than a table.
        """
        for i in range(len(me['moves'])):
            if BT.dead_move(me, foe, i):
                self.dismiss(scores, i)

    def layer_setup(self, me, foe, scores, rng):
        """AI_Setup: stat-up on our turn 1, stat-down on the foe's turn 1."""
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            eff = SG.stat_effect(rec)
            if eff is None or rec['power'] != 0:
                continue
            stat, delta, on_self, side_effect = eff
            if side_effect:
                continue
            if delta > 0 and on_self:
                fresh = SU.SetupBrain.turns_out(me) == 0
            elif delta < 0 and not on_self:
                fresh = SU.SetupBrain.turns_out(foe) == 0
            else:
                continue
            if fresh:
                if self.roll(rng, 0.5):           # AI_50_50
                    self.encourage(scores, i, 2)
            elif self.roll(rng, 0.88):            # ~90% discourage otherwise
                self.discourage(scores, i, 2)

    def layer_types(self, me, foe, scores, rng):
        """AI_Types: dismiss immunities, encourage SE, discourage NVE."""
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            if rec['power'] == 0:
                continue
            mult = G.type_multiplier(rec['type'], tuple(foe['types']))
            if mult == 0:
                self.dismiss(scores, i)
            elif mult > 1:
                self.encourage(scores, i, 1)
            elif mult < 1:
                self.discourage(scores, i, 1)

    def layer_offensive(self, me, foe, scores, rng):
        """AI_Offensive: greatly discourage every non-damaging move.

        Off by default. In crystal only some trainer classes carry this layer,
        and carrying it is precisely the decision not to set up.
        """
        for i in range(len(me['moves'])):
            if rec_of(me, i)['power'] == 0:
                self.discourage(scores, i, 2)

    def layer_smart(self, me, foe, scores, rng):
        """AI_Smart_EvasionUp's HP ladder, applied to Gen 1 setup moves."""
        hp = self.hp_frac(me)
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            eff = SG.stat_effect(rec)
            if eff is None or rec['power'] != 0:
                continue
            stat, delta, on_self, side_effect = eff
            if side_effect or not on_self or delta <= 0:
                continue
            if stat not in SETUP_STATS:
                continue
            cur = me.get('stages', {}).get(stat, 0)
            if cur >= 6:
                self.dismiss(scores, i)
                continue

            if hp >= 1.0:
                # full HP: near-always encourage, always if the foe is on a clock
                if clocked(foe) or self.roll(rng, 0.70):
                    self.encourage(scores, i, 2)
                    continue
            elif hp < 0.25:
                self.discourage(scores, i, 2)
                continue
            elif hp < 0.50:
                if self.roll(rng, 0.04):
                    self.encourage(scores, i, 2)
                    continue
                if self.roll(rng, 0.5):
                    self.discourage(scores, i, 2)
                    continue
            else:
                if self.roll(rng, 0.20):
                    self.encourage(scores, i, 2)
                    continue

            # .not_encouraged: a clock still argues for it
            if clocked(foe):
                if self.roll(rng, 0.70):
                    self.encourage(scores, i, 2)
                continue
            # "discourage if our stage already exceeds theirs" - do not keep
            # boosting a stat we are already ahead on
            theirs = foe.get('stages', {}).get(stat, 0)
            if cur > theirs:
                self.discourage(scores, i, 1)

    def layer_opportunist(self, me, foe, scores, rng):
        """AI_Opportunist: discourage StallMoves when our own HP is low."""
        hp = self.hp_frac(me)
        if hp > 0.50:
            return
        if hp > 0.25 and not self.roll(rng, 0.5):
            return
        for i in range(len(me['moves'])):
            if me['moves'][i] in STALL_MOVES:
                self.discourage(scores, i, 1)

    def layer_aggressive(self, me, foe, scores, rng):
        """AI_Aggressive: discourage every damaging move but the strongest."""
        dmg = [BT.expected_damage(rec_of(me, i), me, foe)
               for i in range(len(me['moves']))]
        best = max(dmg) if dmg else 0
        if best <= 0:
            return                                # nothing damages; no opinion
        for i, d in enumerate(dmg):
            if rec_of(me, i)['power'] and d < best:
                self.discourage(scores, i, 1)

    def layer_status(self, me, foe, scores, rng):
        """AI_Status: dismiss status moves the target cannot be given."""
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            if ST.status_from_move(rec) is None:
                continue
            chance, _ = ST.landing_chance(rec, foe['status'],
                                          tuple(foe['types']))
            if chance <= 0:
                self.dismiss(scores, i)

    def layer_risky(self, me, foe, scores, rng):
        """AI_Risky: five points of encouragement for anything that KOs."""
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            if rec['power'] == 0:
                continue
            if BT.expected_damage(rec, me, foe) >= foe['hp']:
                self.encourage(scores, i, 5)

    # ---- the decision ----------------------------------------------------

    def score(self, side, other, rng):
        me, foe = side.cur, other.cur
        scores = [BASE_SCORE] * len(me['moves'])
        for name in self.layers:
            getattr(self, 'layer_' + name)(me, foe, scores, rng)
        return scores

    def choose(self, side, other, rng):
        me, foe = side.cur, other.cur
        SU.SetupBrain.note_turn(me)
        scores = self.score(side, other, rng)
        low = min(scores)
        best = [i for i, s in enumerate(scores) if s == low]
        # crystal picks uniformly among the lowest scores; deterministic
        # teaching takes the first, which is the ROM's own slot order
        return best[0] if self.deterministic else rng.choice(best)


class CrystalPlusBrain(CrystalBrain):
    """Crystal's architecture, plus the two layers Gen 1 shows it is missing.

    The faithful port measured 74% setup when safe and **70% when unsafe** -
    no discrimination whatsoever - because every gate in crystal's setup path
    reads its own HP fraction and nothing reads how hard the foe hits. At full
    HP against something that two-shots it, crystal boosts. That is a real hole
    in crystal's AI, not a porting artifact, and `SetupBrain`'s one genuinely
    better idea is the fix.

    It also measured **zero sleep windows**: `AI_Smart_Sleep` only encourages a
    sleep move when the user holds Dream Eater or Nightmare, neither of which
    exists on a Gen 1 trainer. Crystal therefore has the same hole this work
    started from - Jigglypuff not using Sing - and copying it faithfully
    reproduces the hole. Sleep is worth far more in Gen 1 than in Gen 2 (no
    turn-one wake-up), and a sleeping foe is exactly what makes a boost free,
    so the two added layers feed each other.

    Both are additions in crystal's own idiom - one more layer, adding and
    subtracting - rather than gates bolted onto the front.
    """

    label = 'crystal + threat + sleep'

    DEFAULT_LAYERS = ('basic', 'setup', 'types', 'smart', 'sleep', 'threat',
                      'opportunist', 'aggressive', 'status', 'risky')

    def layer_threat(self, me, foe, scores, rng):
        """The term crystal does not have: how hard does the foe hit us?

        Graded the way the HP ladder is graded, in units of "turns we survive".
        A free window (asleep, frozen) reads as no threat, which is what makes
        `layer_sleep` and this layer compose into "sleep it, then boost".
        """
        inc = SU.threat(me, foe)
        if inc <= 0:
            survive = 99.0
        else:
            survive = me['hp'] / inc
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            if rec['power'] != 0 or SG.stat_effect(rec) is None:
                continue
            if survive >= 4:
                self.encourage(scores, i, 1)      # plenty of room to cash it in
            elif survive < 2:
                self.dismiss(scores, i)           # it kills us before we spend it
            elif survive < 3:
                self.discourage(scores, i, 2)

    def layer_sleep(self, me, foe, scores, rng):
        """AI_Smart_Sleep, retuned for Gen 1 where sleep is a free window.

        Crystal gates this on holding Dream Eater or Nightmare. In Gen 1 the
        payoff is the window itself, so the gate is whether the move can land
        and whether we have something to do with the turns it buys.
        """
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            info = ST.status_from_move(rec)
            if info is None:
                continue
            chance, st = ST.landing_chance(rec, foe['status'],
                                           tuple(foe['types']))
            if chance <= 0:
                continue
            if st == ST.SLEEP and chance >= 0.5:
                self.encourage(scores, i, 2)
            elif st == ST.PARALYSIS and chance >= 0.5:
                # AI_Smart_Paralyze: worth most when it flips the turn order
                if BT.effective_speed(me) < BT.effective_speed(foe):
                    self.encourage(scores, i, 2)
                else:
                    self.encourage(scores, i, 1)


class CrystalPlusNoTurnBrain(CrystalPlusBrain):
    """`crystal_plus` with the `AI_Setup` turn gate dropped.

    Diagnostic. `AI_Setup` keys on `wEnemyTurnsTaken`/`wPlayerTurnsTaken`, and
    `nn_features_lean` has no turns-out column - the only turn counter in the
    60 features is the sleep counter. So the student sees identical features on
    turn 1 and turn 5 of the same Pokemon and can only learn the average of two
    opposite labels, which is what "always boost" is. Removing the layer leaves
    a teacher whose setup decisions depend only on things the features *do*
    carry (the HP ladder, the threat term, stages, status). If the student's
    boost loop disappears, the missing feature is the cause; if it does not,
    the cause is elsewhere and the schema should not be touched.
    """

    label = 'crystal + threat + sleep, no turn gate'

    DEFAULT_LAYERS = ('basic', 'types', 'smart', 'sleep', 'threat',
                      'opportunist', 'aggressive', 'status', 'risky')


class CrystalOffensiveBrain(CrystalBrain):
    """The stack a trainer class without the setup layers would run."""

    label = 'crystal, offensive class'

    def __init__(self, **kw):
        kw.setdefault('layers', ('basic', 'types', 'offensive', 'aggressive',
                                 'status', 'risky'))
        CrystalBrain.__init__(self, **kw)


BRAINS = {
    'crystal': CrystalBrain,
    'crystal_plus': CrystalPlusBrain,
    'crystal_plus_noturn': CrystalPlusNoTurnBrain,
    'crystal_offensive': CrystalOffensiveBrain,
}
