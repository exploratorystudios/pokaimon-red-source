"""A teacher that plays well *and* can be learned: it reads only the features.

Every teacher before this one read the battle state. That is why none of them
distilled. §"Porting crystal's scoring stack" found `AI_Setup` keying on
`wEnemyTurnsTaken`, which has no column in `nn_features_lean`, so the student
saw one feature vector carrying two opposite labels and learned their average -
"always boost". The turn counter was the case that got caught. It is not the
only one:

  - **incoming damage is not a feature.** The per-move block is *our* damage
    against the foe, ten columns of it. Nothing reports how hard the foe hits.
    Feature 51 is `best_bench_matchup / current_matchup`, a ratio of ratios that
    collapses to exactly 1.0 when the bench is empty - which, with switching
    removed, is always. `CrystalPlusBrain`'s threat layer is the thing that took
    setup discrimination from 74/70 to 74/14, and it is unteachable.
  - **which status a move inflicts is not a feature.** Column 6 of each move
    block is a landing *chance*; sleep and paralysis are indistinguishable in
    it. A teacher may prefer a landing status move; it may not prefer sleep.
  - **which stat a self-boost raises is only half a feature.** Column 7 fires
    for Attack *or* Special. So "Swords Dance on a special attacker is wasted"
    cannot be expressed, and the cap test has to be conservative.

The fix is structural rather than careful: **this teacher's `choose` takes the
feature vector as its only input.** It cannot consult a fact the student lacks,
because it has no access to one. Anything it can express, a sufficiently large
network on these 60 inputs can represent; the remaining gap is capacity and
label format, which are measurable, rather than a hidden variable, which is not.

The architecture is crystal's, kept because it earned its place: additive layers
over a base score, lower is better, dismissal by +10 rather than veto, no early
returns. Switching is gone, as asked, which removes `AI_Cautious`, the bench
half of `AI_Smart`, and feature 51 along with them.

Safety is expressed the only way the features allow - own HP fraction, own
status, stage counts - which is, not coincidentally, exactly how crystal
expresses it. Crystal's HP ladder is not a crude approximation of a threat
term here. Given this feature set it is the best available statement of the
idea.

    python nn_setup_probe.py --brains feature --runs 2
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nn_features_lean as NF

BASE_SCORE = 20
DISMISS = 10

PER_MOVE = NF.PER_MOVE           # 10
NMOVES = NF.NMOVES               # 4

# per-move column offsets, named so the layers read as intent
D_CUR, D_MAX, CERTAIN_KO, EXPECT_KO, ACC, HEAL, STATUS, OFF_UP, OTHER_UP, \
    FOE_DOWN = range(10)

# whole-state indices
MY_HP, FOE_HP = 40, 41
MY_SLP, MY_PAR, MY_OTH = 42, 43, 44
FOE_SLP, FOE_PAR, FOE_OTH = 45, 46, 47
FIRST = 48
MY_STAGES = (52, 53, 54, 55)     # attack, defence, special, speed
FOE_STAGES = (56, 57, 58, 59)

NEUTRAL = 0.5                    # stages are (stage + 6) / 12
STEP = 1.0 / 12.0                # one stage
CAP_HI = NEUTRAL + 6 * STEP      # +6
CAP_LO = NEUTRAL - 6 * STEP      # -6


class FeatureTeacher:
    """Crystal's scoring stack, restricted to what the student can see."""

    label = 'feature-space teacher'

    DEFAULT_LAYERS = ('dead', 'kill', 'aggressive', 'accuracy', 'setup',
                      'cash', 'status', 'heal')

    # the HP ladder, straight from AI_Smart_EvasionUp, as (threshold, delta).
    # Negative encourages. Setup is worth most at full health and is actively
    # wrong below a quarter, which is the shape crystal states and the shape
    # `SetupBrain.SAFE_HP = 0.60` flattened into a cliff.
    HP_LADDER = ((0.99, -2), (0.50, -1), (0.25, +1), (0.00, +3))

    # How many offensive stages we are willing to bank before the turn is
    # better spent attacking. Crystal enforces this with `AI_Setup`'s turn-1
    # gate, which keys on a counter the student cannot see; the stage columns
    # say almost the same thing and *are* features. Without a cap the ladder
    # never says stop, and the first version boosted in 52%% of battles while
    # converting 27%% of them.
    MAX_BANKED = 1

    def __init__(self, layers=None):
        self.layers = tuple(layers) if layers else self.DEFAULT_LAYERS

    # ---- feature accessors ----------------------------------------------

    @staticmethod
    def move(x, i, col):
        return x[i * PER_MOVE + col]

    @staticmethod
    def present(x, i):
        """An absent move slot is ten zeros, so it is not a real option."""
        base = i * PER_MOVE
        return any(x[base:base + PER_MOVE])

    def is_stat_move(self, x, i):
        return (self.move(x, i, OFF_UP) > 0 or self.move(x, i, OTHER_UP) > 0
                or self.move(x, i, FOE_DOWN) > 0)

    def is_damaging(self, x, i):
        return self.move(x, i, D_CUR) > 0

    # ---- score helpers ---------------------------------------------------

    @staticmethod
    def enc(s, i, n=1):
        s[i] -= n

    @staticmethod
    def dis(s, i, n=1):
        s[i] += n

    @staticmethod
    def kill_off(s, i):
        s[i] += DISMISS

    # ---- layers ----------------------------------------------------------

    def layer_dead(self, x, s):
        """AI_Basic, in feature space: a move that provably does nothing.

        No damage, no landing chance, no stat effect, not a heal. This is the
        column-wise statement of `BT.dead_move`, and it is the layer worth the
        most: the state-space version alone took the 90th-percentile battle
        from 300 turns to 40 by refusing to hit a Ghost with Tackle.
        """
        for i in range(NMOVES):
            if not self.present(x, i):
                self.kill_off(s, i)
                continue
            if (self.move(x, i, D_CUR) == 0 and self.move(x, i, STATUS) == 0
                    and not self.is_stat_move(x, i)
                    and self.move(x, i, HEAL) == 0):
                self.kill_off(s, i)

    def layer_kill(self, x, s):
        """AI_Risky: take the kill. Certain beats merely expected."""
        for i in range(NMOVES):
            if self.move(x, i, CERTAIN_KO) > 0:
                self.enc(s, i, 5)
            elif self.move(x, i, EXPECT_KO) > 0:
                self.enc(s, i, 4)

    def layer_aggressive(self, x, s):
        """AI_Aggressive: discourage every damaging move but the strongest."""
        dmg = [self.move(x, i, D_CUR) if self.present(x, i) else 0.0
               for i in range(NMOVES)]
        best = max(dmg)
        if best <= 0:
            return
        for i in range(NMOVES):
            if dmg[i] > 0 and dmg[i] < best:
                self.dis(s, i, 1)

    def layer_accuracy(self, x, s):
        """Coverage and reliability beat raw expected damage.

        §"The sleep window" measured the good model hitting hardest on only
        33.6% of free turns and still winning, which is this: an 85%% move that
        lands is worth more than a 55%% move with a bigger number.
        """
        for i in range(NMOVES):
            if not self.present(x, i) or self.move(x, i, HEAL) > 0:
                continue
            acc = self.move(x, i, ACC)
            if 0 < acc < 0.72:                 # below ~185/255
                self.dis(s, i, 1)

    def layer_setup(self, x, s):
        """The HP ladder, a cap test, and diminishing returns."""
        hp = x[MY_HP]
        rung = next(d for t, d in self.HP_LADDER if hp >= t)
        # a foe on a clock is losing whether or not we attack, so the turn a
        # boost costs is a turn it was going to lose anyway
        clock = x[FOE_SLP] > 0 or x[FOE_OTH] > 0
        my_off = max(x[MY_STAGES[0]], x[MY_STAGES[2]])   # attack, special
        my_off_min = min(x[MY_STAGES[0]], x[MY_STAGES[2]])
        foe_low = min(x[j] for j in FOE_STAGES)
        # Every stage we have already raised, across all four visible columns.
        # Keying the cap on OFF_UP alone let a purely defensive boost run
        # forever: Brock's Geodude has Tackle and Defense Curl, Defense Curl
        # scored 18 against Tackle's 20 on every turn, and it curled to +5 and
        # beyond without ever attacking. `banked_any` is what stops that.
        banked_any = sum(max(0, int(round((x[j] - NEUTRAL) / STEP)))
                         for j in MY_STAGES)

        for i in range(NMOVES):
            if not self.present(x, i) or not self.is_stat_move(x, i):
                continue

            # cap: a move that cannot move a stage is dead. Column 7 fires for
            # Attack *or* Special without saying which, so the self-boost test
            # has to be conservative - dismiss only when both are pinned.
            if self.move(x, i, OFF_UP) > 0 and my_off_min >= CAP_HI:
                self.kill_off(s, i)
                continue
            # A self-boost of any kind stops being worth a turn once we have
            # banked enough. Defensive boosts need this more than offensive
            # ones, not less: they do not shorten the fight at all, so nothing
            # downstream ever makes them stop.
            if (self.move(x, i, OFF_UP) > 0 or self.move(x, i, OTHER_UP) > 0) \
                    and banked_any >= self.MAX_BANKED:
                self.dis(s, i, 3 + (banked_any - self.MAX_BANKED))
            if self.move(x, i, FOE_DOWN) > 0 and foe_low <= CAP_LO:
                self.kill_off(s, i)
                continue

            if rung < 0 and clock:
                self.enc(s, i, -rung + 1)      # full crystal ".greatly_encourage"
            elif rung < 0:
                self.enc(s, i, -rung)
            else:
                self.dis(s, i, rung)

            # diminishing returns, and a hard stop once enough is banked. The
            # stage columns are the learnable stand-in for crystal's turn gate.
            dropped = int(round((NEUTRAL - foe_low) / STEP))
            if self.move(x, i, FOE_DOWN) > 0 and dropped >= self.MAX_BANKED:
                self.dis(s, i, 3 + (dropped - self.MAX_BANKED))

            # never spend a turn boosting when the foe is nearly dead: kill it
            if x[FOE_HP] < 0.25:
                self.dis(s, i, 2)

    def layer_cash(self, x, s):
        """Once a boost is banked, spend it: encourage the strongest attack.

        `converted` is the metric this exists for - a boost the Pokemon never
        cashes is a wasted turn with a stat change attached. Both operands are
        features (the stage columns and the per-move damage ratio), so unlike
        the multi-turn plan the MCTS teacher carries, this one is representable.
        """
        # Only our own banked offence, and only once we have stopped boosting.
        # Keying it on foe stat *drops* as well made it fire after a single
        # Leer - which is on half the early roster - so the strongest attack
        # permanently outscored putting the foe to sleep, and sleep-window
        # setup went to zero. A drop is not a boost we are holding.
        # Any banked stage counts, not just offensive ones. A Pokemon that has
        # spent its turns raising Defence still has to win the fight, and
        # keying this on Attack/Special alone meant a defensive booster never
        # reached the point where the teacher told it to start attacking.
        banked = sum(max(0, int(round((x[j] - NEUTRAL) / STEP)))
                     for j in MY_STAGES)
        if banked < self.MAX_BANKED:
            return
        dmg = [self.move(x, i, D_CUR) if self.present(x, i) else 0.0
               for i in range(NMOVES)]
        best = max(dmg)
        if best <= 0:
            return
        for i in range(NMOVES):
            if dmg[i] >= best:
                self.enc(s, i, 2)

    def layer_status(self, x, s):
        """AI_Status, plus the encouragement crystal only gives with Dream Eater.

        Sleep is far stronger in Gen 1 than in Gen 2 - no turn-one wake-up - so
        a landing status move on a healthy, unstatused foe is worth a turn.
        The features cannot say *which* status this move inflicts, so this
        cannot prefer sleep over paralysis; it can only prefer statusing to not.
        """
        foe_clean = x[FOE_SLP] == 0 and x[FOE_PAR] == 0 and x[FOE_OTH] == 0
        for i in range(NMOVES):
            if not self.present(x, i):
                continue
            ch = self.move(x, i, STATUS)
            if ch <= 0:
                continue
            if not foe_clean:
                self.kill_off(s, i)            # nothing lands on a statused foe
                continue
            if ch >= 0.5 and x[FOE_HP] >= 0.45:
                # a landing status buys a whole turn, so it has to outrank the
                # `cash` nudge on the strongest attack rather than tie with it
                self.enc(s, i, 3)
            elif ch >= 0.5:
                self.enc(s, i, 1)

    def layer_heal(self, x, s):
        """Heal when it buys back a real fraction, not at full HP."""
        hp = x[MY_HP]
        for i in range(NMOVES):
            if not self.present(x, i) or self.move(x, i, HEAL) <= 0:
                continue
            if hp >= 0.75:
                self.kill_off(s, i)
            elif hp < 0.40:
                self.enc(s, i, 3)
            else:
                self.enc(s, i, 1)

    # ---- decision --------------------------------------------------------

    def score_features(self, x):
        s = [BASE_SCORE] * NMOVES
        for name in self.layers:
            getattr(self, 'layer_' + name)(x, s)
        return s

    def choose(self, side, other, rng):
        """The only state access is building the student's own input vector."""
        x = NF.extract(side, other)
        n = len(side.cur['moves'])
        s = self.score_features(x)
        best, bv = 0, None
        for i in range(n):
            if bv is None or s[i] < bv:
                best, bv = i, s[i]
        return best


class FeatureTeacherNoSetup(FeatureTeacher):
    """Ablation: the same teacher with the setup layer removed."""

    label = 'feature teacher, no setup'
    DEFAULT_LAYERS = ('dead', 'kill', 'aggressive', 'accuracy', 'status',
                      'heal')


BRAINS = {
    'feature': FeatureTeacher,
    'feature_nosetup': FeatureTeacherNoSetup,
}
