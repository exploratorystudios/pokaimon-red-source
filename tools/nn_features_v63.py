"""Feature extraction for the learned policy.

Single source of truth: the trainer, the dataset generator and (eventually) the
assembly implementation must all agree exactly. A mismatch here degrades
accuracy silently and looks like a bad model rather than a bad feature pipeline,
so this lives in one place and gets its own differential test.

Everything is a ratio in roughly [0, 1.5], so the policy transfers across level
and stat scales instead of memorising particular Pokemon.

Layout (60 features):
    0..39   4 moves x 10: damage vs remaining HP, damage vs full bar,
            certain KO, likely KO, accuracy, is-heal, status chance,
            self-offence-up, self-other-up, foe-stat-down
    40..42  incoming threat: vs remaining HP, vs full bar, lethal-now
    43,44   own / foe HP fraction
    34..39  own then foe status: asleep, paralysed, other
    40..47  own then foe stat stages (atk, def, spc, spe), normalised
    48      does our side move first
    49,50   own / foe Pokemon remaining
    51      best bench matchup relative to the current one

Output head is 4 moves + MAX_SWITCH slots, sized up front: retrofitting an
output head is worse than retrofitting inputs.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT
import gen1_damage as G
import gen1_stages as SG
import gen1_status as ST

NMOVES = 4
MAX_SWITCH = 2
NOUT = NMOVES + MAX_SWITCH
PER_MOVE = 10
NFEAT = NMOVES * PER_MOVE + 23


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
        worst = min(d for _, d in dist)
        chance, _ = ST.landing_chance(rec, foe['status'], tuple(foe['types']))
        # stat effects, properly represented. The previous single flag only
        # fired for self-boosts to Attack/Special, so Screech, Growl, Leer,
        # Agility, Sand-Attack and String Shot were indistinguishable from a
        # move that does nothing - 22% of the teacher's choices were invisible,
        # and no amount of capacity could recover them.
        eff = SG.stat_effect(rec)
        off_up = other_up = foe_down = 0.0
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
        s = m['status']
        return [1.0 if s == ST.SLEEP else 0.0,
                1.0 if s == ST.PARALYSIS else 0.0,
                1.0 if s in (ST.POISON, ST.BURN, ST.FREEZE) else 0.0]

    def stage_bits(m):
        st = m.get('stages', {})
        return [st.get(k, 0) / 6.0 for k in (SG.ATTACK, SG.DEFENSE,
                                             SG.SPECIAL, SG.SPEED)]

    bench = [side.mons[i] for i in side.alive() if i != side.active]
    cur_ratio = _matchup(me, foe)
    best_bench = max((_matchup(b, foe) for b in bench), default=cur_ratio)

    # how hard the opponent hits us. Without this the policy cannot tell a safe
    # turn from a lethal one, which is the information every setup, heal and
    # switch decision actually turns on - and the residual disagreement with the
    # teacher was concentrated exactly there.
    inc = incoming(me, foe)
    f += [_clip(inc / max(1, me['hp'])),        # fraction of what we have left
          _clip(inc / max(1, me['maxhp'])),     # fraction of our full bar
          1.0 if inc >= me['hp'] and inc > 0 else 0.0]   # they can kill us now

    f += [me['hp'] / me['maxhp'], foe['hp'] / foe['maxhp']]
    f += status_bits(me) + status_bits(foe)
    f += stage_bits(me) + stage_bits(foe)
    f += [1.0 if BT.effective_speed(me) >= BT.effective_speed(foe) else 0.0]
    f += [len(side.alive()) / 3.0, len(other.alive()) / 3.0]
    f += [_clip(best_bench / max(1e-6, cur_ratio), 3.0) / 3.0]
    return f


def action_index(side, act):
    """Map an action onto a fixed output slot.

    Switch targets are indexed by bench position, not by team slot, so the head
    means the same thing regardless of which Pokemon happens to be active.
    """
    if not isinstance(act, tuple):
        return act if act < NMOVES else None
    bench = [i for i in range(len(side.mons)) if i != side.active]
    if act[1] not in bench:
        return None
    pos = bench.index(act[1])
    return NMOVES + pos if pos < MAX_SWITCH else None


def action_for_index(side, idx):
    if idx < NMOVES:
        return idx if idx < len(side.cur['moves']) else None
    bench = [i for i in range(len(side.mons)) if i != side.active]
    pos = idx - NMOVES
    if pos >= len(bench):
        return None
    slot = bench[pos]
    return ('switch', slot) if side.mons[slot]['hp'] > 0 else None
