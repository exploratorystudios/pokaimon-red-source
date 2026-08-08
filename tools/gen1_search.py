"""Maximin battle search for the gen-1 trainer AI, on top of the validated
host-side damage oracle (tools/gen1_damage.py).

One ply = one turn, in which both sides choose simultaneously. Because neither
side's stats change during the search (no stat stages yet), every damage value
is constant across the whole tree: we precompute one number per move up front
and the tree collapses to HP arithmetic. That is the same structure the
on-hardware version would use.

Simultaneous moves are handled as maximin - the enemy assumes the player will
answer with whatever hurts the enemy most. That is conservative but sound, and
unlike minimax it does not pretend the game is turn-based.

Not modelled yet: stat stages, status conditions, crits, damage variance,
multi-turn moves, and non-healing status moves (which score as zero damage).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_damage as G

HEAL_EFFECT = 56
REST = G.MOVES['REST']
WIN, LOSS = 1000.0, -1000.0
# how much the enemy values its own survival relative to damage dealt
SURVIVAL_WEIGHT = 0.4


def expected_damage(move_rec, attacker, defender):
    """Accuracy-weighted expected damage for one move, via the oracle.

    Uses ai_damage_estimate, not the raw CalculateDamage chain, so fixed-damage
    moves (Seismic Toss, Night Shade) report what they actually deal.
    """
    dmg = G.ai_damage_estimate(
        move_rec, attacker['level'], attacker['atk'], attacker['spc'],
        defender['dfn'], defender['spc'],
        tuple(attacker['types']), tuple(defender['types']))
    return dmg * move_rec['acc'] // 255


def _profile(mon, foe, movetable):
    """Per-move (damage, is_heal, is_rest) for one side."""
    out = []
    for name in mon['moves']:
        rec = movetable[G.MOVES[name]]
        heal = rec['effect'] == HEAL_EFFECT
        out.append((expected_damage(rec, mon, foe), heal, rec['num'] == REST))
    return out


class Search:
    def __init__(self, enemy, player, movetable, depth=3):
        self.emax = enemy['maxhp']
        self.pmax = player['maxhp']
        self.depth = depth
        self.e = _profile(enemy, player, movetable)
        self.p = _profile(player, enemy, movetable)
        # ties go to the enemy; real gen 1 breaks speed ties randomly
        self.enemy_first = enemy.get('spe', 0) >= player.get('spe', 0)
        # best damage per turn each way, used to score positions in turns
        self.best_e = max([d for d, _, _ in self.e] + [1])
        self.best_p = max([d for d, _, _ in self.p] + [1])

    def _act(self, hp, hpmax, sleep, prof, foe_hp):
        """One side takes its turn. Returns (own_hp, own_sleep, foe_hp).

        A sleeping combatant loses the turn instead of acting - without this the
        search treats Rest as a free full heal and will Rest forever.
        """
        if sleep > 0:
            return hp, sleep - 1, foe_hp
        dmg, heal, rest = prof
        if heal:
            if rest:
                hp, sleep = hpmax, 2       # Rest costs the next two turns
            else:
                hp = min(hpmax, hp + hpmax // 2)
        else:
            foe_hp -= dmg
        return hp, sleep, foe_hp

    def _resolve(self, ehp, php, es, ps, ei, pi):
        if self.enemy_first:
            ehp, es, php = self._act(ehp, self.emax, es, self.e[ei], php)
            if php > 0:
                php, ps, ehp = self._act(php, self.pmax, ps, self.p[pi], ehp)
        else:
            php, ps, ehp = self._act(php, self.pmax, ps, self.p[pi], ehp)
            if ehp > 0:
                ehp, es, php = self._act(ehp, self.emax, es, self.e[ei], php)
        return ehp, php, es, ps

    def _eval(self, ehp, php, depth):
        """Continuous, so losing lines are still ranked by how much they hurt.

        Damage dealt is the primary term; staying alive is worth less, and only
        because it buys more turns of attacking. A flat win/lose value here
        makes the search stall (Rest postpones the loss past the horizon) or go
        arbitrary (every move ties when all lines lose).

        Scored in turns, which makes it scale-free. Measuring HP as a fraction
        of each side's own maximum is wrong: against a high-HP opponent a point
        of damage looks negligible beside a point of self-healing, and the
        search stalls. Turns-to-kill against turns-survived puts both on one
        axis, so healing only wins when the turns it buys beat the turns it costs.
        """
        if php <= 0:
            return 100.0 + depth        # winning dominates; sooner is better
        turns_to_kill = php / self.best_e
        turns_survived = 0.0 if ehp <= 0 else ehp / self.best_p
        return -turns_to_kill + SURVIVAL_WEIGHT * turns_survived

    def _node(self, ehp, php, es, ps, depth):
        if php <= 0 or ehp <= 0 or depth == 0:
            return self._eval(ehp, php, depth)
        best = LOSS - 1
        for ei in range(len(self.e)):
            worst = WIN + 1
            for pi in range(len(self.p)):
                e2, p2, es2, ps2 = self._resolve(ehp, php, es, ps, ei, pi)
                v = self._node(e2, p2, es2, ps2, depth - 1)
                if v < worst:
                    worst = v
                if worst <= best:
                    break          # this enemy move is already no better
            if worst > best:
                best = worst
        return best

    def move_values(self, ehp, php, es=0, ps=0):
        """Maximin value of each of the enemy's moves, in search order."""
        vals = []
        for ei in range(len(self.e)):
            worst = WIN + 1
            for pi in range(len(self.p)):
                e2, p2, es2, ps2 = self._resolve(ehp, php, es, ps, ei, pi)
                v = self._node(e2, p2, es2, ps2, self.depth - 1)
                if v < worst:
                    worst = v
            # tie-break toward damage: when every line looks identical (e.g. we
            # are KOed before acting) the choice still matters, because misses
            # and damage variance mean we may survive after all
            vals.append(worst + 1e-6 * self.e[ei][0])
        return vals

    def best_move(self, ehp, php, es=0, ps=0):
        """Returns (index, value) of the enemy's best move by maximin."""
        vals = self.move_values(ehp, php, es, ps)
        best_i = max(range(len(vals)), key=lambda i: vals[i])
        return best_i, vals[best_i]


def choose(enemy, player, movetable, depth=3):
    """Index into enemy['moves'] of the move the search prefers."""
    s = Search(enemy, player, movetable, depth)
    return s.best_move(enemy['hp'], player['hp'],
                       enemy.get('sleep', 0), player.get('sleep', 0))[0]
