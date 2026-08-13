"""A teacher that plays the move the game theory says to play.

Measured against exact Nash on 460 move-only decisions, the MCTS teacher that
generates every label in this project agreed with optimal play 15.0% of the
time - below chance - while a three-line greedy heuristic managed 97.0%. The
mechanism is visible in a single position: a Staryu choosing between Tackle
(5.7 expected damage) and Water Gun (27.2) gets rollout values of 0.910 and
0.955, because both win, and the search splits its visits 42/58. It cannot tell
them apart, and more iterations only samples that indifference more finely.

`gen1_solver.MatchupSolver` has no such problem. It enumerates the reachable
states of a fixed matchup and solves it exactly - no evaluation function, no
tuned weights, +1/-1 on a faint - and `solver_coverage.py` measured 100% of 841
real matchups solvable, median 287 states early and 2,019 late, well under a
second each and cached per matchup.

So the moves come from the solver. Switching is the part it cannot express: a
`MatchupSolver` is one matchup, and a switch leaves it. The value of switching
is approximated by solving the matchup the switch would create, charging the
incoming Pokemon one free hit from the foe on the way in. That is a model, not
a theorem, and it is the weakest joint in this teacher - `oracle_eval.py
--include-switches` is what measures whether it holds up.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
import gen1_damage as G
import gen1_solver as SV

MT = None
BUCKETS, MODEL_ACC, MAX_STATES = 3, True, 600_000

# One cache per process, not per brain. Generation builds a fresh brain for
# every battle, and a per-brain cache would re-solve the same trainer matchup
# on every fight it appears in - the cost measured in solver_coverage.py is
# per *matchup*, and only if it is actually shared.
_CACHE = {}


def _mt():
    global MT
    if MT is None:
        MT = BT.MOVETABLE
    return MT


def _key(mon, foe):
    """Everything that changes the game tree, including stat stages.

    Stages alter effective stats, so a matchup under a Screech is a different
    game from the same two Pokemon fresh. Leaving them out of the key returned
    a solver built for the wrong game and did it silently.
    """
    def side(m):
        st = m.get('stages') or {}
        return (tuple(m['moves']), m['maxhp'], m['atk'], m['dfn'], m['spc'],
                m['spe'], tuple(m['types']), m['level'],
                tuple(sorted(st.items())))
    return side(mon), side(foe)


class SolverBrain:
    """Exact play for the move decision; a solved approximation for switches."""

    label = 'exact solver'

    def __init__(self, fallback=None, switch_cost=True, cache=None):
        self.cache = _CACHE if cache is None else cache
        self.fallback = fallback
        self.switch_cost = switch_cost
        self.solved = self.fell_back = 0

    # ---- solver access -------------------------------------------------
    def _solver(self, enemy, player):
        k = _key(enemy, player)
        if k not in self.cache:
            try:
                s = SV.MatchupSolver(dict(enemy, hp=enemy['maxhp'], sleep=0),
                                     dict(player, hp=player['maxhp'], sleep=0),
                                     _mt(), buckets=BUCKETS,
                                     model_accuracy=MODEL_ACC,
                                     max_states=MAX_STATES, team_mode=True)
                if s.truncated:
                    self.cache[k] = None
                else:
                    s.solve()
                    self.cache[k] = s
            except Exception:
                self.cache[k] = None
        return self.cache[k]

    @staticmethod
    def _state(enemy, player):
        return (enemy['hp'], player['hp'], enemy.get('sleep', 0),
                player.get('sleep', 0))

    def move_values(self, enemy, player):
        """Q per move, or None when this matchup or state is out of reach."""
        s = self._solver(enemy, player)
        if s is None:
            return None
        st = self._state(enemy, player)
        if st not in s.index:
            return None
        return s.move_values(st)

    def position_value(self, enemy, player):
        s = self._solver(enemy, player)
        if s is None:
            return None
        st = self._state(enemy, player)
        if st not in s.index:
            return None
        _, v = s.policy(st)
        return float(v)

    def switch_value(self, incoming, foe):
        """Value of the matchup a switch would create.

        The incoming Pokemon eats one hit on the way in, which is what makes a
        switch cost something. Without it every unfavourable matchup looks
        escapable for free and the teacher switches on almost every turn - the
        exact failure the shipped policy already had.
        """
        mon = dict(incoming, stages=dict(incoming.get('stages') or {}))
        if self.switch_cost:
            inc = max((BT.expected_damage(_mt()[G.MOVES[mv]], foe, mon)
                       for mv in foe['moves']), default=0.0)
            mon['hp'] = max(1, int(round(mon['hp'] - inc)))
            if mon['hp'] <= 1 and inc >= incoming['hp']:
                return -1.0            # it faints on entry; nothing to solve
        return self.position_value(mon, foe)

    # ---- brain interface ----------------------------------------------
    def actions(self, side, other):
        return BT.legal_actions(side, True)

    @property
    def allow_switch(self):
        return True

    def scores(self, side, other):
        """(score per legal action, actions) on one comparable value scale.

        Moves are scored by their exact Q in the current matchup; switches by
        the value of the matchup they create. Both are solver values for the
        same side, so they can be compared directly.
        """
        acts = self.actions(side, other)
        me, foe = side.cur, other.cur
        qs = self.move_values(me, foe)
        if qs is None:
            return None, acts
        out = []
        for a in acts:
            if isinstance(a, int):
                out.append(qs[a] if a < len(qs) else -1e9)
            else:
                v = self.switch_value(side.mons[a[1]], foe)
                out.append(-1e9 if v is None else v)
        return out, acts

    def choose(self, side, other, rng):
        acts = self.actions(side, other)
        if len(acts) == 1:
            return acts[0]
        vals, acts = self.scores(side, other)
        if vals is None:
            self.fell_back += 1
            if self.fallback is None:
                return acts[0]
            return self.fallback.choose(side, other, rng)
        self.solved += 1
        return acts[int(np.argmax(vals))]

    def visit_policy(self, side, other):
        """A label distribution, in the shape `RecordingBrain` expects.

        The Nash policy was a near-pure strategy in 100% of the decisions
        measured, so a one-hot target on the solver's action is faithful rather
        than a simplification - and it means every recorded row carries full
        confidence instead of the ~45% visit share that made the 0.60 filter
        throw away 84% of the dataset.
        """
        vals, acts = self.scores(side, other)
        if vals is None:
            self.fell_back += 1
            if self.fallback is None:
                return [1.0 / len(acts)] * len(acts), acts
            pick = self.fallback.choose(side, other, None)
            out = [1.0 if a == pick else 0.0 for a in acts]
            if not any(out):
                out = [1.0 / len(acts)] * len(acts)
            return out, acts
        self.solved += 1
        best = int(np.argmax(vals))
        return [1.0 if i == best else 0.0 for i in range(len(acts))], acts

    def reset_tree(self):
        pass
