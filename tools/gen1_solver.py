"""Exact solver for a fixed gen-1 matchup.

Depth-limited search needs a hand-written evaluation function, and that is where
the bugs live: a badly scaled eval makes the search stall (Rest postpones the
loss past the horizon) or go arbitrary (every move ties when all lines lose).

Because damage is fixed within a matchup, the reachable state graph is small
(hundreds to ~16k states), so we can skip search entirely: enumerate every
reachable state and solve the game exactly by value iteration. Each state is a
zero-sum matrix game between the two simultaneous move choices, solved for its
Nash value - not maximin, which assumes the player sees your choice and is
therefore systematically too timid.

There is no evaluation function and no tuned weights. The only inputs are the
payoffs: +1 if the player faints, -1 if the enemy faints.

State: (enemy hp, player hp, enemy sleep, player sleep).
"""
import os
import sys

import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_damage as G
import gen1_search as S

WIN, LOSE, DRAW = 1.0, -1.0, 0.0


def solve_zero_sum(M):
    """Exact Nash value and row strategy for a zero-sum game (row maximises)."""
    M = np.asarray(M, dtype=float)
    n, m = M.shape
    row_min = M.min(axis=1)
    maximin = row_min.max()
    minimax = M.max(axis=0).min()
    if abs(maximin - minimax) < 1e-12:          # pure saddle point
        x = np.zeros(n)
        x[int(row_min.argmax())] = 1.0
        return maximin, x
    shift = M.min() - 1.0                        # keep the LP strictly positive
    A = M - shift
    c = np.zeros(n + 1)
    c[-1] = -1.0                                 # maximise v
    A_ub = np.hstack([-A.T, np.ones((m, 1))])    # v <= sum_i x_i A[i][j] for all j
    b_ub = np.zeros(m)
    A_eq = np.zeros((1, n + 1))
    A_eq[0, :n] = 1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * n + [(None, None)], method='highs')
    if not res.success:
        x = np.zeros(n)
        x[int(row_min.argmax())] = 1.0
        return maximin, x
    return res.x[n] + shift, res.x[:n]


def _outcomes(mon, foe, movetable, buckets, model_accuracy):
    """Per-move [(prob, damage)] plus its heal/rest flags."""
    out = []
    for name in mon['moves']:
        rec = movetable[G.MOVES[name]]
        dist = G.damage_outcomes(
            rec, mon['level'], mon['atk'], mon['spc'], foe['dfn'], foe['spc'],
            tuple(mon['types']), tuple(foe['types']),
            buckets=buckets, model_accuracy=model_accuracy)
        heal = rec['effect'] == S.HEAL_EFFECT
        out.append((dist, heal, rec['num'] == S.REST))
    return out


class MatchupSolver:
    """Exact solver. With buckets=1 and model_accuracy=False the transitions are
    deterministic; otherwise each action pair leads to a distribution over next
    states and the Bellman update takes the expectation over them."""

    def __init__(self, enemy, player, movetable, gamma=0.97,
                 buckets=1, model_accuracy=False, max_states=400_000,
                 team_mode=False, entry_states=False):
        self.search = S.Search(enemy, player, movetable, 1)   # speed order, profiles
        self.gamma = gamma
        # team_mode: this mon is one of several, so fainting is not a loss - it
        # is scored by how much of the player's HP it removed first. Without
        # this the payoff is a pure duel, and a mon that cannot win will stall
        # forever, because discounting makes a delayed -1 strictly better than
        # an immediate one.
        self.team_mode = team_mode
        self.entry_states = entry_states
        self.max_states = max_states
        self.e_out = _outcomes(enemy, player, movetable, buckets, model_accuracy)
        self.p_out = _outcomes(player, enemy, movetable, buckets, model_accuracy)
        self.emax, self.pmax = enemy['maxhp'], player['maxhp']
        self.na, self.nb = len(self.e_out), len(self.p_out)
        self.nk_e = max(len(d) for d, _, _ in self.e_out)
        self.nk_p = max(len(d) for d, _, _ in self.p_out)
        self.start = (enemy['hp'], player['hp'],
                      enemy.get('sleep', 0), player.get('sleep', 0))
        self._build_joint()
        self._enumerate()

    def _build_joint(self):
        """Joint outcome probabilities, shape (na, nb, K)."""
        K = self.nk_e * self.nk_p
        probs = np.zeros((self.na, self.nb, K))
        table = np.zeros((self.na, self.nb, K, 2), dtype=np.int32)
        for ei, (de, _, _) in enumerate(self.e_out):
            for pi, (dp, _, _) in enumerate(self.p_out):
                k = 0
                for pe, dmg_e in de:
                    for pp, dmg_p in dp:
                        probs[ei, pi, k] = pe * pp
                        table[ei, pi, k] = (dmg_e, dmg_p)
                        k += 1
        self.probs = probs
        self.dmg_table = table
        # plain python copies: _enumerate indexes these millions of times and
        # numpy scalar indexing dominates the runtime otherwise
        self.dmg_list = [[[ (int(table[a, b, k, 0]), int(table[a, b, k, 1]))
                            for k in range(K)]
                          for b in range(self.nb)] for a in range(self.na)]
        self.prob_list = [[[float(probs[a, b, k]) for k in range(K)]
                           for b in range(self.nb)] for a in range(self.na)]
        self.e_flags = [(h, r) for _, h, r in self.e_out]
        self.p_flags = [(h, r) for _, h, r in self.p_out]
        self.K = K

    def _act(self, hp, hpmax, sleep, dmg, heal, rest, foe_hp):
        if sleep > 0:
            return hp, sleep - 1, foe_hp
        if heal:
            if rest:
                return hpmax, 2, foe_hp
            return min(hpmax, hp + hpmax // 2), sleep, foe_hp
        return hp, sleep, foe_hp - dmg

    def _step(self, st, ei, pi, k):
        ehp, php, es, ps = st
        dmg_e, dmg_p = self.dmg_list[ei][pi][k]
        e_heal, e_rest = self.e_flags[ei]
        p_heal, p_rest = self.p_flags[pi]
        if self.search.enemy_first:
            ehp, es, php = self._act(ehp, self.emax, es, dmg_e, e_heal, e_rest, php)
            if php > 0:
                php, ps, ehp = self._act(php, self.pmax, ps, dmg_p, p_heal, p_rest, ehp)
        else:
            php, ps, ehp = self._act(php, self.pmax, ps, dmg_p, p_heal, p_rest, ehp)
            if ehp > 0:
                ehp, es, php = self._act(ehp, self.emax, es, dmg_e, e_heal, e_rest, php)
        return (max(0, int(ehp)), max(0, int(php)), int(es), int(ps))

    def _enumerate(self):
        # In a team battle a fresh Pokemon arrives at full HP against an
        # already-damaged opponent. That combination is unreachable inside a
        # single 1v1 game - the enemy only takes damage on turns the player does
        # too - so enumerating from (full, full) alone leaves those states out of
        # the index and the policy silently falls back. Seed every entry state.
        seeds = [self.start]
        if self.entry_states:
            seeds += [(e, self.pmax, 0, 0) for e in range(1, self.emax + 1)]
            seeds += [(self.emax, p, 0, 0) for p in range(1, self.pmax + 1)]
        index = {}
        order = []
        stack = []
        for st in seeds:
            if st not in index:
                index[st] = len(order)
                order.append(st)
                stack.append(st)
        self.truncated = False
        while stack:
            st = stack.pop()
            if st[0] <= 0 or st[1] <= 0:
                continue
            for ei in range(self.na):
                for pi in range(self.nb):
                    for k in range(self.K):
                        if self.prob_list[ei][pi][k] == 0.0:
                            continue
                        nxt = self._step(st, ei, pi, k)
                        if nxt not in index:
                            if len(order) >= self.max_states:
                                self.truncated = True
                                continue
                            index[nxt] = len(order)
                            order.append(nxt)
                            stack.append(nxt)
        self.states = order
        self.index = index
        n = len(order)
        self.succ = np.zeros((n, self.na, self.nb, self.K), dtype=np.int32)
        self.terminal = np.full(n, np.nan)
        for si, st in enumerate(order):
            if st[1] <= 0:
                self.terminal[si] = WIN          # player fainted
            elif st[0] <= 0:
                if self.team_mode:
                    # credit the chip damage: -1 if the player is untouched,
                    # approaching +1 if the player is nearly dead
                    self.terminal[si] = 2.0 * (1.0 - st[1] / self.pmax) - 1.0
                else:
                    self.terminal[si] = LOSE     # enemy fainted
            if not np.isnan(self.terminal[si]):
                self.succ[si] = si
                continue
            for ei in range(self.na):
                for pi in range(self.nb):
                    for k in range(self.K):
                        if self.prob_list[ei][pi][k] == 0.0:
                            self.succ[si, ei, pi, k] = si
                            continue
                        self.succ[si, ei, pi, k] = index.get(
                            self._step(st, ei, pi, k), si)

    def _expected(self, V):
        """Bellman matrix per state: expectation over joint outcomes."""
        return self.gamma * np.einsum('sabk,abk->sab', V[self.succ], self.probs)

    def solve(self, tol=1e-7, max_sweeps=1500):
        n = len(self.states)
        V = np.where(np.isnan(self.terminal), DRAW, self.terminal)
        term = ~np.isnan(self.terminal)
        lp_calls = 0
        for sweep in range(max_sweeps):
            M = self._expected(V)                          # (n, na, nb)
            row_min = M.min(axis=2)
            maximin = row_min.max(axis=1)
            minimax = M.max(axis=1).min(axis=1)
            Vn = maximin.copy()
            mixed = np.where(np.abs(maximin - minimax) > 1e-12)[0]
            for si in mixed:
                if term[si]:
                    continue
                Vn[si] = solve_zero_sum(M[si])[0]
                lp_calls += 1
            Vn[term] = self.terminal[term]
            delta = np.max(np.abs(Vn - V))
            V = Vn
            if delta < tol:
                break
        self.V = V
        self.sweeps = sweep + 1
        self.lp_calls = lp_calls
        return V

    def policy(self, st=None):
        """Nash mixed strategy and value for one state (default: the start)."""
        st = st or self.start
        si = self.index[st]
        M = self.gamma * np.einsum('abk,abk->ab', self.V[self.succ[si]], self.probs)
        value, x = solve_zero_sum(M)
        return x, value

    def best_action(self, st=None):
        x, value = self.policy(st)
        return int(np.argmax(x)), x, value

    def move_values(self, st=None):
        """Q-value of each of the enemy's moves in a state.

        The value of playing action a while the player plays its equilibrium
        strategy - not the row minimum, which would score every move against a
        different (worst-case) reply and so is not a consistent ranking.
        These are the regression targets for a learned policy: unlike the argmax
        they carry signal in every state, not just the ones where the best move
        changes.
        """
        st = st or self.start
        si = self.index[st]
        M = self.gamma * np.einsum('abk,abk->ab', self.V[self.succ[si]], self.probs)
        _, y = solve_zero_sum(-M.T)          # the player's Nash strategy
        return (M @ y).tolist()

    def player_policy(self, st=None):
        """The *player's* Nash strategy for a state.

        Every matrix game has two optimal strategies and we were only ever using
        one. The minimising player's strategy is the maximiser's of the negated,
        transposed game - so an optimal opponent costs no extra machinery, and
        it removes the mismatch where the solver assumes a Nash opponent but is
        then evaluated against a greedy one.
        """
        st = st or self.start
        si = self.index[st]
        M = self.gamma * np.einsum('abk,abk->ab', self.V[self.succ[si]], self.probs)
        value, y = solve_zero_sum(-M.T)
        return y, -value


def _demo():
    movetable = G.load_move_table(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     'pokered.gbc'))
    T = G.TYPES

    def mon(types, level, hp, atk, dfn, spc, spe, moves):
        return dict(types=(T[types[0]], T[types[1]]), level=level, hp=hp, maxhp=hp,
                    atk=atk, dfn=dfn, spc=spc, spe=spe, moves=moves, sleep=0)

    # the healing race: straight damage loses, interleaving Recover wins
    chansey = mon(('NORMAL', 'NORMAL'), 50, 250, 30, 45, 70, 90,
                  ['RECOVER', 'SEISMIC_TOSS', 'SING', 'LEER'])
    machamp = mon(('FIGHTING', 'FIGHTING'), 50, 200, 130, 110, 85, 80,
                  ['KARATE_CHOP', 'BODY_SLAM', 'LEER', 'SEISMIC_TOSS'])

    import time
    t0 = time.time()
    solver = MatchupSolver(chansey, machamp, movetable)
    build = time.time() - t0
    t0 = time.time()
    solver.solve()
    solve_t = time.time() - t0
    idx, mix, value = solver.best_action()

    print(f'reachable states : {len(solver.states):,}')
    print(f'enumerate        : {build:.2f}s')
    print(f'value iteration  : {solve_t:.2f}s ({solver.sweeps} sweeps, '
          f'{solver.lp_calls} LP solves)')
    print(f'game value       : {value:+.4f}   (+1 = enemy wins, -1 = enemy loses)')
    print(f'enemy damages    : {[d for d, _, _ in solver.search.e]}')
    print('Nash strategy at full HP:')
    for i, m in enumerate(chansey['moves']):
        print(f'   {m:14} {mix[i]:6.1%}')
    print(f'-> plays {chansey["moves"][idx]}')

    # and once it is hurt
    hurt = (60, 200, 0, 0)
    if hurt in solver.index:
        i2, mix2, v2 = solver.best_action(hurt)
        print(f'at 60/250 HP -> {chansey["moves"][i2]} (value {v2:+.4f})')


if __name__ == '__main__':
    _demo()
