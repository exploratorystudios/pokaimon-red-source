"""MCTS teacher for gen-1 battles.

Two properties of this game rule out textbook MCTS:

**Simultaneous moves.** Both sides commit in secret each turn, so there is no
"my node / your node" alternation. Vanilla UCT assumes sequential perfect
information and converges to something exploitable here. This uses *decoupled*
bandits - each side keeps its own statistics over its own actions at a node, and
the joint action is whatever the two independently select. That is the standard
treatment (DUCT). Note it converges to a fixed point, not necessarily to a Nash
equilibrium; regret matching would be the stronger choice and is the obvious
upgrade if exploitability turns out to matter.

**Heavy stochasticity.** Damage rolls, accuracy, status landing, sleep duration
and full-paralysis mean one joint action leads to a large distribution of
successors. Enumerating them as chance nodes explodes the tree, so this is
*open-loop*: nodes are keyed by the action sequence, and the stochastic outcome
is resampled on every visit. The statistics therefore average over chance
naturally, which is what we want for expected-value play.

Values are from the enemy's perspective: +1 win, -1 loss, HP differential at the
depth cap.
"""
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT

C_UCB = 1.2
ROLLOUT_DEPTH = 12


def state_signature(E, P):
    """Compact, complete-enough battle state for transpositions.

    HP is bucketed so nearby damage outcomes still share evidence, while the
    active mon, every bench mon, status, sleep counter, and stat stages remain
    distinct. The earlier active-only key could merge positions with entirely
    different viable switches, which is especially harmful in team battles.
    """

    def mon_sig(m):
        stages = m.get('stages', {})
        return (m['name'], m['hp'] * 8 // max(1, m['maxhp']), m['status'],
                m.get('sleep_turns', 0),
                stages.get(0, 0), stages.get(1, 0), stages.get(2, 0),
                stages.get(3, 0), stages.get(4, 0), stages.get(5, 0))

    def side_sig(side):
        return (side.active, tuple(mon_sig(m) for m in side.mons))

    return side_sig(E), side_sig(P)


def _rm_strategy(regret):
    """Regret matching: play each action in proportion to its positive regret."""
    tot = 0.0
    for r in regret:
        if r > 0.0:
            tot += r
    if tot <= 0.0:
        u = 1.0 / len(regret)
        return [u] * len(regret)
    return [(r / tot if r > 0.0 else 0.0) for r in regret]


def _sample(strategy, rng):
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(strategy):
        acc += p
        if r <= acc:
            return i
    return len(strategy) - 1


class Node:
    __slots__ = ('kids', 'ne', 'np', 'we', 'wp', 'n', 'eacts', 'pacts',
                 're', 'rp')

    def __init__(self, eacts, pacts):
        self.eacts, self.pacts = eacts, pacts
        self.ne = [0] * len(eacts)      # visits per enemy action
        self.np = [0] * len(pacts)
        self.we = [0.0] * len(eacts)    # total value per enemy action
        self.wp = [0.0] * len(pacts)
        self.re = [0.0] * len(eacts)    # cumulative regret, for regret matching
        self.rp = [0.0] * len(pacts)
        self.n = 0
        self.kids = {}

    def select(self, rng):
        """Each side runs UCB1 over its own actions, independently."""
        def pick(counts, wins, sign):
            if self.n == 0:
                return rng.randrange(len(counts))
            best, bv = 0, -1e18
            logn = math.log(self.n + 1)
            for i, c in enumerate(counts):
                if c == 0:
                    return i
                v = sign * (wins[i] / c) + C_UCB * math.sqrt(logn / c)
                if v > bv:
                    best, bv = i, v
            return best
        # the player minimises the enemy's value, hence the sign flip
        return pick(self.ne, self.we, 1.0), pick(self.np, self.wp, -1.0)

    def select_enemy(self, rng, prior=None):
        """UCB over the enemy's actions only, optionally biased by a prior.

        With a prior this is PUCT: exploration is steered toward actions a cheap
        heuristic already likes, instead of spreading uniformly over six options
        that a 1000-iteration budget cannot each explore properly.
        """
        if self.n == 0:
            return rng.randrange(len(self.ne))
        best, bv = 0, -1e18
        logn = math.log(self.n + 1)
        for i, c in enumerate(self.ne):
            if c == 0:
                return i
            explore = C_UCB * math.sqrt(logn / c)
            if prior is not None:
                explore *= (0.25 + prior[i])
            v = self.we[i] / c + explore
            if v > bv:
                best, bv = i, v
        return best

    def select_rm(self, rng):
        """Sample from each side's regret-matching strategy.

        UCB is a single-agent rule: it converges on one best action, which in a
        simultaneous-move game is exactly what the opponent learns to punish.
        Regret matching converges to a Nash equilibrium in zero-sum games, so
        the resulting play is mixed where it should be mixed and not
        exploitable by a reply that anticipates it.
        """
        for i, c in enumerate(self.ne):     # try everything once first
            if c == 0:
                return i, _sample(_rm_strategy(self.rp), rng)
        for j, c in enumerate(self.np):
            if c == 0:
                return _sample(_rm_strategy(self.re), rng), j
        return (_sample(_rm_strategy(self.re), rng),
                _sample(_rm_strategy(self.rp), rng))

    def update(self, ei, pi, value):
        self.n += 1
        self.ne[ei] += 1
        self.np[pi] += 1
        self.we[ei] += value
        self.wp[pi] += value

    def update_rm(self, ei, pi, value):
        self.update(ei, pi, value)
        # regret against the current estimate of each action's worth
        se, sp = _rm_strategy(self.re), _rm_strategy(self.rp)
        qe = [self.we[i] / self.ne[i] if self.ne[i] else 0.0
              for i in range(len(self.ne))]
        qp = [-self.wp[i] / self.np[i] if self.np[i] else 0.0
              for i in range(len(self.np))]
        ve = sum(s * q for s, q in zip(se, qe))
        vp = sum(s * q for s, q in zip(sp, qp))
        for i in range(len(self.re)):
            self.re[i] += qe[i] - ve
        for i in range(len(self.rp)):
            self.rp[i] += qp[i] - vp


WIN_DISCOUNT = 0.98     # prefer winning sooner
SELF_HP_WEIGHT = 0.5    # own HP is worth less than progress against the player


def terminal_value(E, P, turns=0):
    """Wins are discounted by how long they took; losses are NOT.

    Discounting both would make a delayed loss strictly better than an immediate
    one, which is an incentive to stall - the same trap that made the 3-ply
    search Rest forever and the first solver payoff stall when behind.
    """
    e, p = len(E.alive()), len(P.alive())
    if p == 0 and e > 0:
        return WIN_DISCOUNT ** turns
    if e == 0 and p > 0:
        return -1.0
    if e == 0 and p == 0:
        return 0.0
    return None


def heuristic_value(E, P):
    """Progress toward winning, not health hoarded.

    Scoring `own HP - their HP` lets the enemy raise its own value by healing
    while making no progress, so the search stalls. Crediting damage dealt and
    discounting damage taken removes the incentive: Rest leaves the first term
    untouched, so it can no longer look like progress.
    """
    def lost(t):
        tot = sum(m['maxhp'] for m in t.mons)
        return 1.0 - sum(m['hp'] for m in t.mons) / max(1, tot)
    return lost(P) - SELF_HP_WEIGHT * lost(E)


def rollout(E, P, rollout_brain, rng, depth=ROLLOUT_DEPTH, turns=0):
    """Play on with a cheap policy. The rollout policy matters: a random one
    makes every line look equally bad and the search learns nothing."""
    for _ in range(depth):
        v = terminal_value(E, P, turns)
        if v is not None:
            return v
        ea = rollout_brain.choose(E, P, rng)
        pa = rollout_brain.choose(P, E, rng)
        turns += 1
        if not BT.step(E, P, ea, pa, rng):
            break
    v = terminal_value(E, P, turns)
    return v if v is not None else heuristic_value(E, P)


class MCTSBrain:
    """Chooses the enemy's action by open-loop decoupled MCTS."""
    label = 'MCTS'

    def __init__(self, iterations=200, rollout_brain=None, allow_switch=True,
                 seed=0, regret_matching=False, rollout_depth=ROLLOUT_DEPTH,
                 opponent_model=False, use_prior=False, state_keyed=False,
                 reuse_tree=False):
        self.iterations = iterations
        self.rollout_brain = rollout_brain
        self.allow_switch = allow_switch
        self.rng = random.Random(seed)
        self.regret_matching = regret_matching
        # depth 0 skips rollouts entirely and scores the leaf statically.
        # rollouts are ~87% of runtime, and iterations are the only lever that
        # reliably buys strength, so trading rollout accuracy for iteration
        # count may be the better deal.
        self.rollout_depth = rollout_depth
        # model the opponent as the policy it actually is, rather than as an
        # adversary optimising against us. Assuming a stronger opponent than
        # reality makes the search play too defensively.
        self.opponent_model = opponent_model
        self.use_prior = use_prior
        self.state_keyed = state_keyed
        # Re-root at the observed successor next turn instead of rebuilding
        # from scratch. This is safe only with a state-aware key.
        self.reuse_tree = reuse_tree and state_keyed
        self._state_nodes = {}

    def reset_tree(self):
        """Forget accumulated search state (call between independent battles)."""
        self._state_nodes.clear()

    def _node_for_state(self, side, other):
        """Return the cached node for a state and whether it was newly created."""
        sig = state_signature(side, other)
        eacts = BT.legal_actions(side, self.allow_switch)
        pacts = BT.legal_actions(other, self.allow_switch)
        node = self._state_nodes.get(sig)
        if node is not None and node.eacts == eacts and node.pacts == pacts:
            return node, False
        node = Node(eacts, pacts)
        self._state_nodes[sig] = node
        return node, True

    def _prior(self, E, P, node):
        """Cheap preference over the enemy's actions, normalised to sum to 1."""
        import gen1_damage as G
        me = E.cur
        vals = []
        for a in node.eacts:
            if isinstance(a, tuple):
                vals.append(0.15)                 # switching is rarely right
            elif a < len(me['moves']):
                rec = BT.MOVETABLE[G.MOVES[me['moves'][a]]]
                d = BT.expected_damage(rec, me, P.cur)
                vals.append(0.15 + d)
            else:
                vals.append(0.0)
        tot = sum(vals) or 1.0
        return [v / tot for v in vals]

    def search(self, side, other):
        """Build the tree and return (root, enemy actions)."""
        root_e = BT.legal_actions(side, self.allow_switch)
        root_p = BT.legal_actions(other, self.allow_switch)
        if self.reuse_tree:
            root, _ = self._node_for_state(side, other)
        else:
            root = Node(root_e, root_p)
        for _ in range(self.iterations):
            E, P = BT.clone(side), BT.clone(other)
            path = []
            node = root
            depth = 0
            while True:
                if self.opponent_model:
                    pact = self.rollout_brain.choose(P, E, self.rng)
                    try:
                        pi = node.pacts.index(pact)
                    except ValueError:
                        pi = 0
                    prior = self._prior(E, P, node) if self.use_prior else None
                    ei = node.select_enemy(self.rng, prior)
                elif self.regret_matching:
                    ei, pi = node.select_rm(self.rng)
                else:
                    ei, pi = node.select(self.rng)
                path.append((node, ei, pi))
                alive = BT.step(E, P, node.eacts[ei], node.pacts[pi], self.rng)
                depth += 1
                v = terminal_value(E, P, depth)
                if v is not None or not alive or (self.reuse_tree and depth >= 24):
                    value = v if v is not None else heuristic_value(E, P)
                    break
                key = ((ei, pi, state_signature(E, P)) if self.state_keyed
                       else (ei, pi))
                kid = node.kids.get(key)
                if kid is None:
                    if self.reuse_tree:
                        kid, new = self._node_for_state(E, P)
                    else:
                        kid = Node(BT.legal_actions(E, self.allow_switch),
                                   BT.legal_actions(P, self.allow_switch))
                        new = True
                    node.kids[key] = kid
                    if new:
                        value = rollout(E, P, self.rollout_brain, self.rng,
                                        depth=self.rollout_depth, turns=depth)
                        break
                node = kid
                # A faint mid-descent changes the action space, and a cached
                # node's action list then names actions the current Pokemon does
                # not have. Comparing *lengths* was not enough: a four-move
                # Pokemon with no bench gives [0,1,2,3] and a two-move one with
                # two live benchmates gives [0,1,('switch',1),('switch',2)] -
                # same length, different meaning, so `eacts[2]` became move index
                # 2 on a Rattata that has two moves. POOL never exposed it
                # because every Pokemon there carries four moves; real trainer
                # parties do. Compare the lists themselves, both sides.
                if (node.eacts != BT.legal_actions(E, self.allow_switch)
                        or node.pacts != BT.legal_actions(P, self.allow_switch)):
                    value = rollout(E, P, self.rollout_brain, self.rng,
                                    depth=self.rollout_depth, turns=depth)
                    break
            for nd, ei, pi in path:
                if self.regret_matching:
                    nd.update_rm(ei, pi, value)
                else:
                    nd.update(ei, pi, value)
        return root, root_e

    def choose(self, side, other, rng):
        # the brain is written for the enemy side; `side` is whoever is asking
        acts = BT.legal_actions(side, self.allow_switch)
        if len(acts) == 1:
            return acts[0]
        root, root_e = self.search(side, other)
        # most-visited root action, which is more stable than highest mean
        best = max(range(len(root_e)), key=lambda i: root.ne[i])
        return root_e[best]

    def search_values(self, side, other):
        """Alias used by the dataset recorder."""
        return self.action_values(side, other)

    def action_values(self, side, other):
        """Per-action mean value from the full tree - the regression targets.

        Read off the same search `choose` uses, so the labels are exactly the
        policy being distilled rather than a weaker one-step estimate.
        Unvisited actions return None so training can mask them instead of
        learning from a fabricated zero.
        """
        root, root_e = self.search(side, other)
        vals = [(root.we[i] / root.ne[i]) if root.ne[i] else None
                for i in range(len(root_e))]
        return vals, root_e

    def visit_policy(self, side, other):
        """Normalised root visit counts - the robust training target.

        Mean action values are unusable as labels for actions the search
        dislikes: they get ~1 visit, so a single lucky rollout can report a high
        value for a move that is obviously bad. Visit counts do not have that
        problem - a move explored once out of 300 gets a near-zero target
        whatever that rollout returned. This is why AlphaZero regresses visits
        rather than values.
        """
        root, root_e = self.search(side, other)
        tot = sum(root.ne) or 1
        return [c / tot for c in root.ne], root_e
