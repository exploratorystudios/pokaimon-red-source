"""AlphaGo-style search: the shipped policy network guiding MCTS at inference.

The existing `gen1_mcts.MCTSBrain` was built as a *teacher* - it searches with a
damage heuristic and its visit counts are distilled into the network. This module
runs the arrow the other way: the trained network is loaded at inference time and
used *inside* the search, which is what AlphaGo actually does.

The network is policy-only (six logits, no value head), so this is AlphaGo, not
AlphaZero. Two of the three AlphaGo components are available and one is not:

  prior     PUCT over a softmax of the network's logits, so the iteration budget
            is spent on moves the policy already rates rather than spread evenly
            over six actions. This is the component that matters most at small
            budgets, which is the regime a Game Boy would ever be in.
  rollout   the network plays out the leaf. AlphaGo used a small fast rollout
            policy for exactly this; here the shipped net is already cheap.
  value     absent. Without a value head the leaf estimate is the rollout return
            (or `heuristic_value` at depth 0), same as gen1_mcts.

Why proper PUCT rather than the `select_enemy` prior already in gen1_mcts: that
one multiplies a UCB1 exploration term by `(0.25 + prior)`, which keeps UCB1's
sqrt(log N / n) shape and lets the prior only nudge it. PUCT's P * sqrt(N)/(1+n)
makes the prior dominate while visits are few and decay out as evidence arrives,
which is the behaviour that buys anything at a few hundred iterations.

The prior is read from the *fixed-point* pipeline, so the search is steered by
the same integer scores the Game Boy computes, not by a float model that would
only agree with it 96.8% of the time. `nnbrain_fast` supplies those integers as
array operations rather than the reference's per-product Python loop - it is
bit-identical (see nn_mcts_difftest.py), so this is a speed choice and not a
fidelity one. Pass `exact_brain=True` to force the reference implementation.

Usage:
    from nn_mcts import NNGuidedMCTS
    brain = NNGuidedMCTS('models/nn60_c70.npz', iterations=200)
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT
import gen1_mcts as MC
import nn_features_lean as NF
from nnbrain_fixed import NNBrainFixed
from nnbrain_fast import NNBrainFast


class PNode(MC.Node):
    """A search node that remembers its prior.

    The prior is a property of the position, so evaluating it once when the node
    is created is both faster and more faithful to AlphaGo than re-running the
    network on every descent that passes through.
    """
    __slots__ = ('prior',)

    def __init__(self, eacts, pacts):
        super().__init__(eacts, pacts)
        self.prior = None

C_PUCT = 1.4
# Logit spread from the int8 pipeline is in the thousands, so a raw softmax is a
# hard argmax and the prior stops being a prior. Scale by the observed spread
# instead of a fixed temperature, which keeps the distribution meaningful
# regardless of how this or a future model happens to be scaled.
PRIOR_TEMP = 1.0
PRIOR_FLOOR = 0.02      # never let the search be unable to revisit an action


class NNGuidedMCTS(MC.MCTSBrain):
    """MCTS whose prior and rollouts both come from the trained policy."""

    label = 'NN-guided MCTS'

    def __init__(self, model, iterations=200, allow_switch=True, seed=0,
                 rollout_depth=MC.ROLLOUT_DEPTH, nn_rollout=True,
                 prior_temp=PRIOR_TEMP, c_puct=C_PUCT, opponent_model=True,
                 exact_brain=False, ko_guard=False, **kw):
        # The vectorised brain is bit-identical to the reference (asserted by
        # nn_mcts_difftest.py) and ~50x faster; the reference's per-product
        # Python loop was 75% of search runtime.
        if isinstance(model, (NNBrainFixed, NNBrainFast)):
            self.nn = model
        else:
            self.nn = NNBrainFast(model) if exact_brain is False else NNBrainFixed(model)
        # The rollout policy is the network itself. `opponent_model` then also
        # models the *player* with it, which is the honest default here: the
        # search should not assume the player is a maximin adversary when the
        # thing it will actually face is a policy.
        super().__init__(iterations=iterations, rollout_brain=self.nn,
                         allow_switch=allow_switch, seed=seed,
                         rollout_depth=rollout_depth,
                         opponent_model=opponent_model, use_prior=True, **kw)
        self.ko_guard = ko_guard
        self.nn_rollout = nn_rollout
        self.prior_temp = prior_temp
        self.c_puct = c_puct
        if not nn_rollout:
            import ai_full_eval as FE
            self.rollout_brain = FE.StatusBrain()

    def _certain_ko(self, side, other):
        """Index of a move whose *minimum* roll on a hit finishes the player.

        Same condition as feature 2 and `nn_ko_audit`: raw accuracy >= 230, and
        the worst damage roll still kills. Search stalls for setup moves (18 of
        61 observed changes were PSYCHIC_M -> AMNESIA) and thereby declines
        guaranteed kills the shipped policy always takes; `force_finishes` in
        nn_ko_relabel.py is the training-time version of this guard.
        """
        me, foe = side.cur, other.cur
        import gen1_damage as G
        best, best_dmg = None, 0
        for i, name in enumerate(me['moves']):
            rec = BT.MOVETABLE[G.MOVES[name]]
            if not rec['power'] or rec['acc'] < 230:
                continue
            if BT.expected_damage(rec, me, foe) <= 0:
                continue
            on_hit = [d for _, d in BT._dist_for(rec, me, foe) if d > 0]
            worst = min(on_hit, default=0)
            if worst >= foe['hp'] and worst > best_dmg:
                best, best_dmg = i, worst
        return best

    def choose(self, side, other, rng):
        """Search, then refuse to pass up a guaranteed kill.

        Minimal intervention: the guard fires only when the search picked
        something that deals no damage at all (a setup move, a heal, a switch).
        When the search chose *some* attack, that choice stands even if another
        move also kills - both end the turn, and overriding there would discard
        the search's read on side effects for nothing.
        """
        act = MC.MCTSBrain.choose(self, side, other, rng)
        if not self.ko_guard:
            return act
        import gen1_damage as G
        if not isinstance(act, tuple):
            rec = BT.MOVETABLE[G.MOVES[side.cur['moves'][act]]]
            if BT.expected_damage(rec, side.cur, other.cur) > 0:
                return act              # it attacked; leave it alone
        i = self._certain_ko(side, other)
        return i if i is not None else act

    def _cached_prior(self, E, P, node):
        """Evaluate the prior once per node, then reuse it."""
        p = getattr(node, 'prior', None)
        if p is None:
            p = self._prior(E, P, node)
            try:
                node.prior = p
            except AttributeError:
                pass        # a plain MC.Node has no slot for it; recompute
        return p

    def _prior(self, E, P, node):
        """Softmax of the network's logits over exactly the legal actions.

        Overrides the damage-heuristic prior in the base class. Actions the
        network has no output slot for (a third bench slot, say) fall back to the
        floor rather than to zero, so they stay reachable.
        """
        try:
            out = self.nn.scores(NF.extract(E, P))
        except Exception:
            return MC.MCTSBrain._prior(self, E, P, node)
        raw = []
        for a in node.eacts:
            i = NF.action_index(E, a)
            raw.append(None if i is None else float(out[i]))
        known = [v for v in raw if v is not None]
        if not known:
            u = 1.0 / len(raw)
            return [u] * len(raw)
        hi = max(known)
        # Scale by the spread so the softmax is temperature-meaningful whatever
        # the model's output scale happens to be.
        spread = hi - min(known)
        scale = (spread / 4.0) * self.prior_temp if spread > 0 else 1.0
        floor_v = min(known) - spread
        exps = [math.exp(((v if v is not None else floor_v) - hi) / max(scale, 1e-9))
                for v in raw]
        tot = sum(exps) or 1.0
        p = [e / tot for e in exps]
        # mix in a uniform floor
        n = len(p)
        return [(1.0 - PRIOR_FLOOR) * v + PRIOR_FLOOR / n for v in p]

    def _puct(self, node, prior, rng):
        """P * sqrt(N) / (1 + n), the AlphaGo exploration term."""
        if node.n == 0:
            # unvisited root: take the prior's favourite rather than a coin flip
            return max(range(len(node.ne)), key=lambda i: prior[i])
        sqrt_n = math.sqrt(node.n)
        best, bv = 0, -1e18
        for i, c in enumerate(node.ne):
            q = node.we[i] / c if c else 0.0
            v = q + self.c_puct * prior[i] * sqrt_n / (1.0 + c)
            if v > bv:
                best, bv = i, v
        return best

    def search(self, side, other):
        """Same open-loop decoupled search as the base class, PUCT at each node.

        Reimplemented rather than subclassed at the selection point because the
        base `search` picks its rule from flags inside the descent loop; hooking
        it would mean a flag for every combination.
        """
        root_e = BT.legal_actions(side, self.allow_switch)
        root_p = BT.legal_actions(other, self.allow_switch)
        root = PNode(root_e, root_p)
        for _ in range(self.iterations):
            E, P = BT.clone(side), BT.clone(other)
            path = []
            node = root
            depth = 0
            while True:
                prior = self._cached_prior(E, P, node)
                ei = self._puct(node, prior, self.rng)
                if self.opponent_model:
                    pact = self.rollout_brain.choose(P, E, self.rng)
                    try:
                        pi = node.pacts.index(pact)
                    except ValueError:
                        pi = 0
                else:
                    # player still runs UCB1 against us; only our side is guided
                    pi = node.select(self.rng)[1]
                path.append((node, ei, pi))
                alive = BT.step(E, P, node.eacts[ei], node.pacts[pi], self.rng)
                depth += 1
                v = MC.terminal_value(E, P, depth)
                if v is not None or not alive:
                    value = v if v is not None else MC.heuristic_value(E, P)
                    break
                kid = node.kids.get((ei, pi))
                if kid is None:
                    kid = PNode(BT.legal_actions(E, self.allow_switch),
                                BT.legal_actions(P, self.allow_switch))
                    node.kids[(ei, pi)] = kid
                    value = MC.rollout(E, P, self.rollout_brain, self.rng,
                                       depth=self.rollout_depth, turns=depth)
                    break
                node = kid
                # a faint mid-descent changes the action space; the cached node's
                # action list would then name actions this Pokemon does not have
                if (node.eacts != BT.legal_actions(E, self.allow_switch)
                        or node.pacts != BT.legal_actions(P, self.allow_switch)):
                    value = MC.rollout(E, P, self.rollout_brain, self.rng,
                                       depth=self.rollout_depth, turns=depth)
                    break
            for nd, ei, pi in path:
                nd.update(ei, pi, value)
        return root, root_e
