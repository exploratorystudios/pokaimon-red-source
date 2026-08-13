"""Measure the ceiling: exact optimal play vs the ROM AIs in full battles.

Every per-state number we have (1.4% search-over-greedy, 4.2% risk-awareness) is
a disagreement rate on sampled states. This asks the question that actually
matters: across whole battles, how much better than the shipped hard-mode AI is
optimal play?

The simulator samples damage from the same bucketed distribution the solver
reasons about, so the solver's policy is applied to states it actually enumerated
- if the two disagree about dynamics, the policy is being misapplied (which is
exactly the bug that made the 3-ply search look worse than greedy).

Caveat: the solver assumes the player plays a Nash strategy, but the simulated
player is greedy. Optimal-vs-greedy may over- or under-state the advantage.
"""
import logging, os, random, sys
logging.disable(logging.WARNING)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
SCRATCH = ('/tmp/claude-1000/-home-thewindmage-Downloads-pokered-master/'
           '8117070b-df20-4d65-992f-d4e1ca535026/scratchpad')
sys.path.insert(0, SCRATCH)

import numpy as np
import gen1_damage as G
import gen1_search as S
import gen1_solver as SV
import battle_sim as B
from consts import TRAINERS as _TR
B.TRAINERS = _TR
from ai_search_eval import set_rom_state, mon, MOVETABLE, TEAM, PLAYER as _P, ORIG, MOD
PLAYER = dict(_P, hp=400, maxhp=400)

BUCKETS, MODEL_ACC = 3, True
MAX_STATES = 600_000
MAX_TURNS = 200


def outcomes(rec, attacker, defender):
    return G.damage_outcomes(
        rec, attacker['level'], attacker['atk'], attacker['spc'],
        defender['dfn'], defender['spc'],
        tuple(attacker['types']), tuple(defender['types']),
        buckets=BUCKETS, model_accuracy=MODEL_ACC)


def sample_damage(rec, attacker, defender, rng):
    dist = outcomes(rec, attacker, defender)
    r = rng.random()
    acc = 0.0
    for p, d in dist:
        acc += p
        if r <= acc:
            return d
    return dist[-1][1]


def expected(rec, attacker, defender):
    return sum(p * d for p, d in outcomes(rec, attacker, defender))


class RomBrain:
    def __init__(self, pb):
        self.pb = pb

    def prepare(self, enemy, player):
        pass

    def pick(self, enemy, player, state, rng):
        set_rom_state(self.pb, enemy, player)
        if not B.call_rom(self.pb, B.AI_BANK, B.AI_ENTRY):
            raise RuntimeError('ROM AI did not return')
        surv = [self.pb.memory[B.A['Buffer'] + i] for i in range(4)]
        idxs = [i for i in range(len(enemy['moves'])) if surv[i]] or list(range(4))
        return idxs[rng.randrange(len(idxs))]


class GreedyBrain:
    def prepare(self, enemy, player):
        pass

    def pick(self, enemy, player, state, rng):
        vals = [expected(MOVETABLE[G.MOVES[m]], enemy, player) for m in enemy['moves']]
        return max(range(len(vals)), key=lambda i: vals[i])


class SolverBrain:
    """Exact optimal play. Solves the matchup when the mon enters the field."""

    def __init__(self):
        self.cache = {}
        self.fallbacks = 0
        self.lookups = 0

    def prepare(self, enemy, player):
        # solve from both at full HP: HP only ever decreases from there (the
        # player cannot heal), so one solve per enemy covers every state the
        # battle can reach, whatever HP the player entered on
        key = (tuple(enemy['moves']), enemy['maxhp'], enemy['atk'], enemy['spc'],
               enemy['spe'], tuple(enemy['types']), enemy['level'],
               player['maxhp'], tuple(player['moves']), player['atk'],
               player['spc'], player['spe'])
        if key not in self.cache:
            e0 = dict(enemy, hp=enemy['maxhp'], sleep=0)
            p0 = dict(player, hp=player['maxhp'], sleep=0)
            s = SV.MatchupSolver(e0, p0, MOVETABLE,
                                 buckets=BUCKETS, model_accuracy=MODEL_ACC,
                                 max_states=MAX_STATES, team_mode=True)
            if s.truncated:
                raise RuntimeError(
                    f'enumeration truncated at {MAX_STATES} states - the value '
                    f'function would be garbage (missing successors become '
                    f'self-loops). Shrink HP pools or raise the cap.')
            s.solve()
            self.cache[key] = s
        self.solver = self.cache[key]

    def pick(self, enemy, player, state, rng):
        self.lookups += 1
        s = self.solver
        if state not in s.index:
            self.fallbacks += 1
            vals = [expected(MOVETABLE[G.MOVES[m]], enemy, player)
                    for m in enemy['moves']]
            return max(range(len(vals)), key=lambda i: vals[i])
        x, _ = s.policy(state)
        return int(np.argmax(x))


def play(brain, team, player0, seed):
    rng = random.Random(seed)
    roll = random.Random(seed ^ 0x5EED)
    player = dict(player0)
    team = [dict(t) for t in team]
    dealt = 0
    turns = 0

    def enemy_act(enemy):
        nonlocal dealt
        if enemy['sleep'] > 0:
            enemy['sleep'] -= 1
            return
        st = (enemy['hp'], player['hp'], enemy['sleep'], player['sleep'])
        i = brain.pick(enemy, player, st, rng)
        rec = MOVETABLE[G.MOVES[enemy['moves'][i]]]
        if rec['effect'] == S.HEAL_EFFECT:
            if rec['num'] == S.REST:
                enemy['hp'] = enemy['maxhp']; enemy['sleep'] = 2
            else:
                enemy['hp'] = min(enemy['maxhp'], enemy['hp'] + enemy['maxhp'] // 2)
            return
        d = min(player['hp'], sample_damage(rec, enemy, player, roll))
        player['hp'] -= d
        dealt += d

    def player_act(enemy):
        if player['sleep'] > 0:
            player['sleep'] -= 1
            return
        vals = [expected(MOVETABLE[G.MOVES[m]], player, enemy) for m in player['moves']]
        k = max(range(len(vals)), key=lambda i: vals[i])
        rec = MOVETABLE[G.MOVES[player['moves'][k]]]
        enemy['hp'] = max(0, enemy['hp'] - sample_damage(rec, player, enemy, roll))

    player.setdefault('sleep', 0)
    for enemy in team:
        enemy.setdefault('sleep', 0)
        brain.prepare(enemy, player)
        while enemy['hp'] > 0 and player['hp'] > 0 and turns < MAX_TURNS:
            turns += 1
            if enemy['spe'] >= player['spe']:
                enemy_act(enemy)
                if player['hp'] > 0:
                    player_act(enemy)
            else:
                player_act(enemy)
                if enemy['hp'] > 0:
                    enemy_act(enemy)
        if player['hp'] <= 0:
            break
    return dict(dealt=dealt, turns=turns, player_hp=player['hp'])


def main():
    seeds = list(range(3000, 3006))
    pb_o, pb_m = B.boot(ORIG), B.boot(MOD)
    solver_brain = SolverBrain()
    brains = [('original ROM AI', RomBrain(pb_o)),
              ('improved ROM AI', RomBrain(pb_m)),
              ('greedy (max dmg)', GreedyBrain()),
              ('EXACT OPTIMAL', solver_brain)]
    print(f'{"enemy brain":<19}{"mean dmg":>10}{"min":>7}{"max":>7}'
          f'{"player KOed":>13}{"turns":>8}')
    base = None
    for label, brain in brains:
        d, k, t = [], 0, []
        for s in seeds:
            r = play(brain, TEAM, PLAYER, s)
            d.append(r['dealt']); t.append(r['turns'])
            if r['player_hp'] <= 0:
                k += 1
        mean = sum(d) / len(d)
        if label.startswith('improved'):
            base = mean
        extra = f'   {100*(mean-base)/base:+.1f}% vs improved' if base and label == 'EXACT OPTIMAL' else ''
        print(f'{label:<19}{mean:>10.1f}{min(d):>7}{max(d):>7}'
              f'{k:>9}/{len(seeds)}{sum(t)/len(t):>8.1f}{extra}')
    fb = 100*solver_brain.fallbacks/max(1, solver_brain.lookups)
    if fb > 2.0:
        print(f'\n*** RESULT INVALID: {fb:.1f}% of states were not in the solver '
              f'index, so the policy was not actually applied ***')
    print(f'\nsolver: {solver_brain.lookups} lookups, {solver_brain.fallbacks} '
          f'fallbacks ({100*solver_brain.fallbacks/max(1,solver_brain.lookups):.1f}%), '
          f'{len(solver_brain.cache)} matchups solved')
    pb_o.stop(save=False); pb_m.stop(save=False)


if __name__ == '__main__':
    main()
