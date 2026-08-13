"""Evaluate enemy AIs against three different player models.

Every measurement so far ran against a greedy max-damage player, which is the
weakest component in all of them. Two better opponents here:

  optimal - the player's Nash strategy, read straight out of the same matrix
            games the solver already builds. This removes the mismatch where the
            solver assumes a Nash opponent but is evaluated against a greedy one.
  human   - a deliberately imperfect model: it scores moves by power x STAB x
            type effectiveness, ignoring stats and accuracy entirely (so it
            overrates powerful inaccurate moves the way people do), and picks a
            random move 15% of the time. Right idea, wrong precision.

Two scenarios, because a lopsided fight cannot discriminate between AIs: a fair
one, and an adversarial one where the enemy team is losing and the only thing
left to play for is how much damage it extracts on the way down.
"""
import logging, os, random, sys, time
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
from ai_search_eval import set_rom_state, MOVETABLE, TEAM, PLAYER as _P, ORIG, MOD

BUCKETS, MODEL_ACC = 3, True
MAX_STATES = 700_000
MAX_TURNS = 200
T = G.TYPES

FAIR_PLAYER = dict(_P, hp=400, maxhp=400)
# adversarial: the player out-damages the whole team, so the enemy cannot win
# and is graded purely on the damage it extracts before fainting
HARD_PLAYER = dict(_P, hp=500, maxhp=500, atk=210, spc=190)


def outcomes(rec, a, d):
    return G.damage_outcomes(rec, a['level'], a['atk'], a['spc'], d['dfn'], d['spc'],
                             tuple(a['types']), tuple(d['types']),
                             buckets=BUCKETS, model_accuracy=MODEL_ACC)


def sample_damage(rec, a, d, rng):
    dist = outcomes(rec, a, d)
    r, acc = rng.random(), 0.0
    for p, dm in dist:
        acc += p
        if r <= acc:
            return dm
    return dist[-1][1]


def expected(rec, a, d):
    return sum(p * dm for p, dm in outcomes(rec, a, d))


class SolverCache:
    """One solve per (enemy, player) pair, shared by every brain and player."""

    def __init__(self):
        self.cache = {}
        self.solve_time = 0.0

    def get(self, enemy, player):
        key = (tuple(enemy['moves']), enemy['maxhp'], enemy['atk'], enemy['spc'],
               enemy['spe'], tuple(enemy['types']), enemy['level'],
               player['maxhp'], tuple(player['moves']), player['atk'],
               player['spc'], player['spe'], player['level'])
        if key not in self.cache:
            t0 = time.time()
            e0 = dict(enemy, hp=enemy['maxhp'], sleep=0)
            p0 = dict(player, hp=player['maxhp'], sleep=0)
            s = SV.MatchupSolver(e0, p0, MOVETABLE, buckets=BUCKETS,
                                 model_accuracy=MODEL_ACC, max_states=MAX_STATES,
                                 team_mode=True)
            if s.truncated:
                raise RuntimeError('enumeration truncated - values would be garbage')
            s.solve()
            self.cache[key] = s
            self.solve_time += time.time() - t0
            print(f'    [solved {len(s.states):,} states in '
                  f'{time.time()-t0:.1f}s]', flush=True)
        return self.cache[key]


CACHE = SolverCache()
STATS = dict(lookups=0, fallbacks=0)


# ---------------------------------------------------------------- enemy brains
class RomBrain:
    needs_solver = False

    def __init__(self, pb):
        self.pb = pb

    def pick(self, enemy, player, state, rng, solver):
        set_rom_state(self.pb, enemy, player)
        if not B.call_rom(self.pb, B.AI_BANK, B.AI_ENTRY):
            raise RuntimeError('ROM AI did not return')
        surv = [self.pb.memory[B.A['Buffer'] + i] for i in range(4)]
        idxs = [i for i in range(len(enemy['moves'])) if surv[i]] or list(range(4))
        return idxs[rng.randrange(len(idxs))]


class SolverBrain:
    needs_solver = True

    def pick(self, enemy, player, state, rng, solver):
        STATS['lookups'] += 1
        if state not in solver.index:
            STATS['fallbacks'] += 1
            v = [expected(MOVETABLE[G.MOVES[m]], enemy, player) for m in enemy['moves']]
            return max(range(len(v)), key=lambda i: v[i])
        x, _ = solver.policy(state)
        return int(np.argmax(x))


# --------------------------------------------------------------- player models
class GreedyPlayer:
    needs_solver = False
    label = 'greedy'

    def pick(self, player, enemy, state, rng, solver):
        v = [expected(MOVETABLE[G.MOVES[m]], player, enemy) for m in player['moves']]
        return max(range(len(v)), key=lambda i: v[i])


class OptimalPlayer:
    needs_solver = True
    label = 'optimal (Nash)'

    def pick(self, player, enemy, state, rng, solver):
        STATS['lookups'] += 1
        if state not in solver.index:
            STATS['fallbacks'] += 1
            v = [expected(MOVETABLE[G.MOVES[m]], player, enemy) for m in player['moves']]
            return max(range(len(v)), key=lambda i: v[i])
        y, _ = solver.player_policy(state)
        return int(np.argmax(y))


class HumanPlayer:
    """Power x STAB x type, ignoring stats and accuracy, plus 15% noise."""
    needs_solver = False
    label = 'human-like'
    NOISE = 0.15

    def pick(self, player, enemy, state, rng, solver):
        if rng.random() < self.NOISE:
            return rng.randrange(len(player['moves']))
        best, bs = 0, -1.0
        for i, m in enumerate(player['moves']):
            rec = MOVETABLE[G.MOVES[m]]
            mult = G.type_multiplier(rec['type'], tuple(enemy['types'])) / 10.0
            stab = 1.5 if rec['type'] in player['types'] else 1.0
            score = rec['power'] * stab * mult          # no accuracy, no stats
            if score > bs:
                best, bs = i, score
        return best


def play(brain, pmodel, team, player0, seed):
    rng = random.Random(seed)
    roll = random.Random(seed ^ 0x5EED)
    prng = random.Random(seed ^ 0xC0FFEE)
    player = dict(player0, sleep=0)
    team = [dict(t, sleep=0) for t in team]
    dealt = turns = 0
    solver = None

    def act(actor, foe, model, is_enemy):
        nonlocal dealt
        if actor['sleep'] > 0:
            actor['sleep'] -= 1
            return
        st = (team_cur['hp'], player['hp'], team_cur['sleep'], player['sleep'])
        r = rng if is_enemy else prng
        i = model.pick(actor, foe, st, r, solver)
        rec = MOVETABLE[G.MOVES[actor['moves'][i]]]
        if rec['effect'] == S.HEAL_EFFECT:
            if rec['num'] == S.REST:
                actor['hp'] = actor['maxhp']; actor['sleep'] = 2
            else:
                actor['hp'] = min(actor['maxhp'], actor['hp'] + actor['maxhp'] // 2)
            return
        d = sample_damage(rec, actor, foe, roll)
        if is_enemy:
            d = min(player['hp'], d)
            dealt += d
        foe['hp'] = max(0, foe['hp'] - d)

    for team_cur in team:
        if brain.needs_solver or pmodel.needs_solver:
            solver = CACHE.get(team_cur, player)
        while team_cur['hp'] > 0 and player['hp'] > 0 and turns < MAX_TURNS:
            turns += 1
            if team_cur['spe'] >= player['spe']:
                act(team_cur, player, brain, True)
                if player['hp'] > 0:
                    act(player, team_cur, pmodel, False)
            else:
                act(player, team_cur, pmodel, False)
                if team_cur['hp'] > 0:
                    act(team_cur, player, brain, True)
        if player['hp'] <= 0:
            break
    return dict(dealt=dealt, turns=turns, player_hp=player['hp'])


def main():
    seeds = list(range(4000, 4005))
    pb_o, pb_m = B.boot(ORIG), B.boot(MOD)
    brains = [('original ROM', RomBrain(pb_o)),
              ('improved ROM', RomBrain(pb_m)),
              ('exact optimal', SolverBrain())]
    players = [GreedyPlayer(), OptimalPlayer(), HumanPlayer()]
    scenarios = [('FAIR (player 400 HP)', FAIR_PLAYER),
                 ('ADVERSARIAL (player 500 HP, high attack)', HARD_PLAYER)]

    for sname, splayer in scenarios:
        print(f'\n=== {sname} ===', flush=True)
        print(f'{"player model":<16}{"enemy brain":<15}{"mean dmg":>10}'
              f'{"KOed":>7}{"turns":>7}', flush=True)
        for pm in players:
            for bname, brain in brains:
                d, k, t = [], 0, []
                for s in seeds:
                    r = play(brain, pm, TEAM, splayer, s)
                    d.append(r['dealt']); t.append(r['turns'])
                    if r['player_hp'] <= 0:
                        k += 1
                print(f'{pm.label:<16}{bname:<15}{sum(d)/len(d):>10.1f}'
                      f'{k:>5}/{len(seeds)}{sum(t)/len(t):>7.1f}', flush=True)
    fb = 100 * STATS['fallbacks'] / max(1, STATS['lookups'])
    if fb > 2.0:
        print(f'\n*** RESULT INVALID: {fb:.1f}% fallbacks ***')
    print(f'\nlookups {STATS["lookups"]}, fallbacks {STATS["fallbacks"]} ({fb:.1f}%), '
          f'{len(CACHE.cache)} matchups solved in {CACHE.solve_time:.0f}s')
    pb_o.stop(save=False); pb_m.stop(save=False)


if __name__ == '__main__':
    main()
