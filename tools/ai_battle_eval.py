"""3v3 battle evaluation scored on outcomes, not damage dealt.

Everything before this measured "damage dealt to the player", which is a poor
proxy for AI quality:

  - it saturates at the player's max HP, so strong AIs tie at the ceiling
  - it never counts the AI's own losses, so winning with three Pokemon left
    scores the same as winning with none
  - with a single player Pokemon there is no attrition and no sequencing, which
    is where AI quality actually compounds

Here both teams have three Pokemon, each side sends out the next one when its
active Pokemon faints, and the battle is scored on who won and by how much.

Still not modelled: status conditions, stat stages, and voluntary switching -
which together are most of what the enemy AI cannot currently reason about.
Usage: python ai_battle_eval.py [--with-solver] [--seeds N]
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
from ai_search_eval import set_rom_state, MOVETABLE, ORIG, MOD

BUCKETS, MODEL_ACC = 3, True
MAX_TURNS = 300
T = G.TYPES


def mon(name, types, level, hp, atk, dfn, spc, spe, moves):
    return dict(name=name, types=(T[types[0]], T[types[1]]), level=level,
                hp=hp, maxhp=hp, atk=atk, dfn=dfn, spc=spc, spe=spe,
                moves=moves, sleep=0)


ENEMY_TEAM = [
    mon('Dewgong',  ('WATER', 'ICE'), 54, 160, 120, 130, 130, 110,
        ['GROWL', 'AURORA_BEAM', 'REST', 'TAKE_DOWN']),
    mon('Cloyster', ('WATER', 'ICE'), 53, 150, 125, 180, 140, 100,
        ['SUPERSONIC', 'CLAMP', 'AURORA_BEAM', 'SPIKE_CANNON']),
    mon('Jynx',     ('ICE', 'PSYCHIC_TYPE'), 56, 155, 110, 100, 165, 130,
        ['DOUBLESLAP', 'ICE_PUNCH', 'BODY_SLAM', 'REST']),
]

PLAYER_TEAM = [
    mon('Charizard', ('FIRE', 'FLYING'), 55, 165, 140, 120, 130, 140,
        ['FLAMETHROWER', 'SLASH', 'BODY_SLAM', 'SWIFT']),
    mon('Raichu',    ('ELECTRIC', 'ELECTRIC'), 54, 145, 125, 105, 145, 155,
        ['THUNDERBOLT', 'BODY_SLAM', 'SWIFT', 'THUNDER']),
    mon('Machamp',   ('FIGHTING', 'FIGHTING'), 55, 175, 165, 125, 95, 95,
        ['KARATE_CHOP', 'BODY_SLAM', 'SEISMIC_TOSS', 'SWIFT']),
]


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


STATS = dict(lookups=0, fallbacks=0)


class SolverCache:
    def __init__(self):
        self.cache = {}

    def get(self, enemy, player):
        key = (enemy['name'], player['name'])
        if key not in self.cache:
            e0 = dict(enemy, hp=enemy['maxhp'], sleep=0)
            p0 = dict(player, hp=player['maxhp'], sleep=0)
            s = SV.MatchupSolver(e0, p0, MOVETABLE, buckets=BUCKETS,
                                 model_accuracy=MODEL_ACC, max_states=700_000,
                                 team_mode=True, entry_states=True)
            if s.truncated:
                raise RuntimeError('enumeration truncated - values unusable')
            s.solve()
            print(f'    [solved {enemy["name"]} vs {player["name"]}: '
                  f'{len(s.states):,} states]', flush=True)
            self.cache[key] = s
        return self.cache[key]


CACHE = SolverCache()


class RomBrain:
    needs_solver = False

    def __init__(self, pb):
        self.pb = pb

    def pick(self, me, foe, state, rng):
        set_rom_state(self.pb, me, foe)
        if not B.call_rom(self.pb, B.AI_BANK, B.AI_ENTRY):
            raise RuntimeError('ROM AI did not return')
        surv = [self.pb.memory[B.A['Buffer'] + i] for i in range(4)]
        idxs = [i for i in range(len(me['moves'])) if surv[i]] or list(range(4))
        return idxs[rng.randrange(len(idxs))]


class GreedyBrain:
    needs_solver = False
    label = 'greedy'

    def pick(self, me, foe, state, rng):
        v = [expected(MOVETABLE[G.MOVES[m]], me, foe) for m in me['moves']]
        return max(range(len(v)), key=lambda i: v[i])


class SolverBrain:
    needs_solver = True

    def pick(self, me, foe, state, rng):
        STATS['lookups'] += 1
        s = CACHE.get(me, foe)
        if state not in s.index:
            STATS['fallbacks'] += 1
            v = [expected(MOVETABLE[G.MOVES[m]], me, foe) for m in me['moves']]
            return max(range(len(v)), key=lambda i: v[i])
        x, _ = s.policy(state)
        return int(np.argmax(x))


class HumanPlayer(GreedyBrain):
    """power x STAB x type, no stats, no accuracy, 15% noise."""
    label = 'human-like'

    def pick(self, me, foe, state, rng):
        if rng.random() < 0.15:
            return rng.randrange(len(me['moves']))
        best, bs = 0, -1.0
        for i, m in enumerate(me['moves']):
            rec = MOVETABLE[G.MOVES[m]]
            mult = G.type_multiplier(rec['type'], tuple(foe['types'])) / 10.0
            stab = 1.5 if rec['type'] in me['types'] else 1.0
            sc = rec['power'] * stab * mult
            if sc > bs:
                best, bs = i, sc
        return best


def alive(team):
    return [m for m in team if m['hp'] > 0]


def battle(brain, pmodel, eteam, pteam, seed):
    rng = random.Random(seed)
    prng = random.Random(seed ^ 0xBEEF)
    roll = random.Random(seed ^ 0x5EED)
    eteam = [dict(m, sleep=0) for m in eteam]
    pteam = [dict(m, sleep=0) for m in pteam]
    ei = pi = 0
    turns = 0

    def act(me, foe, model, r):
        if me['sleep'] > 0:
            me['sleep'] -= 1
            return
        st = (me['hp'], foe['hp'], me['sleep'], foe['sleep'])
        i = model.pick(me, foe, st, r)
        rec = MOVETABLE[G.MOVES[me['moves'][i]]]
        if rec['effect'] == S.HEAL_EFFECT:
            if rec['num'] == S.REST:
                me['hp'] = me['maxhp']; me['sleep'] = 2
            else:
                me['hp'] = min(me['maxhp'], me['hp'] + me['maxhp'] // 2)
            return
        foe['hp'] = max(0, foe['hp'] - sample_damage(rec, me, foe, roll))

    while turns < MAX_TURNS:
        if ei >= len(eteam) or pi >= len(pteam):
            break
        e, p = eteam[ei], pteam[pi]
        turns += 1
        if e['spe'] >= p['spe']:
            act(e, p, brain, rng)
            if p['hp'] > 0:
                act(p, e, pmodel, prng)
        else:
            act(p, e, pmodel, prng)
            if e['hp'] > 0:
                act(e, p, brain, rng)
        # each side sends out its next Pokemon when the active one faints
        while ei < len(eteam) and eteam[ei]['hp'] <= 0:
            ei += 1
        while pi < len(pteam) and pteam[pi]['hp'] <= 0:
            pi += 1

    e_left, p_left = len(alive(eteam)), len(alive(pteam))
    e_hp = sum(m['hp'] for m in eteam) / sum(m['maxhp'] for m in eteam)
    p_hp = sum(m['hp'] for m in pteam) / sum(m['maxhp'] for m in pteam)
    return dict(enemy_won=p_left == 0 and e_left > 0,
                player_won=e_left == 0 and p_left > 0,
                draw=(p_left == 0 and e_left == 0) or turns >= MAX_TURNS,
                e_left=e_left, p_left=p_left, e_hp=e_hp, p_hp=p_hp, turns=turns)


def main():
    with_solver = '--with-solver' in sys.argv
    n = 20
    if '--seeds' in sys.argv:
        n = int(sys.argv[sys.argv.index('--seeds') + 1])
    seeds = list(range(5000, 5000 + n))
    pb_o, pb_m = B.boot(ORIG), B.boot(MOD)
    brains = [('original ROM', RomBrain(pb_o)),
              ('improved ROM', RomBrain(pb_m)),
              ('greedy', GreedyBrain())]
    if with_solver:
        brains.append(('exact optimal', SolverBrain()))
    players = [('greedy', GreedyBrain()), ('human-like', HumanPlayer())]

    print(f'3v3, {len(seeds)} battles per cell. "enemy win%" is the AI winning '
          f'the whole battle.\n')
    print(f'{"player":<12}{"enemy brain":<15}{"enemy win%":>11}{"draw%":>7}'
          f'{"enemy mons left":>17}{"player mons left":>18}{"turns":>7}')
    for plabel, pm in players:
        for blabel, brain in brains:
            w = d = 0
            el = pl = tn = 0.0
            for s in seeds:
                r = battle(brain, pm, ENEMY_TEAM, PLAYER_TEAM, s)
                w += r['enemy_won']; d += r['draw']
                el += r['e_left']; pl += r['p_left']; tn += r['turns']
            k = len(seeds)
            print(f'{plabel:<12}{blabel:<15}{100*w/k:>10.0f}%{100*d/k:>6.0f}%'
                  f'{el/k:>17.2f}{pl/k:>18.2f}{tn/k:>7.1f}', flush=True)
    if STATS['lookups']:
        fb = 100 * STATS['fallbacks'] / STATS['lookups']
        if fb > 2.0:
            print(f'\n*** RESULT INVALID: {fb:.1f}% solver fallbacks ***')
        print(f'\nsolver: {STATS["lookups"]} lookups, {fb:.1f}% fallbacks')
    pb_o.stop(save=False); pb_m.stop(save=False)


if __name__ == '__main__':
    main()
