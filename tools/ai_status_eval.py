"""3v3 battles with status conditions live.

The ROM AI cannot reason about status at all - layer 4 scores every non-damaging
move as zero, so sleep and paralysis are never chosen. This asks what that
costs, by pitting the shipped AI against a brain that does use them.

The status-aware brain is deliberately simple: if the target has no status, we
carry a status move that can land, and the target is still healthy enough for
the investment to pay off, use it; otherwise hit as hard as possible. That is
roughly how a person plays sleep in gen 1.
"""
import logging, os, random, sys
logging.disable(logging.WARNING)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
SCRATCH = ('/tmp/claude-1000/-home-thewindmage-Downloads-pokered-master/'
           '8117070b-df20-4d65-992f-d4e1ca535026/scratchpad')
sys.path.insert(0, SCRATCH)

import gen1_damage as G
import gen1_status as ST
import gen1_search as S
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
                moves=moves, status=ST.NONE, sleep_turns=0)


# movesets carrying real status options, so the mechanic is actually exercised
ENEMY_TEAM = [
    mon('Dewgong',  ('WATER', 'ICE'), 54, 160, 120, 130, 130, 110,
        ['AURORA_BEAM', 'ICE_BEAM', 'REST', 'TAKE_DOWN']),
    mon('Cloyster', ('WATER', 'ICE'), 53, 150, 125, 180, 140, 100,
        ['CLAMP', 'BLIZZARD', 'AURORA_BEAM', 'SPIKE_CANNON']),
    mon('Jynx',     ('ICE', 'PSYCHIC_TYPE'), 56, 155, 110, 100, 165, 130,
        ['LOVELY_KISS', 'ICE_PUNCH', 'BODY_SLAM', 'DOUBLESLAP']),
]
PLAYER_TEAM = [
    mon('Charizard', ('FIRE', 'FLYING'), 55, 165, 140, 120, 130, 140,
        ['FLAMETHROWER', 'SLASH', 'BODY_SLAM', 'SWIFT']),
    mon('Raichu',    ('ELECTRIC', 'ELECTRIC'), 54, 145, 125, 105, 145, 155,
        ['THUNDERBOLT', 'THUNDER_WAVE', 'BODY_SLAM', 'SWIFT']),
    mon('Machamp',   ('FIGHTING', 'FIGHTING'), 55, 175, 165, 125, 95, 95,
        ['KARATE_CHOP', 'BODY_SLAM', 'SEISMIC_TOSS', 'SWIFT']),
]


def outcomes(rec, a, d):
    return G.damage_outcomes(rec, a['level'], ST.effective_attack(a), a['spc'],
                             d['dfn'], d['spc'], tuple(a['types']),
                             tuple(d['types']), buckets=BUCKETS,
                             model_accuracy=MODEL_ACC)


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


class RomBrain:
    def __init__(self, pb):
        self.pb = pb

    def pick(self, me, foe, rng):
        set_rom_state(self.pb, me, foe)
        if not B.call_rom(self.pb, B.AI_BANK, B.AI_ENTRY):
            raise RuntimeError('ROM AI did not return')
        surv = [self.pb.memory[B.A['Buffer'] + i] for i in range(4)]
        idxs = [i for i in range(len(me['moves'])) if surv[i]] or list(range(4))
        return idxs[rng.randrange(len(idxs))]


class GreedyBrain:
    def pick(self, me, foe, rng):
        v = [expected(MOVETABLE[G.MOVES[m]], me, foe) for m in me['moves']]
        return max(range(len(v)), key=lambda i: v[i])


class StatusBrain:
    """Greedy damage, except it will spend a turn landing sleep or paralysis."""
    MIN_CHANCE = 0.5      # do not waste turns on 10% side-effect moves
    MIN_FOE_HP = 0.45     # not worth it if the target is nearly dead anyway

    def pick(self, me, foe, rng):
        dmg = [expected(MOVETABLE[G.MOVES[m]], me, foe) for m in me['moves']]
        best = max(range(len(dmg)), key=lambda i: dmg[i])
        if foe['hp'] / foe['maxhp'] < self.MIN_FOE_HP:
            return best
        if dmg[best] >= foe['hp']:
            return best                       # a kill beats any status
        for i, name in enumerate(me['moves']):
            rec = MOVETABLE[G.MOVES[name]]
            info = ST.status_from_move(rec)
            if info is None or not info[2]:
                continue                      # primary status moves only
            chance, status = ST.landing_chance(rec, foe['status'],
                                               tuple(foe['types']))
            if chance >= self.MIN_CHANCE and status in (ST.SLEEP, ST.PARALYSIS):
                return i
        return best


def battle(brain, pbrain, eteam, pteam, seed):
    rng = random.Random(seed)
    prng = random.Random(seed ^ 0xBEEF)
    roll = random.Random(seed ^ 0x5EED)
    eteam = [dict(m) for m in eteam]
    pteam = [dict(m) for m in pteam]
    ei = pi = 0
    turns = 0
    status_landed = 0

    def act(me, foe, model, r):
        nonlocal status_landed
        if not ST.can_act(me, roll):
            return
        i = model.pick(me, foe, r)
        rec = MOVETABLE[G.MOVES[me['moves'][i]]]
        if rec['effect'] == S.HEAL_EFFECT:
            if rec['num'] == S.REST:
                me['hp'] = me['maxhp']; me['status'] = ST.SLEEP; me['sleep_turns'] = 2
            else:
                me['hp'] = min(me['maxhp'], me['hp'] + me['maxhp'] // 2)
            return
        chance, status = ST.landing_chance(rec, foe['status'], tuple(foe['types']))
        if rec['power'] == 0:
            if chance and roll.random() < chance:
                ST.apply_status(foe, status, roll)
                status_landed += 1
            return
        d = sample_damage(rec, me, foe, roll)
        foe['hp'] = max(0, foe['hp'] - d)
        if foe['hp'] > 0 and chance and roll.random() < chance:
            ST.apply_status(foe, status, roll)
            status_landed += 1

    while turns < MAX_TURNS and ei < len(eteam) and pi < len(pteam):
        e, p = eteam[ei], pteam[pi]
        turns += 1
        if ST.effective_speed(e) >= ST.effective_speed(p):
            act(e, p, brain, rng)
            if p['hp'] > 0:
                act(p, e, pbrain, prng)
        else:
            act(p, e, pbrain, prng)
            if e['hp'] > 0:
                act(e, p, brain, rng)
        for m in (e, p):                       # burn and poison chip
            if m['hp'] > 0:
                m['hp'] = max(0, m['hp'] - ST.residual_damage(m))
        while ei < len(eteam) and eteam[ei]['hp'] <= 0:
            ei += 1
        while pi < len(pteam) and pteam[pi]['hp'] <= 0:
            pi += 1

    e_left = sum(1 for m in eteam if m['hp'] > 0)
    p_left = sum(1 for m in pteam if m['hp'] > 0)
    return dict(enemy_won=p_left == 0 and e_left > 0, e_left=e_left,
                p_left=p_left, turns=turns, status=status_landed)


def main():
    n = 30
    if '--seeds' in sys.argv:
        n = int(sys.argv[sys.argv.index('--seeds') + 1])
    seeds = list(range(6000, 6000 + n))
    pb_o, pb_m = B.boot(ORIG), B.boot(MOD)
    brains = [('original ROM', RomBrain(pb_o)),
              ('improved ROM', RomBrain(pb_m)),
              ('greedy damage', GreedyBrain()),
              ('STATUS-AWARE', StatusBrain())]
    print(f'3v3 with status conditions live, {len(seeds)} battles per row.\n')
    print(f'{"enemy brain":<16}{"enemy win%":>11}{"enemy mons left":>17}'
          f'{"player mons left":>18}{"turns":>7}{"status landed":>15}')
    for label, brain in brains:
        w = 0; el = pl = tn = stat = 0.0
        for s in seeds:
            r = battle(brain, GreedyBrain(), ENEMY_TEAM, PLAYER_TEAM, s)
            w += r['enemy_won']; el += r['e_left']; pl += r['p_left']
            tn += r['turns']; stat += r['status']
        k = len(seeds)
        print(f'{label:<16}{100*w/k:>10.0f}%{el/k:>17.2f}{pl/k:>18.2f}'
              f'{tn/k:>7.1f}{stat/k:>15.2f}')
    pb_o.stop(save=False); pb_m.stop(save=False)


if __name__ == '__main__':
    main()
