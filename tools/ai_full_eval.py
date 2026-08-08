"""Measure the marginal value of each mechanic, one layer at a time.

Each brain adds exactly one capability to the one above it, so the difference
between adjacent rows is that mechanic's worth. This is the same method that
showed status was worth 37% -> 73% while exact optimal damage play was worth 0%.

    damage          pick the biggest expected hit (what the shipped AI does)
    + status        spend a turn on sleep/paralysis when it will land
    + stages        set up with Swords Dance / Screech style moves when safe
    + switching     retreat a losing matchup for a better one on the bench

Usage: python ai_full_eval.py [--seeds N]
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT
import gen1_damage as G
import gen1_stages as SG
import gen1_status as ST

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BT.load(os.path.join(ROOT, 'pokered.gbc'))
MT = BT.MOVETABLE


def rec_of(m, i):
    return MT[G.MOVES[m['moves'][i]]]


class DamageBrain:
    label = 'damage only'

    def best_damage(self, me, foe):
        v = [BT.expected_damage(rec_of(me, i), me, foe) for i in range(len(me['moves']))]
        return max(range(len(v)), key=lambda i: v[i]), v

    def choose(self, side, other, rng):
        return self.best_damage(side.cur, other.cur)[0]


class StatusBrain(DamageBrain):
    label = '+ status'
    MIN_CHANCE, MIN_FOE_HP = 0.5, 0.45

    def choose(self, side, other, rng):
        me, foe = side.cur, other.cur
        best, v = self.best_damage(me, foe)
        if v[best] >= foe['hp'] or foe['hp'] / foe['maxhp'] < self.MIN_FOE_HP:
            return best
        for i in range(len(me['moves'])):
            rec = rec_of(me, i)
            info = ST.status_from_move(rec)
            if info is None or not info[2]:
                continue
            ch, st = ST.landing_chance(rec, foe['status'], tuple(foe['types']))
            if ch >= self.MIN_CHANCE and st in (ST.SLEEP, ST.PARALYSIS):
                return i
        return best


class StageBrain(StatusBrain):
    """Set up only when it is safe: healthy, and the foe cannot kill us soon."""
    label = '+ stat stages'
    SAFE_HP = 0.7
    MAX_SETUP = 2

    def choose(self, side, other, rng):
        me, foe = side.cur, other.cur
        best, v = self.best_damage(me, foe)
        if v[best] >= foe['hp']:
            return best                       # never pass up a kill
        incoming = max((BT.expected_damage(rec_of(foe, j), foe, me)
                        for j in range(len(foe['moves']))), default=0)
        safe = (me['hp'] / me['maxhp'] >= self.SAFE_HP
                and incoming * 2 < me['hp']   # we can afford two more hits
                and foe['status'] in (ST.SLEEP, ST.PARALYSIS, ST.NONE))
        if safe:
            total = sum(abs(x) for x in me.get('stages', {}).values())
            if total < self.MAX_SETUP * 2:
                for i in range(len(me['moves'])):
                    rec = rec_of(me, i)
                    eff = SG.stat_effect(rec)
                    if eff is None or rec['power'] != 0:
                        continue
                    stat, delta, on_self, _ = eff
                    # only boosts that feed damage, or drops to the foe's defence
                    if on_self and delta > 0 and stat in (SG.ATTACK, SG.SPECIAL):
                        return i
                    if not on_self and delta < 0 and stat in (SG.DEFENSE,):
                        return i
        return StatusBrain.choose(self, side, other, rng)


class SwitchBrain(StageBrain):
    """Retreat when the current matchup is clearly losing and a better one exists."""
    label = '+ switching'
    BAD_RATIO = 1.6      # foe out-damages us by this much
    MIN_GAIN = 1.3       # a bench mon must be this much better to be worth a turn

    def matchup(self, me, foe):
        out = max((BT.expected_damage(rec_of(me, i), me, foe)
                   for i in range(len(me['moves']))), default=0)
        inc = max((BT.expected_damage(rec_of(foe, j), foe, me)
                   for j in range(len(foe['moves']))), default=0)
        return out, inc

    def choose(self, side, other, rng):
        me, foe = side.cur, other.cur
        best, v = self.best_damage(me, foe)
        if v[best] >= foe['hp']:
            return best
        out, inc = self.matchup(me, foe)
        losing = inc > 0 and (inc * self.BAD_RATIO > out or inc * 2 >= me['hp'])
        if losing:
            cand, score = None, out / max(1e-6, inc)
            for i in side.alive():
                if i == side.active:
                    continue
                o2, i2 = self.matchup(side.mons[i], foe)
                s2 = o2 / max(1e-6, i2)
                if s2 > score * self.MIN_GAIN:
                    cand, score = i, s2
            if cand is not None:
                return ('switch', cand)
        return StageBrain.choose(self, side, other, rng)


# teams carrying status, setup and varied matchups so every mechanic is live
T = BT.mon
# Movesets track POOL v2: DOUBLESLAP, CLAMP and TAKE_DOWN were removed because
# the simulator resolves multi-hit as one hit, does not model trapping, and has
# no recoil code at all. This is the matchup `sample_team_pairs` returns first,
# so leaving it on unfaithful moves would put them in every benchmark.
ENEMY_TEAM = [
    T('Jynx', ('ICE', 'PSYCHIC_TYPE'), 56, 155, 110, 100, 165, 130,
      ['LOVELY_KISS', 'ICE_PUNCH', 'BODY_SLAM', 'PSYCHIC_M']),
    T('Cloyster', ('WATER', 'ICE'), 53, 150, 125, 180, 140, 100,
      ['SCREECH', 'BLIZZARD', 'AURORA_BEAM', 'SURF']),
    T('Dewgong', ('WATER', 'ICE'), 54, 160, 120, 130, 130, 110,
      ['AURORA_BEAM', 'ICE_BEAM', 'REST', 'SURF']),
]
PLAYER_TEAM = [
    T('Charizard', ('FIRE', 'FLYING'), 55, 165, 140, 120, 130, 140,
      ['FLAMETHROWER', 'SLASH', 'SWORDS_DANCE', 'BODY_SLAM']),
    T('Raichu', ('ELECTRIC', 'ELECTRIC'), 54, 145, 125, 105, 145, 155,
      ['THUNDERBOLT', 'THUNDER_WAVE', 'BODY_SLAM', 'AGILITY']),
    T('Machamp', ('FIGHTING', 'FIGHTING'), 55, 175, 165, 125, 95, 95,
      ['KARATE_CHOP', 'BODY_SLAM', 'LEER', 'SEISMIC_TOSS']),
]


def main():
    n = 60
    if '--seeds' in sys.argv:
        n = int(sys.argv[sys.argv.index('--seeds') + 1])
    seeds = list(range(7000, 7000 + n))
    brains = [DamageBrain(), StatusBrain(), StageBrain(), SwitchBrain()]

    for plabel, pb in (('damage-only player', DamageBrain()),
                       ('full-capability player', SwitchBrain())):
        print(f'\n=== vs {plabel} ===')
        print(f'{"enemy brain":<16}{"win%":>7}{"enemy left":>12}'
              f'{"player left":>13}{"turns":>7}')
        prev = None
        for b in brains:
            w = 0; el = pl = tn = 0.0
            for s in seeds:
                r = BT.run_battle(b, pb, ENEMY_TEAM, PLAYER_TEAM, s)
                w += r['enemy_won']; el += r['e_left']
                pl += r['p_left']; tn += r['turns']
            k = len(seeds)
            wr = 100 * w / k
            delta = '' if prev is None else f'   ({wr - prev:+.0f} pts)'
            print(f'{b.label:<16}{wr:>6.0f}%{el/k:>12.2f}{pl/k:>13.2f}'
                  f'{tn/k:>7.1f}{delta}')
            prev = wr


if __name__ == '__main__':
    main()
