"""A simulated player who progresses: gains levels, evolves, rotates a team.

The enemy AI is deployed against a human who arrives at each trainer with a team
shaped by everything before it. Training against fixed level-55 teams, or even
against level-matched random parties, never produces that. This models the other
side of the battle so the distribution is the real one.

Gen-1 accurate where it is cheap to be:

  - experience is `base_exp * level / 7`, times 1.5 for a trainer battle, split
    between participants
  - level comes from the growth-rate polynomial in data/growth_rates.asm,
    which is the same table the ROM indexes
  - evolution by level from evos_moves.asm, carrying experience across
  - movesets are re-derived at each level, so a Charmander that hits 9 has Ember

Deliberately simple, and flagged as modelling choices rather than facts:

  - **grinding is a tunable, and it is load-bearing.** Trainer battles alone
    leave the team badly under-levelled: a 3-Pokemon rotation reaches Brock at
    level 7 against his 12-14, because gen 1 splits experience between
    participants and a real player also fights everything in the grass on the
    way. `wild_battles` adds that back, awarding route-appropriate experience
    without simulating the battles - a wild Rattata is a rounding error
    strategically but not economically. Calibrate it against the gym leaders'
    levels, which is what `nn_playthrough.py --trace` prints.
  - catching is "take the first thing on the route you do not already have",
    capped at `max_team`
  - the lead is whichever team member has the best type matchup, which is a
    stand-in for a human's judgement, not a claim about it
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
import gen1_damage as G
import rom_trainers as RT

GROWTH_NAMES = ['MEDIUM_FAST', 'SLIGHTLY_FAST', 'SLIGHTLY_SLOW',
                'MEDIUM_SLOW', 'FAST', 'SLOW']
TRAINER_BONUS = 1.5


def growth_rates():
    """[(a, b, c, d, e)] for a/b*n^3 + c*n^2 + d*n - e."""
    out = []
    for line in open(os.path.join(ROOT, 'data/growth_rates.asm')):
        m = re.match(r'\s*growth_rate\s+(-?\d+),\s*(-?\d+),\s*(-?\d+),'
                     r'\s*(-?\d+),\s*(-?\d+)', line.split(';')[0])
        if m:
            out.append(tuple(int(x) for x in m.groups()))
    return out


RATES = growth_rates()


def _species_meta():
    """species -> (base_exp, growth index, evolve level, evolves into)."""
    out = {}
    d = os.path.join(ROOT, 'data/pokemon/base_stats')
    for fn in os.listdir(d):
        if not fn.endswith('.asm'):
            continue
        txt = open(os.path.join(d, fn)).read()
        be = re.search(r'db (\d+) ; base exp', txt)
        gr = re.search(r'db GROWTH_(\w+) ; growth rate', txt)
        if be and gr:
            key = fn[:-4].upper()
            out[key] = dict(base_exp=int(be.group(1)),
                            growth=GROWTH_NAMES.index(gr.group(1)),
                            evolve=None)
    cur = None
    for line in open(os.path.join(ROOT, 'data/pokemon/evos_moves.asm')):
        s = line.split(';')[0].strip()
        m = re.match(r'(\w+)EvosMoves:', s)
        if m:
            cur = m.group(1).upper()
            continue
        m = re.match(r'db\s+EVOLVE_LEVEL,\s*(\d+),\s*([A-Z_0-9]+)$', s)
        if m and cur in out and out[cur]['evolve'] is None:
            out[cur]['evolve'] = (int(m.group(1)), m.group(2))
    return out


META = _species_meta()


def exp_for_level(level, growth):
    a, b, c, d, e = RATES[growth]
    return a * level ** 3 // b + c * level ** 2 + d * level - e


def level_for_exp(exp, growth):
    lv = 1
    while lv < 100 and exp_for_level(lv + 1, growth) <= exp:
        lv += 1
    return lv


def exp_from_defeating(species, level, participants=1):
    """Gen-1 trainer-battle experience, split between participants."""
    meta = META.get(RT.canon(species)[0])
    if not meta:
        return 0
    return int(meta['base_exp'] * level / 7 * TRAINER_BONUS) // max(1, participants)


class PlayerMon:
    """One team member, tracked by experience rather than by level."""

    def __init__(self, species, level, BASE, LEARN, is_starter=False):
        self.species = species
        self.is_starter = is_starter
        self.BASE, self.LEARN = BASE, LEARN
        key = RT.canon(species)[0]
        self.growth = META.get(key, {}).get('growth', 0)
        self.exp = exp_for_level(level, self.growth)
        self.hp_frac = 1.0
        self.status = 0            # carried between battles until a Centre

    @property
    def level(self):
        return level_for_exp(self.exp, self.growth)

    def gain(self, amount):
        """Returns a list of (kind, detail) events, for the progression log."""
        before = self.level
        self.exp += amount
        events = []
        after = self.level
        if after > before:
            events.append(('level', f'{self.species.title()} -> L{after}'))
        ev = META.get(RT.canon(self.species)[0], {}).get('evolve')
        if ev and after >= ev[0]:
            self.species = ev[1]
            key = RT.canon(self.species)[0]
            # experience carries across; the growth rate can change with the line
            self.growth = META.get(key, {}).get('growth', self.growth)
            events.append(('evolve', f'-> {self.species.title()}'))
        return events

    def battle_mon(self):
        """Materialise at the current level, with the moveset that implies.

        Returns None once fainted. The old `max(1, ...)` floor meant a knocked
        out Pokemon came back with 1 HP and could still be sent out, so no
        amount of damage ever removed anything from the team.
        """
        if self.hp_frac <= 0:
            return None
        m = RT.build_mon(self.species, self.level, self.BASE, self.LEARN)
        if m is None:
            return None
        m['hp'] = max(1, int(m['maxhp'] * self.hp_frac))
        m['status'] = self.status
        return m


class Player:
    """A team that carries forward across battles."""

    def __init__(self, starter='CHARMANDER', level=5, max_team=6, catch=True):
        self.BASE, self.LEARN = RT.base_stats(), RT.learnsets()
        self.team = [PlayerMon(starter, level, self.BASE, self.LEARN,
                               is_starter=True)]
        self.max_team = max_team
        self.catch = catch
        self.log = []

    def species(self):
        return [m.species for m in self.team]

    def levels(self):
        return [m.level for m in self.team]

    def consider_catch(self, wild):
        """Take unseen species, and rotate out dead weight when the box is full.

        Without the rotation the team keeps whatever it caught on Route 1 for
        the entire game: a full run ended with a level 3 Weedle and a level 5
        Kakuna still aboard at the Elite Four, so the player was effectively
        fighting the endgame three-handed. A fresh catch replaces the weakest
        member only when it is actually stronger, which is what stops a level 20
        route catch from displacing a level 50 starter.
        """
        if not self.catch:
            return
        for lvl, sp in wild:
            have = set(self.species())          # recomputed, or a swap can
            if sp in have or RT.canon(sp)[0] not in META:   # duplicate a species
                continue
            mon = PlayerMon(sp, lvl, self.BASE, self.LEARN)
            if mon.battle_mon() is None:
                continue
            if len(self.team) < self.max_team:
                self.team.append(mon)
                self.log.append(('catch', f'{sp.title()} L{lvl}'))
                continue
            # the starter is never rotated out; players do not box it
            droppable = [m for m in self.team if not m.is_starter]
            if not droppable:
                continue
            weakest = min(droppable, key=lambda m: m.level)
            if lvl > weakest.level:
                self.team[self.team.index(weakest)] = mon
                self.log.append(('swap', f'{weakest.species.title()} '
                                         f'L{weakest.level} -> {sp.title()} L{lvl}'))

    def award(self, defeated, participants=None):
        """Experience goes to the Pokemon that *took part*, not the whole box.

        Gen 1 divides by the number of participants, not by party size. Awarding
        it party-wide instead left a solo-ish Charmander at level 6 for Brock
        against the game's own 12-14, because five caught Pokemon that never
        entered the fight were diluting every payout.
        """
        pool = participants if participants is not None else self.team
        pool = [m for m in pool if m.hp_frac > 0]
        if not pool:
            return
        for species, level in defeated:
            per = exp_from_defeating(species, level, len(pool))
            for m in pool:
                self.log += m.gain(per)

    def battle_team(self, size=3, foe=None):
        """The Pokemon taken into this fight, strongest matchup leading.

        Returns (battle mons, the PlayerMon objects behind them) so experience
        can be awarded to exactly the participants.
        """
        mons = []
        for pm in self.team:
            bm = pm.battle_mon()
            if bm is not None:
                mons.append((pm, bm))
        if not mons:
            return []
        if foe is not None:
            def score(pair):
                _, bm = pair
                out = max((BT.expected_damage(BT.MOVETABLE[G.MOVES[mv]], bm, foe)
                           for mv in bm['moves']), default=0.0)
                return out / max(1, bm['maxhp']) + bm['level'] / 100.0
            mons.sort(key=score, reverse=True)
        else:
            mons.sort(key=lambda p: p[1]['level'], reverse=True)
        # The starter always travels. Without this, experience goes only to
        # whoever is already strongest, the starter stops participating and
        # stalls - a full run left Charmeleon at level 24 while the rest of the
        # team reached 58. Players do not play that way.
        chosen = [p for p in mons if p[0].is_starter][:1]
        chosen += [p for p in mons if not p[0].is_starter][:max(0, size - len(chosen))]
        return [bm for _, bm in chosen], [pm for pm, _ in chosen]

    def grind(self, wild, battles, rng):
        """Experience from wild encounters on this route, not simulated.

        No trainer bonus, awarded to the lead - which is what a player levelling
        a starter through the grass actually does.
        """
        if not wild or battles <= 0 or not self.team:
            return
        lead = max(self.team, key=lambda m: m.level)
        for _ in range(battles):
            lvl, sp = rng.choice(wild)
            meta = META.get(RT.canon(sp)[0])
            if not meta:
                continue
            self.log += lead.gain(int(meta['base_exp'] * lvl / 7))

    def heal(self):
        """A Pokemon Centre: full health and status cleared, for everyone."""
        for m in self.team:
            m.hp_frac = 1.0
            m.status = 0
