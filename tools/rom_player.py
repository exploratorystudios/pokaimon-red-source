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

_BASE = _LEARN = None


def tables():
    """The base-stat and learnset tables, built once per process.

    `Player.__init__` used to rebuild both from ~150 .asm files each time. One
    player per run was fine; one per run *per segment* is not, and neither is
    paying for it again in every worker process.
    """
    global _BASE, _LEARN
    if _BASE is None:
        _BASE, _LEARN = RT.base_stats(), RT.learnsets()
    return _BASE, _LEARN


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
        self.led = 0               # battles led, for rotation
        self.fought = 0            # battles entered at all, for roster rotation

    def state(self):
        """The mon as plain values; `growth` travels because evolution changes it."""
        return (self.species, self.is_starter, self.growth, self.exp,
                self.hp_frac, self.status, self.led, self.fought)

    @classmethod
    def from_state(cls, st, BASE, LEARN):
        m = cls.__new__(cls)
        (m.species, m.is_starter, m.growth, m.exp, m.hp_frac, m.status,
         m.led, m.fought) = st
        m.BASE, m.LEARN = BASE, LEARN
        return m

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
        self.BASE, self.LEARN = tables()
        self.team = [PlayerMon(starter, level, self.BASE, self.LEARN,
                               is_starter=True)]
        self.max_team = max_team
        self.catch = catch
        self.log = []
        # every species that has ever been on the team, and how many battles
        # each of them entered. The point of a playthrough dataset is that the
        # enemy sees a varied roster, so "what did the player actually own and
        # actually use" is a measurable property of the run, not a hope.
        self.owned = {starter}
        self.usage = {}            # species -> trainer battles entered
        self.leads = {}            # species -> trainer battles led

    def snapshot(self):
        """Everything mutable, and nothing derived.

        A segment resumes in another process, so this has to survive pickling.
        `BASE` and `LEARN` are ~150 parsed .asm files apiece and identical in
        every process, so they are rebuilt on the far side rather than shipped.
        """
        return dict(team=[m.state() for m in self.team],
                    max_team=self.max_team, catch=self.catch,
                    owned=set(self.owned), usage=dict(self.usage),
                    leads=dict(self.leads), log=list(self.log))

    @classmethod
    def restore(cls, snap):
        p = cls.__new__(cls)
        p.BASE, p.LEARN = tables()
        p.team = [PlayerMon.from_state(st, p.BASE, p.LEARN)
                  for st in snap['team']]
        p.max_team, p.catch = snap['max_team'], snap['catch']
        p.owned, p.usage = set(snap['owned']), dict(snap['usage'])
        p.leads, p.log = dict(snap['leads']), list(snap['log'])
        return p

    def species(self):
        return [m.species for m in self.team]

    def levels(self):
        return [m.level for m in self.team]

    def consider_catch(self, wild, roster='keep'):
        """Take unseen species, and rotate out dead weight when the box is full.

        Without the rotation the team keeps whatever it caught on Route 1 for
        the entire game: a full run ended with a level 3 Weedle and a level 5
        Kakuna still aboard at the Elite Four, so the player was effectively
        fighting the endgame three-handed. A fresh catch replaces the weakest
        member only when it is actually stronger, which is what stops a level 20
        route catch from displacing a level 50 starter.

        `roster='diverse'` is for data generation rather than for realism. The
        level test above is a ratchet: once the party out-levels the routes -
        which happens well before the halfway point, because route encounters
        stay in the teens while the party climbs past 40 - no catch can ever
        displace anyone again, and the last two thirds of the game are fought by
        the same six Pokemon. Measured over a full walk, that is 9 species owned
        across the entire run.

        Diverse mode replaces the *least used* non-starter instead of the
        weakest, one slot per area, and the newcomer arrives trained to the
        party's median level rather than at the level it was found. Both halves
        matter: rotating on usage keeps species turning over, and training the
        newcomer is what makes the rotation survivable - a level 14 route catch
        dropped into a level 45 party is not a team member, it is a free knock
        out, and the enemy AI would learn from states no real player reaches.
        Levelling to the party median rather than above it keeps the curve the
        rest of this module is calibrated against.
        """
        if not self.catch:
            return
        swapped = False
        for lvl, sp in wild:
            have = set(self.species())          # recomputed, or a swap can
            if sp in have or RT.canon(sp)[0] not in META:   # duplicate a species
                continue
            if roster == 'diverse' and sp in self.owned:
                continue           # re-catching what has already been used adds
                                   # no coverage, and costs a slot that a new
                                   # species could have had
            join = lvl
            if roster == 'diverse' and self.team:
                lv = sorted(self.levels())
                join = max(lvl, lv[len(lv) // 2])
            mon = PlayerMon(sp, join, self.BASE, self.LEARN)
            if mon.battle_mon() is None:
                continue
            if len(self.team) < self.max_team:
                self.team.append(mon)
                self.owned.add(sp)
                self.log.append(('catch', f'{sp.title()} L{join}'))
                continue
            # the starter is never rotated out; players do not box it
            droppable = [m for m in self.team if not m.is_starter]
            if not droppable:
                continue
            if roster == 'diverse':
                if swapped:
                    continue       # one turnover per area, or nothing on the
                                   # team ever accumulates a history
                out = min(droppable, key=lambda m: (m.fought, m.level))
                swapped = True
            else:
                out = min(droppable, key=lambda m: m.level)
                if join <= out.level:
                    continue
            self.team[self.team.index(out)] = mon
            self.owned.add(sp)
            self.log.append(('swap', f'{out.species.title()} '
                                     f'L{out.level} -> {sp.title()} L{join}'))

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

    def battle_team(self, size=3, foe=None, rotate=False):
        """The Pokemon taken into this fight, strongest matchup leading.

        Returns (battle mons, the PlayerMon objects behind them) so experience
        can be awarded to exactly the participants.

        `rotate` spreads the lead across the roster instead of always sending
        the best counter. The default ordering is "hardest counter first", which
        is realistic for a player optimising each fight but produces a badly
        skewed distribution for training and evaluation: one Pokemon that happens
        to counter most of the roster ends up in front of the AI for a large
        share of all decisions. Measured on the shipped model, a single Haunter
        accounted for 3,295 of 3,499 decisions in which the enemy had no
        damaging move at all - 38% of every decision in the benchmark, all of
        them states where the enemy's policy cannot matter.

        Rotating orders by fewest battles led, then by matchup, so the AI faces
        a spread of opponents. The starter still always travels.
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
        if rotate:
            # fewest battles led first, matchup only as a tie-break, so the lead
            # moves around the roster instead of settling on one hard counter
            base = {id(pm): i for i, (pm, _) in enumerate(mons)}
            mons.sort(key=lambda p: (p[0].led, base[id(p[0])]))
            chosen = mons[:max(1, size)]
            if not any(pm.is_starter for pm, _ in chosen):
                starter = [p for p in mons if p[0].is_starter][:1]
                if starter:
                    chosen = chosen[:max(0, size - 1)] + starter
        else:
            chosen = [p for p in mons if p[0].is_starter][:1]
            chosen += [p for p in mons if not p[0].is_starter][:max(0, size - len(chosen))]
        # evolutions rename a member in place, so the roster picks up species
        # here rather than only at catch time
        self.owned.update(self.species())
        for pm, _ in chosen:
            pm.fought += 1
            self.usage[pm.species] = self.usage.get(pm.species, 0) + 1
        if chosen:
            chosen[0][0].led += 1
            lead = chosen[0][0].species
            self.leads[lead] = self.leads.get(lead, 0) + 1
        return [bm for _, bm in chosen], [pm for pm, _ in chosen]

    def grind(self, wild, battles, rng, spread=False):
        """Experience from wild encounters on this route, not simulated.

        No trainer bonus, awarded to the lead - which is what a player levelling
        a starter through the grass actually does.

        `spread` adds a second, equal pass aimed at whoever is furthest behind,
        capped at the lead's level. It is additive rather than a redistribution
        on purpose: dividing the same experience over six Pokemon would drop the
        top of the curve, and the whole `wild_battles` knob is calibrated
        against the gym leaders' levels through exactly that top. So the lead
        gets what it always got - Brock still meets a level 14-15 party - and
        the bench catches up on top of it, which is what a player raising a new
        team member actually spends the extra time in the grass doing.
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
        if not spread:
            return
        for _ in range(battles):
            top = max(m.level for m in self.team)
            behind = [m for m in self.team if m.level < top]
            if not behind:
                break
            worst = min(behind, key=lambda m: m.level)
            lvl, sp = rng.choice(wild)
            meta = META.get(RT.canon(sp)[0])
            if not meta:
                continue
            self.log += worst.gain(int(meta['base_exp'] * lvl / 7))

    def heal(self):
        """A Pokemon Centre: full health and status cleared, for everyone."""
        for m in self.team:
            m.hp_frac = 1.0
            m.status = 0
