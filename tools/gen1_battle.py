"""Full-fidelity gen-1 battle simulator: damage, status, stat stages, switching.

This is the model the earlier work was missing. Each mechanic is layered so its
marginal value can be measured on its own, which is how status was shown to be
worth 37% -> 73% win rate while exact optimal *damage* play was worth 0%.

Exact solving does not survive this state space (HP alone is ~20-40k states;
status multiplies by 9, stat stages by 10^4-10^5, switching by team state), so
this simulator is the substrate for an approximate teacher - MCTS with regret
matching for the simultaneous moves - rather than for value iteration.

Move mechanics beyond damage and status live in `gen1_effects.py`, which covers
confusion, multi-hit, recoil, crits, trapping, two-turn charges, Bide/Thrash,
screens, Leech Seed, Mirror Move, Metronome, OHKO, self-destruct and the rest -
everything the 391 real trainer parties actually use.

Still not modelled, and absent from every real trainer party: Substitute,
Counter, Mimic, Transform, item use, partial trapping's attacker lock.
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_damage as G
import gen1_effects as EF
import gen1_stages as SG
import gen1_status as ST

MOVETABLE = None      # set by load()
HEAL_EFFECT = 56
REST = G.MOVES['REST']
MAX_TURNS = 300


METRONOME_POOL = []


def load(rom):
    global MOVETABLE, METRONOME_POOL
    MOVETABLE = G.load_move_table(rom)
    # Metronome rolls any move; restrict to ones that resolve without recursion
    # or their own volatile bookkeeping, which is where a fabricated strategy
    # would otherwise creep in.
    skip = {EF.METRONOME, EF.MIRROR_MOVE, EF.BIDE, EF.THRASH, EF.CHARGE,
            EF.FLY, EF.OHKO, EF.EXPLODE}
    METRONOME_POOL = sorted(
        name for name, num in G.MOVES.items()
        if num in MOVETABLE and MOVETABLE[num]['power'] > 0
        and MOVETABLE[num]['effect'] not in skip)
    return MOVETABLE


def mon(name, types, level, hp, atk, dfn, spc, spe, moves):
    T = G.TYPES
    m = dict(name=name, types=(T[types[0]], T[types[1]]), level=level,
             hp=hp, maxhp=hp, atk=atk, dfn=dfn, spc=spc, spe=spe,
             moves=moves, status=ST.NONE, sleep_turns=0, stages={})
    return EF.init(m)


def reset(m):
    """A copy at full health. Stages clear on switch out, status does not."""
    c = dict(m)
    c['hp'] = c['maxhp']
    c['status'] = ST.NONE
    c['sleep_turns'] = 0
    c['stages'] = {}
    c['types'] = tuple(m['types'])       # Conversion can have rewritten these
    c['focus_energy'] = False
    return EF.init(c)


from functools import lru_cache


@lru_cache(maxsize=200_000)
def _dist(move_id, level, atk, spc, dfn, dsp, atypes, dtypes):
    """Cached damage distribution. MCTS rollouts hit this millions of times and
    recomputing the oracle each call dominates the runtime otherwise."""
    rec = MOVETABLE[move_id]
    return tuple(G.damage_outcomes(rec, level, atk, spc, dfn, dsp,
                                   atypes, dtypes, buckets=3,
                                   model_accuracy=True))


def _dist_for(rec, a, d):
    return _dist(rec['num'], a['level'],
                 SG.effective(a, 'atk', ST.effective_attack(a)),
                 SG.effective(a, 'spc'),
                 SG.effective(d, 'dfn'), SG.effective(d, 'spc'),
                 tuple(a['types']), tuple(d['types']))


@lru_cache(maxsize=400_000)
def _expected(move_id, level, atk, spc, dfn, dsp, atypes, dtypes, accmul):
    dist = _dist(move_id, level, atk, spc, dfn, dsp, atypes, dtypes)
    return sum(p * dm for p, dm in dist) * accmul


@lru_cache(maxsize=400_000)
def _expected_for_state(move_id, power, effect, level,
                        atk, spc, status, atk_stage, spc_stage, acc_stage,
                        dfn, dsp, dfn_stage, dsp_stage, eva_stage,
                        atypes, dtypes):
    """Expected damage keyed before stage/status resolution.

    MCTS clones mons for every rollout, so caching only the resolved damage
    distribution still repeated the Python stage and accuracy calculations on
    every clone. This cache keeps the exact existing formula but shares it
    across equivalent battle states.
    """
    if power == 0 and effect != G.SPECIAL_DAMAGE_EFFECT:
        return 0
    if status == ST.BURN:
        atk //= 2
    atk = SG.modify(max(1, atk), atk_stage)
    spc = SG.modify(spc, spc_stage)
    dfn = SG.modify(dfn, dfn_stage)
    dsp = SG.modify(dsp, dsp_stage)
    an, ad = SG.RATIOS[acc_stage + 6]
    en, ed = SG.RATIOS[-eva_stage + 6]
    accmul = (an / ad) * (en / ed)
    return _expected(move_id, level, atk, spc, dfn, dsp, atypes, dtypes, accmul)


def expected_damage(rec, a, d):
    """Expected damage including stages, status and accuracy.

    Cached on the resolved stats rather than the mon objects: the MCTS rollout
    policy asks for this several million times per dataset, and recomputing the
    stage lookups each call was 60% of total runtime.
    """
    ast = a.get('stages', {})
    dst = d.get('stages', {})
    mult = EF.expected_multiplier(rec['effect'])
    return mult * _expected_for_state(
        rec['num'], rec['power'], rec['effect'], a['level'],
        a['atk'], a['spc'], a.get('status', ST.NONE),
        ast.get(SG.ATTACK, 0), ast.get(SG.SPECIAL, 0), ast.get(SG.ACCURACY, 0),
        d['dfn'], d['spc'], dst.get(SG.DEFENSE, 0), dst.get(SG.SPECIAL, 0),
        dst.get(SG.EVASION, 0), tuple(a['types']), tuple(d['types']))


def sample_damage(rec, a, d, rng):
    dist = _dist_for(rec, a, d)
    if rng.random() > SG.accuracy_multiplier(a, d):
        return 0                      # accuracy/evasion stages
    r, acc = rng.random(), 0.0
    for p, dm in dist:
        acc += p
        if r <= acc:
            return dm
    return dist[-1][1]


def resolve_move(me, foe, idx, rng, _depth=0):
    """Apply one move. Returns a short tag describing what happened."""
    if not isinstance(idx, int) or not 0 <= idx < len(me['moves']):
        # Seen once as a bare IndexError during an MCTS playthrough evaluation
        # and not reproduced in 335 battles since. Real trainer parties have
        # Pokemon with fewer than four moves, which POOL never did, so an action
        # index that outlives its Pokemon is newly possible. A named failure
        # beats an IndexError six frames deep if it happens mid-generation.
        raise ValueError(
            f'illegal move index {idx!r} for {me["name"]} with '
            f'{len(me["moves"])} moves {me["moves"]} '
            f'(charging={me.get("charging")}, thrash={me.get("thrash")}, '
            f'last_move={me.get("last_move")})')
    rec = MOVETABLE[G.MOVES[me['moves'][idx]]]
    name = me['moves'][idx]
    me['last_move'] = name

    tag = EF_resolve_special(me, foe, rec, name, rng, _depth)
    if tag is not None:
        return tag

    if rec['effect'] == HEAL_EFFECT:
        if rec['num'] == REST:
            me['hp'] = me['maxhp']
            me['status'] = ST.SLEEP
            me['sleep_turns'] = 2
        else:
            me['hp'] = min(me['maxhp'], me['hp'] + me['maxhp'] // 2)
        return 'heal'

    stat = SG.stat_effect(rec)
    if stat is not None and rec['power'] == 0:
        which, delta, on_self, _ = stat
        target = me if on_self else foe
        if not on_self and rng.random() > (rec['acc'] / 256.0):
            return 'miss'
        SG.apply_stage(target, which, delta)
        return 'stage'

    chance, status = ST.landing_chance(rec, foe['status'], tuple(foe['types']))
    if rec['power'] == 0:
        if chance and rng.random() < chance:
            ST.apply_status(foe, status, rng)
            return 'status'
        return 'miss'

    dmg = sample_damage(rec, me, foe, rng)
    if dmg == 0 and rec['effect'] == EF.JUMP_KICK:
        me['hp'] = max(0, me['hp'] - 1)       # gen-1 crash damage is 1 HP
        return 'miss'
    dmg = dmg * EF.multi_hit_count(rec['effect'], rng) if rec['effect'] in (
        EF.MULTI_HIT, EF.TWICE, EF.TWINEEDLE) else dmg
    dmg //= EF.screen_divisor(foe, rec)
    if dmg and rng.random() < EF.crit_chance(me, name):
        dmg = dmg * 2                          # gen-1 crit doubles the level term
    foe['hp'] = max(0, foe['hp'] - dmg)
    foe['bide_dmg'] = foe.get('bide_dmg', 0) + dmg
    if dmg and foe.get('rage') and foe['hp'] > 0:
        SG.apply_stage(foe, SG.ATTACK, 1)      # Rage builds when hit
    if dmg and rec['effect'] == EF.RECOIL:
        me['hp'] = max(0, me['hp'] - max(1, dmg // 4))
    if dmg and rec['effect'] == EF.DREAM_EATER:
        me['hp'] = min(me['maxhp'], me['hp'] + dmg // 2)
    if rec['effect'] == EF.HYPER_BEAM and foe['hp'] > 0:
        me['recharge'] = True
    if foe['hp'] > 0:
        if chance and rng.random() < chance:
            ST.apply_status(foe, status, rng)
        if rec['effect'] == EF.CONFUSION_SIDE and rng.random() < SG.SIDE_EFFECT_CHANCE:
            EF.start_confusion(foe, rng)
        if rec['effect'] == EF.TRAPPING and dmg:
            foe['trapped'] = EF.trap_turns(rng)
            foe['trap_dmg'] = dmg
        if stat is not None and stat[3] and rng.random() < SG.SIDE_EFFECT_CHANCE:
            SG.apply_stage(foe, stat[0], stat[1])
    return 'hit'


def EF_resolve_special(me, foe, rec, name, rng, depth=0):
    """Mechanics that are not "deal damage, maybe apply a status".

    Returns a tag when it handled the move, or None to fall through to the
    ordinary path. Ordered so the cheapest and most common come first.
    """
    eff = rec['effect']

    # Whirlwind and Roar simply fail against a trainer in gen 1. 90 of the
    # unmodelled occurrences in the real roster, and doing nothing is correct.
    if eff == EF.FORCED_SWITCH:
        return 'fail'
    if eff == EF.PAY_DAY:
        return None                       # coins only; damage path is correct

    if eff == EF.CONFUSION:               # Confuse Ray, Supersonic
        if rng.random() > (rec['acc'] / 256.0):
            return 'miss'
        EF.start_confusion(foe, rng)
        return 'confuse'

    if eff == EF.FOCUS_ENERGY:
        me['focus_energy'] = True         # gen-1 bug: this makes crits rarer
        return 'focus'

    if eff in (EF.LIGHT_SCREEN, EF.REFLECT):
        me['light_screen' if eff == EF.LIGHT_SCREEN else 'reflect'] = True
        return 'screen'

    if eff == EF.MIST:
        me['mist'] = True
        return 'mist'

    if eff == EF.HAZE:
        me['stages'] = {}
        foe['stages'] = {}
        return 'haze'

    if eff == EF.LEECH_SEED:
        if G.TYPES['GRASS'] in foe['types'] or foe.get('seeded'):
            return 'fail'
        if rng.random() > (rec['acc'] / 256.0):
            return 'miss'
        foe['seeded'] = True
        return 'seed'

    if eff == EF.CONVERSION:
        me['types'] = tuple(foe['types'])
        return 'convert'

    if eff == EF.SUPER_FANG:
        if rng.random() > (rec['acc'] / 256.0):
            return 'miss'
        foe['hp'] = max(0, foe['hp'] - max(1, foe['hp'] // 2))
        return 'hit'

    if eff == EF.OHKO:
        # Fails outright against a faster target, then rolls accuracy.
        if effective_speed(me) < effective_speed(foe):
            return 'fail'
        if rng.random() > (rec['acc'] / 256.0):
            return 'miss'
        foe['hp'] = 0
        return 'hit'

    if eff == EF.EXPLODE:
        # Halves the target's Defence, then the user faints regardless.
        saved = foe['dfn']
        foe['dfn'] = max(1, saved // 2)
        try:
            dmg = sample_damage(rec, me, foe, rng)
        finally:
            foe['dfn'] = saved
        foe['hp'] = max(0, foe['hp'] - dmg)
        me['hp'] = 0
        return 'explode'

    if eff == EF.DREAM_EATER:
        if foe.get('status') != ST.SLEEP:
            return 'fail'
        return None                       # falls through, drain handled below

    if eff in (EF.CHARGE, EF.FLY):
        if me.get('charging') == name:
            me['charging'] = None
            me['invulnerable'] = False
            return None                   # second turn: resolve as damage
        me['charging'] = name
        me['invulnerable'] = (eff == EF.FLY)
        return 'charge'

    if eff == EF.THRASH:
        if me.get('thrash', 0) <= 0:
            me['thrash'] = rng.randrange(3, 5)
        me['thrash'] -= 1
        if me['thrash'] <= 0:
            EF.start_confusion(me, rng)   # thrashing ends in self-confusion
        return None                       # damage resolves normally

    if eff == EF.BIDE:
        if me.get('bide', 0) <= 0:
            me['bide'] = rng.randrange(2, 4)
            me['bide_dmg'] = 0
            return 'bide'
        me['bide'] -= 1
        if me['bide'] > 0:
            return 'bide'
        foe['hp'] = max(0, foe['hp'] - 2 * me.get('bide_dmg', 0))
        me['bide_dmg'] = 0
        return 'hit'

    if eff == EF.RAGE:
        me['rage'] = True
        return None                       # damage resolves normally

    if eff == EF.MIRROR_MOVE:
        copied = foe.get('last_move')
        if copied is None or depth >= 2 or copied not in G.MOVES:
            return 'fail'
        return _resolve_named(me, foe, copied, rng, depth + 1)

    if eff == EF.METRONOME:
        if depth >= 2:
            return 'fail'
        pick = rng.choice(METRONOME_POOL)
        return _resolve_named(me, foe, pick, rng, depth + 1)

    return None


def _resolve_named(me, foe, move_name, rng, depth):
    """Run a move the attacker does not own - Mirror Move and Metronome."""
    saved = list(me['moves'])
    me['moves'] = saved + [move_name]
    try:
        return resolve_move(me, foe, len(saved), rng, _depth=depth)
    finally:
        me['moves'] = saved


def effective_speed(m):
    return SG.effective(m, 'spe', ST.effective_speed(m))


class Team:
    """A side: its Pokemon, which one is active, and switching."""

    def __init__(self, mons):
        self.mons = [reset(m) for m in mons]
        self.active = 0

    @property
    def cur(self):
        return self.mons[self.active]

    def alive(self):
        return [i for i, m in enumerate(self.mons) if m['hp'] > 0]

    def switch_to(self, i):
        out = self.mons[self.active]
        out['stages'] = {}          # stages clear on switch out, status does not
        out['focus_energy'] = False
        EF.init(out)                # so do confusion, screens, seeding, locks
        self.active = i

    def force_next(self):
        live = self.alive()
        if not live:
            return False
        if self.cur['hp'] <= 0:
            self.switch_to(live[0])
        return True


def clone(team):
    """Deep enough copy for search: mon dicts and their mutable stage maps."""
    t = Team.__new__(Team)
    t.mons = []
    for m in team.mons:
        c = dict(m)          # volatile flags are scalars and copy with dict()
        c['stages'] = dict(m.get('stages', {}))
        c['moves'] = list(m['moves'])
        t.mons.append(c)
    t.active = team.active
    return t


def legal_actions(side, allow_switch=True):
    """Move indices, plus ('switch', slot) for each healthy benched Pokemon."""
    acts = list(range(len(side.cur['moves'])))
    if allow_switch:
        acts += [('switch', i) for i in side.alive() if i != side.active]
    return acts


def dead_move(me, foe, i):
    """True when move `i` provably cannot change anything in this state.

    Provably, not probably. Every clause here is a fact about the state, not a
    judgement about which of two real options is better - the difference
    between the two is the difference between removing noise and encoding an
    opinion, and `nn_annotate.dominated_by` is the standing evidence that the
    second one measures worse.

    Note what is deliberately absent: confusion, leech seed, the screens, mist
    and haze all do something in `apply_effect`, so none of them is dead, even
    though the 60-feature vector cannot express any of them. A move being
    invisible to the features is not the same as a move being useless, and
    conflating the two is how Supersonic came to be treated as a no-op.
    """
    rec = MOVETABLE[G.MOVES[me['moves'][i]]]
    eff = rec['effect']

    if eff == EF.FORCED_SWITCH:
        return True                       # Whirlwind and Roar simply fail

    if rec['power'] > 0:
        # an attack the target is immune to does nothing at all
        return G.type_multiplier(rec['type'], tuple(foe['types'])) == 0

    if eff == HEAL_EFFECT:
        # Rest at full health still buys nothing, and costs two turns asleep
        return me['hp'] >= me['maxhp']

    info = ST.status_from_move(rec)
    if info is not None:
        # a status move that cannot land is a wasted turn, and re-applying a
        # status to an already-statused target is the single most common
        # self-evident error the teacher makes
        chance, _ = ST.landing_chance(rec, foe['status'], tuple(foe['types']))
        return chance <= 0.0

    seff = SG.stat_effect(rec)
    if seff is not None:
        stat, delta, on_self, _ = seff
        target = me if on_self else foe
        cur = target.get('stages', {}).get(stat, 0)
        # already pinned at the end the move pushes toward
        return (delta > 0 and cur >= 6) or (delta < 0 and cur <= -6)

    return False


def useful_actions(side, other, allow_switch=True):
    """`legal_actions` minus the moves that provably cannot accomplish anything.

    The search spends its whole budget on the actions it is handed. Handing it
    branches where it re-applies sleep to a sleeping target does not just waste
    the iterations spent there - it dilutes the visit distribution across more
    actions, which is what the confidence filter downstream then reads as
    uncertainty.

    Never returns an empty list: if every move is dead the position is real and
    the search still has to choose something.
    """
    me, foe = side.cur, other.cur
    moves = [i for i in range(len(me['moves'])) if not dead_move(me, foe, i)]
    if not moves:
        moves = list(range(len(me['moves'])))
    if allow_switch:
        moves += [('switch', i) for i in side.alive() if i != side.active]
    return moves


def step(E, P, ea, pa, rng):
    """Advance one turn. Returns False once either side is wiped out."""
    for side, act in ((E, ea), (P, pa)):
        if isinstance(act, tuple):
            side.switch_to(act[1])

    order = [(E, ea, P), (P, pa, E)]
    if effective_speed(P.cur) > effective_speed(E.cur):
        order.reverse()
    for side, act, other in order:
        if isinstance(act, tuple) or side.cur['hp'] <= 0:
            continue
        if not ST.can_act(side.cur, rng):
            continue
        # volatile checks: recharge, trapping, confusion. Trapping also chips.
        trapped_before = side.cur.get('trapped', 0)
        can, why = EF.pre_move(side.cur, rng)
        if not can:
            if why == 'trapped' and trapped_before:
                side.cur['hp'] = max(0, side.cur['hp']
                                     - side.cur.get('trap_dmg', 0))
            continue
        if other.cur['hp'] <= 0:
            continue
        # Fly and Dig leave the user untouchable on the charging turn
        if other.cur.get('invulnerable'):
            continue
        # a locked-in Thrash or a charging two-turn move repeats itself
        forced = side.cur.get('charging')
        if forced is None and side.cur.get('thrash', 0) > 0:
            forced = side.cur.get('last_move')
        if forced is not None and forced in side.cur['moves']:
            act = side.cur['moves'].index(forced)
        resolve_move(side.cur, other.cur, act, rng)

    for side in (E, P):                       # burn/poison chip
        m = side.cur
        if m['hp'] > 0:
            m['hp'] = max(0, m['hp'] - ST.residual_damage(m))
    EF.end_of_turn(E.cur, P.cur)              # Leech Seed drains after chip
    EF.end_of_turn(P.cur, E.cur)
    return E.force_next() and P.force_next()


def action_name(side, act):
    """What the brain actually did, for usage histograms."""
    if isinstance(act, tuple):
        return 'SWITCH'
    return side.cur['moves'][act]


def run_battle(ebrain, pbrain, eteam, pteam, seed, log=None, usage=None):
    rng = random.Random(seed)
    ernd = random.Random(seed ^ 0xE)
    prnd = random.Random(seed ^ 0x50)
    E, P = Team(eteam), Team(pteam)
    turns = 0

    while turns < MAX_TURNS and E.alive() and P.alive():
        turns += 1
        # both sides commit simultaneously: a move index, or ('switch', slot)
        ea = ebrain.choose(E, P, ernd)
        pa = pbrain.choose(P, E, prnd)
        if usage is not None:
            # record before stepping: a switch changes who is active
            usage[action_name(E, ea)] = usage.get(action_name(E, ea), 0) + 1
        if not step(E, P, ea, pa, rng):
            break

    e_left, p_left = len(E.alive()), len(P.alive())
    # Final HP per slot, in the order the teams were passed in. `Team` copies
    # its Pokemon on construction, so the caller's dicts are never touched and
    # damage was previously unrecoverable - which made carrying attrition across
    # battles impossible and every gauntlet a sequence of fresh, full-health
    # fights.
    return dict(enemy_won=p_left == 0 and e_left > 0,
                player_won=e_left == 0 and p_left > 0,
                e_left=e_left, p_left=p_left, turns=turns,
                e_hp=[(m['hp'], m['maxhp'], m['status']) for m in E.mons],
                p_hp=[(m['hp'], m['maxhp'], m['status']) for m in P.mons])
