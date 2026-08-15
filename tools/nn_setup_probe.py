"""Does the trainer set up, attack, both, or neither - and does the boost pay?

`nn_stall_probe.py` counts turns that did nothing, which catches Lovely Kiss
re-cast on a sleeping target but scores a Swords Dance taken under a lethal
threat exactly like one taken while safe. Both are "stat". Neither is strategy.
This is the Gen 1 port of pokecrystal's `nn_strategy_probe.py`, narrowed to the
setup axis (switching is deliberately out of scope here).

Every *battle* the trainer fights lands in one of four buckets:

  both      it boosted and then landed a KO with that same Pokemon
  setup     it boosted and never cashed it in - a wasted turn with a stat
            change attached, which is the failure mode `converted` exists for
  attack    it never boosted; it just hit things
  neither   it neither boosted nor dealt a KO

Plus the two context rates that say whether the gate is pointing the right way,
which is the measurement that caught the incumbent `StageBrain` playing
backwards (1.0% setup in a free window, 23.8% with the target awake):

  setup | safe     of the turns where setup was available and safe, took it
  setup | unsafe   of the turns where it was available and NOT safe, took it

A good heuristic has the first high and the second near zero. A policy that
never sets up scores 0/0 and is not "safe", it is `attack`, so both numbers are
reported and neither means anything alone.

`stall` and `long share` are carried through from `nn_stall_probe` because they
remain the benchmark this project scores on: a setup teacher that wins by
turning every fight into a 100-turn boost loop has not improved anything.

    python nn_setup_probe.py --brains status,stage,setup --runs 3
    python nn_setup_probe.py out/nn_model.npz --brains setup --runs 3
"""
import argparse
import collections
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
BT.load(os.path.join(ROOT, 'pokered.gbc'))

import ai_setup_teacher as SU
import gen1_damage as G
import gen1_stages as SG
import gen1_status as ST
import parallel_eval as PE
import rom_player as RP
import rom_progression as RPG
from nn_gauntlet import is_town
from nn_playthrough import LEVEL_MARGIN

LONG = 60
# consecutive stat moves by one Pokemon before we call it a lock rather than setup
LOCK = 20


def action_kind(side, other, act):
    """The stall-probe classes, so the two tools stay comparable."""
    if isinstance(act, tuple):
        return 'switch'
    rec = BT.MOVETABLE[G.MOVES[side.cur['moves'][act]]]
    if rec['effect'] == BT.HEAL_EFFECT:
        return 'heal'
    if BT.expected_damage(rec, side.cur, other.cur) > 0:
        return 'damage'
    if SG.stat_effect(rec) is not None:
        return 'stat'
    chance, _ = ST.landing_chance(rec, other.cur['status'],
                                  tuple(other.cur['types']))
    return 'status' if chance > 0 else 'NOTHING'


def is_setup_move(side, other, act):
    """A pure stat move that can still move a stage in the direction it pushes.

    Deliberately independent of `SetupBrain`'s own gate: scoring a brain with
    its own definition of a good setup move would make the probe agree with it
    by construction.
    """
    if isinstance(act, tuple):
        return False
    rec = BT.MOVETABLE[G.MOVES[side.cur['moves'][act]]]
    if rec['power'] != 0:
        return False
    eff = SG.stat_effect(rec)
    if eff is None:
        return False
    stat, delta, on_self, side_effect = eff
    if side_effect:
        return False
    target = side.cur if on_self else other.cur
    cur = target.get('stages', {}).get(stat, 0)
    return not ((delta > 0 and cur >= 6) or (delta < 0 and cur <= -6))


def setup_available(side, other):
    return any(is_setup_move(side, other, i)
               for i in range(len(side.cur['moves'])))


def position_safe(side, other):
    """The probe's own safety test, again independent of the brain's.

    Safe means the foe needs more than two turns to kill us from here, counting
    a foe that cannot act as no threat at all.
    """
    me, foe = side.cur, other.cur
    inc = SU.threat(me, foe)
    if inc <= 0:
        return True
    return inc * 2 < me['hp'] and me['hp'] / me['maxhp'] >= 0.5


def probe(spec, runs, seed0=90000, player='status'):
    st = dict(bucket=collections.Counter(), kind=collections.Counter(),
              kind_long=collections.Counter(), lens=[],
              safe_off=0, safe_on=0, unsafe_off=0, unsafe_on=0,
              win_off=0, win_on=0, awake_off=0, awake_on=0,
              runs=[], locks_live=0, locks_dead=0)
    for r in range(runs):
        seed = seed0 + r
        player_obj = RP.Player(starter='CHARMANDER')
        rng = random.Random(seed)
        battles = 0
        for mc, fights, wild in RPG.chunks(starter='CHARMANDER'):
            local = [m['level'] for _, _, mm in fights for m in mm]
            cap = max(local + player_obj.levels() + [5]) + LEVEL_MARGIN
            near = [(l, s) for l, s in wild if l <= cap]
            player_obj.consider_catch(near)
            player_obj.grind(near, 3, rng)
            if is_town(mc):
                player_obj.heal()
            for label, idx, eteam in fights:
                pteam, parts = player_obj.battle_team(size=3, foe=eteam[0])
                if not pteam:
                    player_obj.heal()
                    continue
                brain, opp = PE._build(spec), PE._build((player, {}))
                E, P = BT.Team(eteam), BT.Team(pteam)
                ernd = random.Random(seed ^ 0xE)
                prnd = random.Random(seed ^ 0x50)
                rr = random.Random(seed * 977 + battles)

                turns, kinds = 0, []
                # per-Pokemon: did it boost, and did it later take a KO
                boosted, converted = set(), set()
                # Consecutive stat moves by the same Pokemon. A boost loop is
                # invisible to every other number here - it reads as a healthy
                # `stat` share and a long battle - which is how a Geodude that
                # used Defense Curl 300 times in a row shipped twice. See
                # AI_IMPROVEMENT_NOTES.md "The capped stat move lock".
                stat_run = collections.defaultdict(int)
                p_alive_before = len(P.alive())
                kos = 0
                while turns < BT.MAX_TURNS and E.alive() and P.alive():
                    turns += 1
                    ea = brain.choose(E, P, ernd)
                    pa = opp.choose(P, E, prnd)

                    if setup_available(E, P):
                        took = is_setup_move(E, P, ea)
                        if position_safe(E, P):
                            st['safe_on' if took else 'safe_off'] += 1
                        else:
                            st['unsafe_on' if took else 'unsafe_off'] += 1
                        # §"Sleep windows and setup moves" scored StageBrain at
                        # 1.0% here and 23.8% below, i.e. exactly backwards.
                        if SU.free_turns(P.cur) > 0:
                            st['win_on' if took else 'win_off'] += 1
                        else:
                            st['awake_on' if took else 'awake_off'] += 1
                    if is_setup_move(E, P, ea):
                        boosted.add(E.active)

                    kind = action_kind(E, P, ea)
                    kinds.append(kind)
                    if kind == 'stat':
                        stat_run[E.active] += 1
                        if stat_run[E.active] == LOCK:
                            # a lock with a usable move is a policy bug; a lock
                            # with nothing live is the matchup's floor, and the
                            # two need to be counted apart or the metric is noise
                            live = any(not BT.dead_move(E.cur, P.cur, i)
                                       for i in range(len(E.cur['moves'])))
                            st['locks_live' if live else 'locks_dead'] += 1
                    elif stat_run[E.active]:
                        st['runs'].append(stat_run[E.active])
                        stat_run[E.active] = 0
                    active_before = E.active
                    alive_before = len(P.alive())
                    alive = BT.step(E, P, ea, pa, rr)
                    if len(P.alive()) < alive_before:
                        kos += 1
                        if active_before in boosted:
                            converted.add(active_before)
                    if not alive:
                        break

                if boosted:
                    st['bucket']['both' if converted else 'setup'] += 1
                else:
                    st['bucket']['attack' if kos else 'neither'] += 1
                for v in stat_run.values():
                    if v:
                        st['runs'].append(v)
                st['lens'].append(turns)
                for k in kinds:
                    st['kind'][k] += 1
                    if turns >= LONG:
                        st['kind_long'][k] += 1

                battles += 1
                for pm, m in zip(parts, P.mons):
                    pm.hp_frac = m['hp'] / max(1, m['maxhp'])
                    pm.status = m['status']
                if len(P.alive()):
                    player_obj.award([(m['name'].upper(), m['level'])
                                      for m in eteam], parts)
                if all(m.hp_frac <= 0 for m in player_obj.team):
                    player_obj.heal()
    return st


def pct(num, den):
    return '-' if not den else f'{100.0 * num / den:.0f}%'


def report(tag, st):
    lens = sorted(st['lens'])
    n = max(1, len(lens))
    long_n = sum(1 for x in lens if x >= LONG)
    b = st['bucket']
    tot = max(1, sum(b.values()))
    kt = max(1, sum(st['kind'].values()))
    print(f'\n=== {tag} ===')
    print(f'  {n} battles: median {lens[n // 2]} turns, '
          f'90th pct {lens[int(n * 0.9)]}, over {LONG} turns {pct(long_n, n)}')
    print('  battles      :', ' '.join(
        f'{k}={pct(b[k], tot)}' for k in ('both', 'setup', 'attack', 'neither')))
    conv = b['both'] + b['setup']
    print(f'  converted    : {pct(b["both"], conv)} '
          f'of the {conv} battles it boosted in')
    print(f'  setup | safe : {pct(st["safe_on"], st["safe_on"] + st["safe_off"])}'
          f'   ({st["safe_on"] + st["safe_off"]} chances)')
    print(f'  setup |unsafe: '
          f'{pct(st["unsafe_on"], st["unsafe_on"] + st["unsafe_off"])}'
          f'   ({st["unsafe_on"] + st["unsafe_off"]} chances)')
    print(f'  setup |window: {pct(st["win_on"], st["win_on"] + st["win_off"])}'
          f'   ({st["win_on"] + st["win_off"]} chances, foe cannot act)')
    print(f'  setup | awake : {pct(st["awake_on"], st["awake_on"] + st["awake_off"])}'
          f'   ({st["awake_on"] + st["awake_off"]} chances)')
    runs = sorted(st['runs'])
    if runs:
        long_runs = sum(1 for r in runs if r >= LOCK)
        print(f'  boost runs   : median {runs[len(runs) // 2]}, '
              f'90th pct {runs[int(len(runs) * 0.9)]}, max {runs[-1]}  '
              f'({pct(long_runs, len(runs))} reached {LOCK}+)')
    print(f'  locks        : {st["locks_live"]} with a live move (BUG), '
          f'{st["locks_dead"]} with nothing live (matchup floor)')
    print(f'  stall (NOTHING): {pct(st["kind"]["NOTHING"], kt)}'
          f'   action mix:',
          {k: pct(v, kt) for k, v in st['kind'].most_common()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='*', help='trained .npz policies to score')
    ap.add_argument('--brains', default='status,stage,setup',
                    help='comma-separated heuristic brains to score')
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--player', default='status')
    ap.add_argument('--guard', action='store_true',
                    help='score models behind the dead-move mask, as the ROM '
                         'guard does, rather than raw argmax')
    a = ap.parse_args()

    specs = [(b, (b, {})) for b in a.brains.split(',') if b]
    # the ROM ships AIPolicyGuardArm, which reads the feature columns; the
    # state-based guard is a different (and measurably different) rule, so
    # --guard has to mean the one that actually runs on hardware
    kind = 'nnfixed_fguard' if a.guard else 'nnfixed'
    specs += [(os.path.basename(os.path.dirname(m)) + '/' + os.path.basename(m),
               (kind, {'model': os.path.abspath(m)})) for m in a.models]
    for tag, spec in specs:
        report(tag, probe(spec, a.runs, player=a.player))


if __name__ == '__main__':
    main()
