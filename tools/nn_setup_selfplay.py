"""Fast Pokémon Red NN-vs-NN probe for setup loops without attacks.

Both sides use the exact fixed-point policy used by the Game Boy integration.
There is no MCTS in this benchmark: hundreds of self-play battles finish in
seconds, making it suitable for every DAgger confidence candidate and for a
before/after regression gate.
"""
import argparse
import collections
import json
import os
import random
import sys
from multiprocessing import Pool, cpu_count

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
import gen1_damage as G
import gen1_effects as EF
import gen1_stages as SG
from nn_dataset_mcts import POOL
from nnbrain_fixed import NNBrainFixed

_WORKER = {}
SETUP_EFFECTS = {EF.FOCUS_ENERGY, EF.LIGHT_SCREEN, EF.REFLECT, EF.MIST}


def _init(model, max_turns):
    BT.load(os.path.join(ROOT, 'pokered.gbc'))
    BT.MAX_TURNS = max_turns
    _WORKER['enemy'] = NNBrainFixed(model)
    _WORKER['player'] = NNBrainFixed(model)


def _kind(side, other, act):
    if isinstance(act, tuple):
        return 'other', 'SWITCH', False
    name = side.cur['moves'][act]
    rec = BT.MOVETABLE[G.MOVES[name]]
    if BT.expected_damage(rec, side.cur, other.cur) > 0:
        return 'attack', name, False
    st = SG.stat_effect(rec)
    if st is not None and rec['power'] == 0:
        which, delta, on_self, _ = st
        target = side.cur if on_self else other.cur
        old = target.get('stages', {}).get(which, 0)
        capped = max(-6, min(6, old + delta)) == old
        return 'setup', name, capped
    if rec['effect'] in SETUP_EFFECTS:
        flag = {EF.FOCUS_ENERGY: 'focus_energy', EF.LIGHT_SCREEN: 'light_screen',
                EF.REFLECT: 'reflect', EF.MIST: 'mist'}[rec['effect']]
        return 'setup', name, bool(side.cur.get(flag))
    return 'other', name, False


def _one(seed):
    rng = random.Random(seed)
    eteam, pteam = rng.sample(POOL, 3), rng.sample(POOL, 3)
    E, P = BT.Team(eteam), BT.Team(pteam)
    ernd, prnd = random.Random(seed ^ 0xE), random.Random(seed ^ 0x50)
    rr = random.Random(seed * 977)
    stats = [collections.Counter(), collections.Counter()]
    streak = [0, 0]
    attacked = [False, False]
    turns = 0
    while turns < BT.MAX_TURNS and E.alive() and P.alive():
        turns += 1
        ea = _WORKER['enemy'].choose(E, P, ernd)
        pa = _WORKER['player'].choose(P, E, prnd)
        for i, (side, other, act) in enumerate(((E, P, ea), (P, E, pa))):
            kind, name, capped = _kind(side, other, act)
            stats[i]['decisions'] += 1
            stats[i][kind] += 1
            if kind == 'attack':
                attacked[i] = True
                streak[i] = 0
            elif kind == 'setup':
                streak[i] += 1
                stats[i]['max_setup_streak'] = max(
                    stats[i]['max_setup_streak'], streak[i])
                stats[i]['capped_setup'] += int(capped)
                if not attacked[i]:
                    stats[i]['setup_before_first_attack'] += 1
                stats[i]['move:' + name] += 1
            else:
                streak[i] = 0
        if not BT.step(E, P, ea, pa, rr):
            break
    out = []
    for st in stats:
        st['never_attacked'] = int(st['attack'] == 0)
        st['setup_no_attack_3'] = int(st['attack'] == 0 and st['setup'] >= 3)
        st['setup_streak_3'] = int(st['max_setup_streak'] >= 3)
        out.append(dict(st))
    return turns, out


def probe(model, battles, seed, procs, max_turns):
    jobs = range(seed, seed + battles)
    with Pool(min(procs, battles), initializer=_init,
              initargs=(os.path.abspath(model), max_turns)) as pool:
        rows = list(pool.imap_unordered(_one, jobs, chunksize=4))
    turns = sorted(r[0] for r in rows)
    agg = collections.Counter()
    moves = collections.Counter()
    max_streak = 0
    for _, sides in rows:
        for st in sides:
            for k, v in st.items():
                if k.startswith('move:'):
                    moves[k[5:]] += v
                elif k == 'max_setup_streak':
                    max_streak = max(max_streak, v)
                else:
                    agg[k] += v
    nsides = 2 * battles
    return dict(
        model=os.path.abspath(model), battles=battles, sides=nsides,
        turns=dict(median=turns[len(turns)//2],
                   p90=turns[min(len(turns)-1, int(.9*len(turns)))],
                   maximum=turns[-1]),
        attacks=int(agg['attack']), setup_moves=int(agg['setup']),
        never_attacked_sides=int(agg['never_attacked']),
        never_attacked_pct=100.0 * agg['never_attacked'] / nsides,
        setup_no_attack_3_sides=int(agg['setup_no_attack_3']),
        setup_no_attack_3_pct=100.0 * agg['setup_no_attack_3'] / nsides,
        setup_streak_3_sides=int(agg['setup_streak_3']),
        setup_streak_3_pct=100.0 * agg['setup_streak_3'] / nsides,
        max_setup_streak=int(max_streak),
        capped_setup_moves=int(agg['capped_setup']),
        top_setup_moves=dict(moves.most_common(8)))


def report(row):
    print(f'\n{os.path.basename(row["model"])}: {row["battles"]} Red self-play battles')
    t = row['turns']
    print(f'  turns median {t["median"]}, p90 {t["p90"]}, max {t["maximum"]}')
    print(f'  never attacked: {row["never_attacked_sides"]}/{row["sides"]} sides '
          f'({row["never_attacked_pct"]:.1f}%)')
    print(f'  >=3 setup and no attack: {row["setup_no_attack_3_sides"]} '
          f'({row["setup_no_attack_3_pct"]:.1f}%)')
    print(f'  >=3 consecutive setup: {row["setup_streak_3_sides"]} '
          f'({row["setup_streak_3_pct"]:.1f}%); max streak '
          f'{row["max_setup_streak"]}')
    print(f'  setup moves {row["setup_moves"]}; capped/redundant '
          f'{row["capped_setup_moves"]}; top {row["top_setup_moves"]}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('models', nargs='+')
    ap.add_argument('--battles', type=int, default=512)
    ap.add_argument('--seed', type=int, default=260000)
    ap.add_argument('--procs', type=int, default=cpu_count() or 1)
    ap.add_argument('--max-turns', type=int, default=120)
    ap.add_argument('--json')
    a = ap.parse_args()
    rows = [probe(m, a.battles, a.seed, a.procs, a.max_turns)
            for m in a.models]
    for row in rows:
        report(row)
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(rows, f, indent=2)
        print(f'\nwrote {a.json}')


if __name__ == '__main__':
    main()
