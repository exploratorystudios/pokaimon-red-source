"""Mine battle states where 3-ply search and greedy damage disagree.

Most of the time "use the strongest move" is already optimal, so a network
trained on uniformly sampled states just relearns AIPredictMoveDamage. The
states worth training on are the ones where lookahead changes the answer, and
by how much. This samples random battle states, asks both policies, and keeps
the disagreements together with the value the greedy choice gives up.

Output: a JSONL dataset of states labelled with the search's choice, plus
summary statistics on how much headroom a learned policy actually has.

Usage: python mine_disagreements.py [n_states] [out.jsonl]
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_damage as G
import gen1_search as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROM = os.path.join(ROOT, 'pokered.gbc')
MOVETABLE = G.load_move_table(ROM)
NAMES = {v: k for k, v in G.MOVES.items()}

# real gen-1 types only (the unused $0A-$13 block is skipped)
ALL_TYPES = sorted({t for t in G.TYPES.values() if t <= 0x08 or 0x14 <= t <= 0x1A})

HEAL_MOVES = [G.MOVES[m] for m in ('RECOVER', 'REST', 'SOFTBOILED')]
USABLE = [i for i, mv in MOVETABLE.items()
          if mv['effect'] != G.OHKO_EFFECT and mv['type'] in ALL_TYPES
          and (mv['power'] > 0 or mv['effect'] == S.HEAL_EFFECT
               or i in HEAL_MOVES)]
DAMAGING = [i for i in USABLE if MOVETABLE[i]['power'] > 0]

DEPTH = 3
MEANINGFUL = 0.05      # value gap below this is a near-tie, not a real mistake


def _stat(level, rng, spread=0.35):
    base = 5 + level * 2
    return max(1, int(base * (1.0 + rng.uniform(-spread, spread))))


def sample_mon(rng, level=None):
    level = level or rng.randint(5, 70)
    hpmax = max(10, int((12 + level * 3) * (1.0 + rng.uniform(-0.25, 0.25))))
    moves = rng.sample(DAMAGING, 3)
    # a healing move often enough that stalling decisions actually show up
    fourth = rng.choice(HEAL_MOVES) if rng.random() < 0.35 else rng.choice(USABLE)
    moves.append(fourth)
    rng.shuffle(moves)
    return dict(
        level=level, maxhp=hpmax,
        hp=max(1, int(hpmax * rng.choice([1.0, 1.0, rng.uniform(0.08, 1.0)]))),
        atk=_stat(level, rng), dfn=_stat(level, rng),
        spc=_stat(level, rng), spe=_stat(level, rng),
        types=(rng.choice(ALL_TYPES), rng.choice(ALL_TYPES)),
        moves=[NAMES[m] for m in moves], sleep=0)


def greedy_choice(profile):
    """Highest expected damage - what the hard-mode ROM layer effectively does."""
    return max(range(len(profile)), key=lambda i: profile[i][0])


def featurize(search, enemy, player):
    """Fixed-length input vector for a learned policy."""
    php, pmax = player['hp'], player['maxhp']
    ehp, emax = enemy['hp'], enemy['maxhp']
    feats = []
    for i, (dmg, heal, rest) in enumerate(search.e):
        rec = MOVETABLE[G.MOVES[enemy['moves'][i]]]
        feats += [
            min(1.0, dmg / max(1, php)),        # fraction of remaining HP removed
            min(1.0, dmg / max(1, pmax)),       # fraction of the whole bar
            1.0 if dmg >= php and dmg > 0 else 0.0,   # is this a KO
            rec['acc'] / 255.0,
            1.0 if heal else 0.0,
        ]
    feats += [
        ehp / emax, php / pmax,
        1.0 if search.enemy_first else 0.0,
        min(1.0, enemy['sleep'] / 2.0),
    ]
    return feats


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    out_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'ai_disagreements.jsonl')
    rng = random.Random(4242)

    total = agree = disagree = meaningful = degenerate = 0
    gaps = []
    kinds = {}
    rows = []

    while total < n:
        enemy = sample_mon(rng)
        player = sample_mon(rng, level=None)
        search = S.Search(enemy, player, MOVETABLE, DEPTH)
        if max(d for d, _, _ in search.e) == 0:
            continue                       # enemy has no damaging option at all
        total += 1

        vals = search.move_values(enemy['hp'], player['hp'], 0, 0)
        s_idx = max(range(len(vals)), key=lambda i: vals[i])
        g_idx = greedy_choice(search.e)
        if len({round(v, 9) for v in vals}) == 1:
            degenerate += 1               # every move identical; nothing to learn

        if s_idx == g_idx:
            agree += 1
            continue
        disagree += 1
        gap = vals[s_idx] - vals[g_idx]
        gaps.append(gap)
        if gap < MEANINGFUL:
            continue
        meaningful += 1

        s_rec = MOVETABLE[G.MOVES[enemy['moves'][s_idx]]]
        g_rec = MOVETABLE[G.MOVES[enemy['moves'][g_idx]]]
        kind = ('heal over damage' if s_rec['effect'] == S.HEAL_EFFECT
                else 'weaker damaging move' if g_rec['power'] > s_rec['power'] > 0
                else 'other')
        kinds[kind] = kinds.get(kind, 0) + 1

        rows.append(dict(
            features=featurize(search, enemy, player),
            label=s_idx, greedy=g_idx, gap=round(gap, 6),
            enemy_moves=enemy['moves'], picked=enemy['moves'][s_idx],
            greedy_pick=enemy['moves'][g_idx],
            damages=[d for d, _, _ in search.e],
            enemy=dict(level=enemy['level'], hp=enemy['hp'], maxhp=enemy['maxhp'],
                       types=list(enemy['types'])),
            player=dict(level=player['level'], hp=player['hp'],
                        maxhp=player['maxhp'], types=list(player['types'])),
        ))

    with open(out_path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')

    pct = lambda a: 100.0 * a / max(1, total)
    print(f'sampled states            : {total}')
    print(f'  search agrees with greedy: {agree} ({pct(agree):.1f}%)')
    print(f'  disagreements            : {disagree} ({pct(disagree):.1f}%)')
    print(f'  of which meaningful      : {meaningful} ({pct(meaningful):.1f}% of all '
          f'states, gap >= {MEANINGFUL})')
    print(f'  all-moves-identical      : {degenerate} ({pct(degenerate):.1f}%)')
    if gaps:
        gaps.sort()
        print(f'  gap: median {gaps[len(gaps)//2]:.3f}  p90 {gaps[int(len(gaps)*0.9)]:.3f}'
              f'  max {gaps[-1]:.3f}')
    if kinds:
        print('  what lookahead changes:')
        for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]):
            print(f'    {k:24} {v:5d} ({100.0*v/meaningful:.1f}% of meaningful)')
    print(f'\nwrote {len(rows)} training rows to {out_path}')
    print(f'feature vector length: {len(rows[0]["features"]) if rows else 0}')


if __name__ == '__main__':
    main()
