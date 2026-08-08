"""Read every trainer party out of the ROM source, as the game actually defines them.

The training pool is hand-picked level-55 Pokemon. The trainers the AI will
actually face are mostly level 10-40 with level-up movesets, which is a very
different distribution - so a policy selected on the pool is being selected on
states it will rarely see. This module builds the real roster so that can be
measured instead of assumed.

Sources, all from the repository rather than a built ROM:
  data/trainers/parties.asm      party lists, `db level, SPECIES, ..., 0` or the
                                 `db $FF, lvl, SPECIES, ...` per-level variant
  data/pokemon/base_stats/*.asm  base stats, types, and the level-1 moveset
  data/pokemon/evos_moves.asm    level-up learnsets

Moves are derived the way the game does it: start from the level-1 moveset, then
apply level-up moves in order, keeping the last four. Gym-leader `LoneMoves` and
Elite-Four `TeamMoves` are *not* applied - they are script-driven, and the four
E4 additions are listed in data/trainers/special_moves.asm if they are wanted.

    python rom_trainers.py            # summary + simulator-fidelity audit
    python rom_trainers.py --list     # every party
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
import gen1_damage as G
import gen1_status as ST

DVS = dict(atk=9, dfn=8, spe=8, spc=8, hp=8)   # enemy trainer DVs in gen 1

# The three species whose constant name does not match its filename or its
# EvosMoves label. Silently dropping them lost 16 parties, including every
# Nidoran line trainer on the early routes.
ALIAS = {'NIDORAN_M': ('NIDORANM', 'NIDORANM'),
         'NIDORAN_F': ('NIDORANF', 'NIDORANF'),
         'MR_MIME': ('MRMIME', 'MRMIME')}


def canon(species):
    """Constant name -> (base-stats key, learnset key)."""
    return ALIAS.get(species, (species, species))


def _strip(line):
    return line.split(';')[0].strip()


def base_stats():
    """species name -> dict(base stats, types, level-1 moves)."""
    out = {}
    d = os.path.join(ROOT, 'data/pokemon/base_stats')
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.asm'):
            continue
        rows = [_strip(l) for l in open(os.path.join(d, fn))]
        rows = [r for r in rows if r]
        stats = types = moves = None
        for i, r in enumerate(rows):
            m = re.match(r'db\s+(\d+),\s*(\d+),\s*(\d+),\s*(\d+),\s*(\d+)$', r)
            if m and stats is None:
                stats = [int(x) for x in m.groups()]
                continue
            m = re.match(r'db\s+([A-Z_]+),\s*([A-Z_]+)$', r)
            if m and stats is not None and types is None:
                types = list(m.groups())
                continue
            m = re.match(r'db\s+([A-Z_0-9]+),\s*([A-Z_0-9]+),\s*([A-Z_0-9]+),\s*([A-Z_0-9]+)$', r)
            if m and types is not None and moves is None:
                moves = [x for x in m.groups() if x != 'NO_MOVE']
        if stats and types:
            out[fn[:-4].upper()] = dict(stats=stats, types=types,
                                        moves=moves or [])
    return out


def learnsets():
    """species label -> [(level, move)] in increasing level order."""
    out, cur = {}, None
    path = os.path.join(ROOT, 'data/pokemon/evos_moves.asm')
    for line in open(path):
        s = _strip(line)
        m = re.match(r'(\w+)EvosMoves:', s)
        if m:
            cur = m.group(1).upper()
            out[cur] = []
            continue
        if cur is None:
            continue
        m = re.match(r'db\s+(\d+),\s*([A-Z_0-9]+)$', s)
        if m:
            out[cur].append((int(m.group(1)), m.group(2)))
    return out


def _stat(base, dv, level, is_hp=False):
    """Gen-1 stat formula with zero stat experience."""
    v = ((base + dv) * 2 * level) // 100
    return v + level + 10 if is_hp else v + 5


def parties():
    """[(trainer_class, index, [(level, species)])] for every party in the game."""
    out, cls, idx = [], None, 0
    path = os.path.join(ROOT, 'data/trainers/parties.asm')
    for line in open(path):
        s = _strip(line)
        m = re.match(r'(\w+)Data:', s)
        if m:
            cls, idx = m.group(1), 0
            continue
        if cls is None or not s.startswith('db '):
            continue
        parts = [p.strip() for p in s[3:].split(',')]
        if not parts or parts[-1] != '0':
            continue
        parts = parts[:-1]
        team = []
        if parts and parts[0] == '$FF':
            rest = parts[1:]
            for i in range(0, len(rest) - 1, 2):
                team.append((int(rest[i]), rest[i + 1]))
        elif parts and parts[0].isdigit():
            lvl = int(parts[0])
            for sp in parts[1:]:
                team.append((lvl, sp))
        if team:
            idx += 1
            out.append((cls, idx, team))
    return out


def moveset(species, level, BASE, LEARN):
    """The four moves the game would give this Pokemon at this level."""
    bkey, lkey = canon(species)
    moves = list(BASE.get(bkey, {}).get('moves', []))
    for lvl, mv in LEARN.get(lkey, []):
        if lvl <= level:
            if mv in moves:
                moves.remove(mv)
            moves.append(mv)
    return moves[-4:]


def build_mon(species, level, BASE, LEARN):
    """A gen1_battle mon, or None if the species is not parseable."""
    bkey, _ = canon(species)
    b = BASE.get(bkey)
    if not b:
        return None
    hp, atk, dfn, spe, spc = b['stats']
    mv = [m for m in moveset(species, level, BASE, LEARN) if m in G.MOVES]
    if not mv:
        return None
    return BT.mon(species.title(), tuple(b['types']), level,
                  _stat(hp, DVS['hp'], level, is_hp=True),
                  _stat(atk, DVS['atk'], level),
                  _stat(dfn, DVS['dfn'], level),
                  _stat(spc, DVS['spc'], level),
                  _stat(spe, DVS['spe'], level), mv)


def roster(min_level=1, faithful_only=False):
    """Every trainer party as simulator teams.

    `faithful_only` drops any party containing a move gen1_battle.py does not
    model, which is the difference between measuring the AI and measuring an
    artefact of the simulator.
    """
    import nn_pool_check as PC
    BASE, LEARN = base_stats(), learnsets()
    out = []
    for cls, idx, team in parties():
        mons, ok = [], True
        for lvl, sp in team:
            m = build_mon(sp, lvl, BASE, LEARN)
            if m is None:
                ok = False
                break
            if faithful_only:
                for name in m['moves']:
                    rec = BT.MOVETABLE[G.MOVES[name]]
                    if rec['effect'] in PC.BY_ID:
                        ok = False
            mons.append(m)
        if ok and mons and max(m['level'] for m in mons) >= min_level:
            out.append((cls, idx, mons))
    return out


def main():
    BT.load(os.path.join(ROOT, 'pokered.gbc'))
    import nn_pool_check as PC
    BASE, LEARN = base_stats(), learnsets()
    ps = parties()
    print(f'{len(BASE)} species, {len(ps)} parties in data/trainers/parties.asm')

    total = faithful = mons_total = mons_bad = 0
    bad_moves = {}
    levels = []
    for cls, idx, team in ps:
        total += 1
        ok = True
        for lvl, sp in team:
            m = build_mon(sp, lvl, BASE, LEARN)
            mons_total += 1
            if m is None:
                ok = False
                continue
            levels.append(lvl)
            hit = False
            for name in m['moves']:
                rec = BT.MOVETABLE[G.MOVES[name]]
                if rec['effect'] in PC.BY_ID:
                    bad_moves[name] = bad_moves.get(name, 0) + 1
                    hit = True
            if hit:
                mons_bad += 1
                ok = False
        faithful += ok
    levels.sort()
    print(f'\nparties the simulator can represent faithfully: '
          f'{faithful:,} of {total:,} ({100*faithful/total:.0f}%)')
    print(f'individual Pokemon carrying an unmodelled move: '
          f'{mons_bad:,} of {mons_total:,} ({100*mons_bad/mons_total:.0f}%)')
    if levels:
        print(f'levels: min {levels[0]}, median {levels[len(levels)//2]}, '
              f'max {levels[-1]}  (POOL is 53-55)')
    print('\nmost common unmodelled moves:')
    for name, n in sorted(bad_moves.items(), key=lambda kv: -kv[1])[:12]:
        rec = BT.MOVETABLE[G.MOVES[name]]
        print(f'  {name:<16}{n:>5}  ({PC.BY_ID[rec["effect"]][1]})')

    if '--list' in sys.argv:
        for cls, idx, team in ps:
            desc = ', '.join(f'{sp.title()} L{lvl}' for lvl, sp in team)
            print(f'  {cls}#{idx}: {desc}')


if __name__ == '__main__':
    main()
