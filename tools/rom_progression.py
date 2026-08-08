"""Where every trainer stands, and in what order a player meets them.

`rom_trainers.py` gives the 391 parties but not their placement. The AI is
deployed against a player who arrives in a fixed order with a team shaped by
what that order allowed them to catch and how much experience it gave them, so
the order is the missing half of the deployment distribution.

Sources:
  data/maps/objects/*.asm    `object_event ..., OPP_LASS, 1` - 334 placements
  data/maps/town_map_order.asm  the canonical route order
  data/wild/maps/*.asm       what is catchable on each map, with levels
  constants/trainer_constants.asm + parties.asm  OPP_* -> the party label

Sub-maps are attached to their town by name prefix, so PewterGym is walked as
part of PEWTER_CITY. Gyms are not in the town map order on their own.
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import rom_trainers as RT


def _strip(line):
    return line.split(';')[0].strip()


def class_labels():
    """OPP_YOUNGSTER -> 'Youngster'. Both lists are indexed by trainer class."""
    consts = []
    for line in open(os.path.join(ROOT, 'constants/trainer_constants.asm')):
        m = re.match(r'\s*trainer_const\s+(\w+)', _strip(line))
        if m:
            consts.append(m.group(1))
    labels = []
    seen = False
    for line in open(os.path.join(ROOT, 'data/trainers/parties.asm')):
        s = _strip(line)
        if s.startswith('TrainerDataPointers:'):
            seen = True
            continue
        if seen:
            m = re.match(r'dw (\w+)Data', s)
            if m:
                labels.append(m.group(1))
            elif s.startswith('assert_table_length') or s.endswith('Data:'):
                break
    # consts[0] is NOBODY, which has no party table
    out = {}
    for i, name in enumerate(consts[1:], start=0):
        if i < len(labels):
            out['OPP_' + name] = labels[i]
    return out


def hard_mode_classes():
    """The classes the ROM itself gives the good AI to.

    `data/trainers/move_choices.asm` lists modification 4 - real damage
    prediction, commit to the strongest move, big KO bonus - for exactly the
    trainers the game considers serious. Reading it beats hand-listing them,
    because the game's definition is the one that ships.

    Rival1 is added on top: the ROM leaves the very first rival fights on the
    default AI, but they are still story battles a player will remember.
    """
    consts = []
    for line in open(os.path.join(ROOT, 'constants/trainer_constants.asm')):
        m = re.match(r'\s*trainer_const\s+(\w+)', _strip(line))
        if m:
            consts.append(m.group(1))
    labels = class_labels()
    out = set()
    idx = 0
    for line in open(os.path.join(ROOT, 'data/trainers/move_choices.asm')):
        s = _strip(line)
        if not s.startswith('move_choices'):
            continue
        args = [a.strip() for a in s[len('move_choices'):].split(',') if a.strip()]
        idx += 1
        if '4' in args and idx < len(consts):
            label = labels.get('OPP_' + consts[idx])
            if label:
                out.add(label)
    out.add('Rival1')
    return out


def map_file(map_const):
    """ROUTE_3 -> Route3, VIRIDIAN_FOREST -> ViridianForest."""
    return ''.join(p.capitalize() for p in map_const.split('_'))


def trainers_on(map_name):
    """[(class_label, party_index)] in the order the objects are declared."""
    path = os.path.join(ROOT, 'data/maps/objects', map_name + '.asm')
    if not os.path.exists(path):
        return []
    labels = class_labels()
    out = []
    for line in open(path):
        m = re.search(r'(OPP_\w+),\s*(\d+)', _strip(line))
        if m and m.group(1) in labels:
            out.append((labels[m.group(1)], int(m.group(2))))
    return out


def encounters_on(map_name):
    """[(level, species)] catchable in the grass, deduplicated by species."""
    path = os.path.join(ROOT, 'data/wild/maps', map_name + '.asm')
    if not os.path.exists(path):
        return []
    out, seen = [], set()
    for line in open(path):
        m = re.match(r'db\s+(\d+),\s*([A-Z_0-9]+)$', _strip(line))
        if m:
            lvl, sp = int(m.group(1)), m.group(2)
            if sp not in seen:
                seen.add(sp)
                out.append((lvl, sp))
    return out


def town_order():
    out = []
    for line in open(os.path.join(ROOT, 'data/maps/town_map_order.asm')):
        m = re.match(r'db\s+([A-Z_0-9]+)$', _strip(line))
        if m:
            out.append(m.group(1))
    return out


def submaps(map_const):
    """Gyms and buildings belonging to a town.

    Two traps here. The suffix must not start with a digit or `Route1` swallows
    Route 10 through Route 19 and Route 1 acquires 82 trainers it does not have.
    And the gym files are `PewterGym`, not `PewterCityGym`, so the match is on
    the town's short name - with anything that is itself a stop on the town map
    order excluded, or ViridianForest would be absorbed into ViridianCity.
    """
    base = map_file(map_const)
    short = base[:-4] if base.endswith('City') else (
        base[:-4] if base.endswith('Town') else base)
    stops = {map_file(c) for c in town_order()}
    d = os.path.join(ROOT, 'data/maps/objects')
    out = []
    for f in os.listdir(d):
        if not f.endswith('.asm'):
            continue
        name = f[:-4]
        if name in stops or name == base:
            continue
        for prefix in (base, short):
            if name.startswith(prefix) and not name[len(prefix):][:1].isdigit():
                out.append(name)
                break
    return sorted(set(out))


# Post-game only: Cerulean Cave opens after the Elite Four.
GATED = {'CeruleanCave1F', 'CeruleanCave2F', 'CeruleanCaveB1F'}

# Dungeons and buildings that are not stops on the town map order and do not
# share a town's name, so nothing can reach them by prefix. Values are name
# prefixes, so one entry covers every floor.
AREAS = {
    'PALLET_TOWN': ['OaksLab'],
    'MT_MOON_1F': ['MtMoon'],
    'SS_ANNE_1F': ['SSAnne'],
    'ROUTE_10': ['RockTunnel'],
    'POKEMON_TOWER_2F': ['PokemonTower'],
    'CELADON_CITY': ['RocketHideout', 'GameCorner'],
    'SAFFRON_CITY': ['SilphCo', 'FightingDojo'],
    'CINNABAR_ISLAND': ['PokemonMansion'],
    'VICTORY_ROAD_3F': ['VictoryRoad'],
    'INDIGO_PLATEAU': ['LoreleisRoom', 'BrunosRoom', 'AgathasRoom',
                       'LancesRoom'],
}

# Rival battles are placed from the location comments in parties.asm, not from
# the map objects. The objects are not authoritative for rivals - SSAnne2F
# declares `OPP_RIVAL1, 1`, the Oak's Lab party, while parties.asm records that
# fight as Rival2 #1-3 - because the script overrides the trainer header at
# runtime. Trusting the objects left **Rival2 entirely absent (12 parties) and
# Rival1 at 3 of 9**, so the policy never saw the Cerulean, Pokemon Tower or
# Silph Co rival at all.
#
# Values are (label, first index of the three-starter group).
RIVAL_PLACEMENT = {
    'PALLET_TOWN':      [('Rival1', 1)],    # Oak's Lab
    'ROUTE_22':         [('Rival1', 4),     # first Route 22 fight
                         ('Rival2', 10)],   # and the rematch before Victory Road
    'CERULEAN_CITY':    [('Rival1', 7)],
    'SS_ANNE_1F':       [('Rival2', 1)],
    'POKEMON_TOWER_2F': [('Rival2', 4)],
    'SAFFRON_CITY':     [('Rival2', 7)],    # Silph Co. 7F
    'INDIGO_PLATEAU':   [('Rival3', 1)],    # the Champion
}

# Battles the maps do not declare as objects because a script runs them.
SCRIPTED = {}


def gym_order():
    """[(gym map file, town constant)] in badge order.

    `data/maps/badge_maps.asm` lists the gyms against the badge each one awards,
    in badge order. That order is not the town map order: Viridian Gym is the
    eighth badge but Viridian City is the third stop, and Saffron's gym comes
    after Fuchsia's. Walking towns alone puts Giovanni in front of a level-5
    player.
    """
    out = []
    stops = {map_file(c): c for c in town_order()}
    for line in open(os.path.join(ROOT, 'data/maps/badge_maps.asm')):
        m = re.match(r'db\s+([A-Z_0-9]+),\s*1 << BIT_(\w+)', _strip(line))
        if not m:
            continue
        gym = map_file(m.group(1))
        town = None
        base = gym[:-3]                      # PewterGym -> Pewter
        for name, const in stops.items():
            if name.startswith(base):
                town = const
                break
        out.append((gym, town))
    return out


def chunks(upto=None, starter='CHARMANDER', all_rivals=False):
    """Progression as a list of chunks, in the order a player walks them.

    Each chunk is (map_const, [(label, index, mons)], [(level, species)]).

    Gyms are placed by **badge order**, not by where their town sits in the town
    map order, and a gym cannot appear before the previous badge was earned. So
    Viridian Gym lands at the end of the game rather than third, and Saffron's
    lands after Fuchsia's.
    """
    BASE, LEARN = RT.base_stats(), RT.learnsets()
    parties = {(cls, idx): team for cls, idx, team in RT.parties()}
    gyms = gym_order()
    gym_towns = {town: gym for gym, town in gyms}

    def build(label, idx, resolved=False):
        if not resolved:
            idx = rival_index(label, idx, starter)
        team = parties.get((label, idx))
        if not team:
            return None
        mons = [RT.build_mon(sp, lvl, BASE, LEARN) for lvl, sp in team]
        if any(m is None for m in mons):
            return None
        return (f'{label}#{idx}', idx, mons)

    def maps_for(map_const):
        names = [map_file(map_const)]
        names += [m for m in submaps(map_const)
                  if m not in GATED and m not in gym_towns.values()
                  and not m.endswith('Gym')]
        for prefix in AREAS.get(map_const, []):
            d = os.path.join(ROOT, 'data/maps/objects')
            names += sorted(f[:-4] for f in os.listdir(d)
                            if f.endswith('.asm') and f[:-4].startswith(prefix)
                            and f[:-4] not in GATED)
        return list(dict.fromkeys(names))

    order = town_order()
    stops = []
    for map_const in order:
        fights, wild = [], []
        for name in maps_for(map_const):
            for label, idx in trainers_on(name):
                if label.startswith('Rival'):
                    continue           # placed from RIVAL_PLACEMENT instead
                got = build(label, idx, resolved=True)
                if got:
                    fights.append(got)
            wild += encounters_on(name)
        for label, idx in (SCRIPTED.get(map_const, [])
                           + RIVAL_PLACEMENT.get(map_const, [])):
            for variant in (rival_variants(label, idx) if all_rivals
                            else [rival_index(label, idx, starter)]):
                got = build(label, variant, resolved=True)
                if got:
                    fights.append(got)
        stops.append([map_const, fights, wild])

    # Place each gym at the later of "its town has been reached" and "the
    # previous badge has been earned". When that is past its own town the player
    # is doubling back, so the gym gets its own chunk rather than being appended
    # to whatever unrelated route happens to sit at that index - otherwise
    # Sabrina appears in the Safari Zone and Giovanni on Route 21.
    pos = {c: i for i, c in enumerate(order)}
    last = -1
    inserts = []
    for gym, town in gyms:
        at = max(pos.get(town, 0), last + 1)
        fights = [g for g in (build(l, i) for l, i in trainers_on(gym)) if g]
        if at == pos.get(town) and at < len(stops):
            stops[at][1] += fights
        else:
            inserts.append((min(at, len(stops)), town, fights))
        last = at
    for at, town, fights in reversed(inserts):
        stops.insert(at, [f'{town} (gym)', fights, []])

    out = [tuple(s) for s in stops]
    if upto:
        cut = [i for i, s in enumerate(out) if s[0] == upto]
        if cut:
            out = out[:cut[0] + 1]
    return out


# Rival1Data is three parties in starter order: Squirtle, Bulbasaur, Charmander.
# The rival always takes the type that beats yours, so a Charmander player faces
# the Squirtle line - party 1, not party 3.
RIVAL_PICK = {'CHARMANDER': 0, 'SQUIRTLE': 1, 'BULBASAUR': 2}


def rival_index(label, idx, starter):
    if not label.startswith('Rival'):
        return idx
    group = (idx - 1) // 3            # which encounter along the route
    return group * 3 + RIVAL_PICK.get(starter, 0) + 1


def rival_variants(label, idx):
    """All three starter branches of a rival encounter, canonical one first.

    Every rival party - including the Champion - depends on which starter the
    player chose, and a playthrough only ever walks one branch. Generating with
    a Charmander player therefore produced training data containing **only the
    rival's Squirtle line**, so the shipped policy had never seen Blue's
    Bulbasaur or Charmander teams and played them as unfamiliar states.

    Returns the whole set so all three can be collected, with the branch that
    matches the simulated player's starter first: that one is canonical for
    experience and outcomes, the others are data only.
    """
    if not label.startswith('Rival'):
        return [idx]
    group = (idx - 1) // 3
    return [group * 3 + k + 1 for k in (0, 1, 2)]


def main():
    import gen1_battle as BT
    BT.load(os.path.join(ROOT, 'pokered.gbc'))
    upto = sys.argv[1] if len(sys.argv) > 1 else None
    total = 0
    for map_const, fights, wild in chunks(upto=upto):
        if not fights and not wild:
            continue
        total += len(fights)
        names = ', '.join(f[0] for f in fights) or '-'
        catch = ', '.join(f'{sp.title()} L{lv}' for lv, sp in wild[:6]) or '-'
        print(f'{map_const:<22}{len(fights):>3} trainers  {names[:70]}')
        print(f'{"":<22}    catchable: {catch}')
    print(f'\n{total} trainer battles in this stretch')


if __name__ == '__main__':
    main()
