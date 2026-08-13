"""Compare enemy AIs over full battles: original ROM, improved ROM, and search.

Damage is resolved by the host oracle (validated byte-for-byte against the ROM
by gen1_damage_difftest.py), so battles run without the emulator. The two ROM
AIs still make their decisions inside the real ROM under PyBoy; only the search
AI is host-side.

The player uses a fixed greedy policy (highest expected damage) in every run, so
the enemy AI is the only variable.
"""
import logging, os, random, sys
logging.disable(logging.WARNING)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'tools'))
SCRATCH = ('/tmp/claude-1000/-home-thewindmage-Downloads-pokered-master/'
           '8117070b-df20-4d65-992f-d4e1ca535026/scratchpad')
sys.path.insert(0, SCRATCH)

import gen1_damage as G
import gen1_search as S
import battle_sim as B          # reused for the PyBoy plumbing only
from consts import TRAINERS as _TR
B.TRAINERS = _TR

ORIG = os.path.join(ROOT, 'PkmnRed.gb')
MOD = os.path.join(ROOT, 'pokered.gbc')
MOVETABLE = G.load_move_table(MOD)
NAMES = {v: k for k, v in G.MOVES.items()}
MAX_TURNS = 300

T = G.TYPES


def mon(name, types, level, hp, atk, dfn, spc, spe, moves):
    return dict(name=name, types=(T[types[0]], T[types[1]]), level=level,
                hp=hp, maxhp=hp, atk=atk, dfn=dfn, spc=spc, spe=spe,
                moves=moves, sleep=0)


TEAM = [
    mon('Dewgong',  ('WATER', 'ICE'), 54, 160, 120, 130, 130, 110,
        ['GROWL', 'AURORA_BEAM', 'REST', 'TAKE_DOWN']),
    mon('Cloyster', ('WATER', 'ICE'), 53, 150, 125, 180, 140, 100,
        ['SUPERSONIC', 'CLAMP', 'AURORA_BEAM', 'SPIKE_CANNON']),
    mon('Jynx',     ('ICE', 'PSYCHIC_TYPE'), 56, 155, 110, 100, 165, 130,
        ['DOUBLESLAP', 'ICE_PUNCH', 'BODY_SLAM', 'REST']),
]
PLAYER = mon('Charizard', ('FIRE', 'FLYING'), 60, 1500, 145, 125, 135, 145,
             ['FLAMETHROWER', 'SLASH', 'BODY_SLAM', 'SWIFT'])


def set_rom_state(pb, enemy, player, trainer_class='LORELEI'):
    """Write the battle state into wram. Types are numeric ids here, so this
    does the writes directly rather than going through battle_sim.set_state."""
    m = B.A
    mem = pb.memory

    def w16(a, v):
        mem[a], mem[a + 1] = (v >> 8) & 0xFF, v & 0xFF
    for i in range(4):
        mem[m['EMoves'] + i] = G.MOVES[enemy['moves'][i]] if i < len(enemy['moves']) else 0
    mem[m['TrainerClass']] = B.TRAINERS[trainer_class]
    mem[m['ELevel']] = enemy['level']
    mem[m['EType1']], mem[m['EType2']] = enemy['types']
    w16(m['EHP'], enemy['hp']); w16(m['EMaxHP'], enemy['maxhp'])
    w16(m['EAtk'], enemy['atk']); w16(m['ESpc'], enemy['spc'])
    mem[m['EMonStatus']] = 0
    mem[m['PLevel']] = player['level']
    mem[m['PType1']], mem[m['PType2']] = player['types']
    w16(m['PHP'], player['hp']); w16(m['PMaxHP'], player['maxhp'])
    w16(m['PDef'], player['dfn']); w16(m['PSpc'], player['spc'])
    mem[m['PStatus']] = 0
    mem[0xFFF3] = 1                      # hWhoseTurn: enemy attacks
    for i in range(6):
        mem[0xcfd2 + i] = 0              # clear wPlayerMove*
    for k in ('EDisabled', 'AILayer2', 'Crit', 'PBS2', 'PBS3', 'EBS2', 'EBS3',
              'MoveMissed', 'DmgMult'):
        mem[m[k]] = 0


def rom_chooser(pb):
    def pick(enemy, player, rng):
        set_rom_state(pb, enemy, player)
        if not B.call_rom(pb, B.AI_BANK, B.AI_ENTRY):
            raise RuntimeError('ROM AI did not return')
        survivors = [pb.memory[B.A['Buffer'] + i] for i in range(4)]
        ids = [G.MOVES[m] for m in enemy['moves']]
        idxs = [i for i, mid in enumerate(ids) if survivors[i]] or list(range(len(ids)))
        return idxs[rng.randrange(len(idxs))]
    return pick


def search_chooser(depth):
    def pick(enemy, player, rng):
        return S.choose(enemy, player, MOVETABLE, depth)
    return pick


def play(chooser, team, player0, seed):
    # separate streams: move choice must not shift the accuracy rolls, or
    # brains that consume different numbers of draws face different battles
    rng = random.Random(seed)
    acc = random.Random(seed ^ 0x5EED)
    player = dict(player0)
    team = [dict(t) for t in team]
    stats = dict(dealt=0, turns=0)

    def enemy_act(enemy):
        if enemy['sleep'] > 0:
            enemy['sleep'] -= 1
            return
        i = chooser(enemy, player, rng)
        rec = MOVETABLE[G.MOVES[enemy['moves'][i]]]
        if rec['effect'] == S.HEAL_EFFECT:
            if rec['num'] == S.REST:
                enemy['hp'] = enemy['maxhp']; enemy['sleep'] = 2
            else:
                enemy['hp'] = min(enemy['maxhp'], enemy['hp'] + enemy['maxhp'] // 2)
            return
        r = G.enemy_move_damage(rec, enemy['level'], enemy['atk'], enemy['spc'],
                                player['dfn'], player['spc'],
                                enemy['types'], player['types'])
        if acc.randrange(256) < rec['acc'] and not r['missed']:
            d = min(player['hp'], r['damage'])
            player['hp'] -= d
            stats['dealt'] += d

    def player_act(enemy):
        best, bd = 0, -1
        for k, mv in enumerate(player['moves']):
            v = S.expected_damage(MOVETABLE[G.MOVES[mv]], player, enemy)
            if v > bd:
                best, bd = k, v
        pr = MOVETABLE[G.MOVES[player['moves'][best]]]
        r = G.enemy_move_damage(pr, player['level'], player['atk'], player['spc'],
                                enemy['dfn'], enemy['spc'],
                                player['types'], enemy['types'])
        if acc.randrange(256) < pr['acc']:
            enemy['hp'] = max(0, enemy['hp'] - r['damage'])

    for enemy in team:
        while enemy['hp'] > 0 and player['hp'] > 0 and stats['turns'] < MAX_TURNS:
            stats['turns'] += 1
            # act in speed order, so a slower mon really can be KOed before moving
            if enemy.get('spe', 0) >= player.get('spe', 0):
                enemy_act(enemy)
                if player['hp'] > 0:
                    player_act(enemy)
            else:
                player_act(enemy)
                if enemy['hp'] > 0:
                    enemy_act(enemy)
        if player['hp'] <= 0:
            break
    return dict(dealt=stats['dealt'], turns=stats['turns'],
                player_hp=player['hp'], kos=sum(1 for t in team if t['hp'] <= 0))


# A healing race: alone, Chansey loses (it dies before out-damaging the player),
# but interleaving Recover lets it outlast and win. Greedy damage cannot see this.
STALL_TEAM = [
    mon('Chansey', ('NORMAL', 'NORMAL'), 50, 600, 30, 45, 70, 90,
        ['RECOVER', 'SEISMIC_TOSS', 'SING', 'LEER']),
]
STALL_PLAYER = mon('Machamp', ('FIGHTING', 'FIGHTING'), 55, 900, 190, 140, 95, 80,
                   ['KARATE_CHOP', 'BODY_SLAM', 'LEER', 'SEISMIC_TOSS'])


def main():
    seeds = list(range(2000, 2016))
    pb_o, pb_m = B.boot(ORIG), B.boot(MOD)
    brains = [
        ('original ROM AI', rom_chooser(pb_o)),
        ('improved ROM AI', rom_chooser(pb_m)),
        ('search, 1 ply', search_chooser(1)),
        ('search, 3 ply', search_chooser(3)),
    ]
    scenarios = [('straight damage race', TEAM, PLAYER),
                 ('healing race (Chansey)', STALL_TEAM, STALL_PLAYER)]
    for sname, steam, splayer in scenarios:
      print(f'\n{sname}')
      print(f'{"enemy brain":<18}{"mean dmg":>10}{"min":>7}{"max":>7}'
          f'{"player KOed":>13}{"mean turns":>12}')
      for label, brain in brains:
        d, k, t = [], 0, []
        for s in seeds:
            r = play(brain, steam, splayer, s)
            d.append(r['dealt']); t.append(r['turns'])
            if r['player_hp'] <= 0:
                k += 1
        print(f'{label:<18}{sum(d)/len(d):>10.1f}{min(d):>7}{max(d):>7}'
              f'{k:>9}/{len(seeds)}{sum(t)/len(t):>12.1f}')
    pb_o.stop(save=False); pb_m.stop(save=False)


if __name__ == '__main__':
    main()
