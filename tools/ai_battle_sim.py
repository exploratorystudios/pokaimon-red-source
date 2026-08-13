"""Simulate a full battle: one strong player mon vs a 3-Pokemon trainer team.

The enemy's move each turn is chosen by the ROM's real AI, and the damage is
resolved by the ROM's real damage routines. The player attacks for a fixed
amount every turn, so the number of turns each enemy mon survives is identical
across both ROMs and the only variable is how well the AI chooses.

Not simulated: trainer item use, switching, status effects (para/sleep/freeze),
stat stages, crits, and the damage randomisation roll. Accuracy is rolled from
the move's real accuracy byte using a shared seed.
"""
import logging, random, sys
logging.disable(logging.WARNING)
sys.path.insert(0, '/tmp/claude-1000/-home-thewindmage-Downloads-pokered-master/8117070b-df20-4d65-992f-d4e1ca535026/scratchpad')
from consts import MOVES, TYPES, TRAINERS
from pyboy import PyBoy

ORIG = '/home/thewindmage/Downloads/pokered-master/PkmnRed.gb'
MOD = '/home/thewindmage/Downloads/pokered-master/pokered.gbc'
NAMES = {v: k for k, v in MOVES.items()}

AI_ENTRY, AI_BANK = 0x5719, 0x0E
DMG_BANK = 0x0F
GET_VARS, CALC_DMG, ADJUST = 0x5e75, 0x5f65, 0x63a5
MOVES_TABLE_BANK, MOVES_TABLE = 0x0E, 0x4000
HEAL_EFFECT = 56
MAX_TURNS = 200

TRAP, MARK, DMG_STUB = 0xC000, 0xC100, 0xC010
A = dict(Buffer=0xcee9, AILayer2=0xccd5, EHP=0xcfe6, EMonStatus=0xcfe9,
         EType1=0xcfea, EType2=0xcfeb, EMoves=0xcfed, ELevel=0xcff3,
         EMaxHP=0xcff4, EAtk=0xcff6, ESpc=0xcffc,
         PHP=0xd015, PStatus=0xd018, PType1=0xd019, PType2=0xd01a,
         PLevel=0xd022, PMaxHP=0xd023, PDef=0xd027, PSpc=0xd02b,
         TrainerClass=0xd031, DmgMult=0xd05b, Crit=0xd05e, MoveMissed=0xd05f,
         PBS2=0xd063, PBS3=0xd064, EBS2=0xd068, EBS3=0xd069,
         EDisabled=0xd072, Damage=0xd0d7, EMoveNum=0xcfcc)

ROMDATA = {}


def boot(rom):
    pb = PyBoy(rom, window='null', sound_emulated=False)
    for _ in range(400):
        pb.tick(1, False)
    m = pb.memory
    m[0xFFFF] = 0; m[0xFF0F] = 0
    # trap: ld a,$AA ; ld [MARK],a ; jr -2
    for i, b in enumerate([0x3E, 0xAA, 0xEA, MARK & 0xFF, MARK >> 8, 0x18, 0xFE]):
        m[TRAP + i] = b
    # damage stub: call GetVars ; call CalcDamage ; call Adjust ; jp TRAP
    stub = [0xCD, GET_VARS & 0xFF, GET_VARS >> 8,
            0xCD, CALC_DMG & 0xFF, CALC_DMG >> 8,
            0xCD, ADJUST & 0xFF, ADJUST >> 8,
            0xC3, TRAP & 0xFF, TRAP >> 8]
    for i, b in enumerate(stub):
        m[DMG_STUB + i] = b
    ROMDATA[rom] = open(rom, 'rb').read()
    return pb


def call_rom(pb, bank, addr):
    m, rf = pb.memory, pb.register_file
    m[MARK] = 0
    m[0x2000] = bank; m[0xFFB8] = bank
    sp = 0xDFF0; m[sp] = TRAP & 0xFF; m[sp + 1] = TRAP >> 8
    rf.SP, rf.PC = sp, addr
    for _ in range(12):
        pb.tick(1, False)
        if m[MARK] == 0xAA:
            return True
    return False


def load_move(pb, rom, move_id):
    """Copy a move's 6-byte record from the ROM's Moves table into wEnemyMoveNum."""
    off = MOVES_TABLE_BANK * 0x4000 + (move_id - 1) * 6
    rec = ROMDATA[rom][off:off + 6]
    for i, b in enumerate(rec):
        pb.memory[A['EMoveNum'] + i] = b
    return dict(num=rec[0], effect=rec[1], power=rec[2], type=rec[3], acc=rec[4])


def w16(m, a, v):
    m[a], m[a + 1] = (v >> 8) & 0xFF, v & 0xFF


def r16(m, a):
    return (m[a] << 8) | m[a + 1]


def set_state(pb, enemy, player, trainer_class):
    m = pb.memory
    for i in range(4):
        m[A['EMoves'] + i] = MOVES[enemy['moves'][i]] if i < len(enemy['moves']) else 0
    m[A['TrainerClass']] = TRAINERS[trainer_class]
    m[A['ELevel']] = enemy['level']
    m[A['EType1']] = TYPES[enemy['types'][0]]; m[A['EType2']] = TYPES[enemy['types'][1]]
    w16(m, A['EHP'], enemy['hp']); w16(m, A['EMaxHP'], enemy['maxhp'])
    w16(m, A['EAtk'], enemy['atk']); w16(m, A['ESpc'], enemy['spc'])
    m[A['EMonStatus']] = 0
    m[A['PLevel']] = player['level']
    m[A['PType1']] = TYPES[player['types'][0]]; m[A['PType2']] = TYPES[player['types'][1]]
    w16(m, A['PHP'], player['hp']); w16(m, A['PMaxHP'], player['maxhp'])
    w16(m, A['PDef'], player['dfn']); w16(m, A['PSpc'], player['spc'])
    m[A['PStatus']] = 0
    m[0xFFF3] = 1              # hWhoseTurn: the enemy is the attacker
    for i in range(6):         # clear wPlayerMove* so no stale effect leaks in
        m[0xcfd2 + i] = 0
    for k in ('EDisabled', 'AILayer2', 'Crit', 'PBS2', 'PBS3', 'EBS2', 'EBS3', 'MoveMissed', 'DmgMult'):
        m[A[k]] = 0


def battle(rom, team, player0, trainer_class, seed, verbose=True):
    pb = boot(rom)
    m = pb.memory
    player = dict(player0)
    team = [dict(t) for t in team]
    rng = random.Random(seed)
    log = []
    turn = 0
    stalled = False
    for idx, enemy in enumerate(team):
        enemy.setdefault('sleep', 0)
        while enemy['hp'] > 0 and player['hp'] > 0:
            turn += 1
            if turn > MAX_TURNS:
                stalled = True
                break
            if enemy['sleep'] > 0:
                # Rest knocks the user out for two turns; it cannot act
                enemy['sleep'] -= 1
                log.append((turn, idx + 1, '(asleep)', 'skips turn', player['hp']))
                enemy['hp'] = max(0, enemy['hp'] - player['power'])
                continue
            set_state(pb, enemy, player, trainer_class)
            if not call_rom(pb, AI_BANK, AI_ENTRY):
                raise RuntimeError('AI call did not return')
            survivors = [m[A['Buffer'] + i] for i in range(4)]
            options = [x for x in survivors if x]
            if not options:
                options = [MOVES[mv] for mv in enemy['moves']]
            pick = options[rng.randrange(len(options))]
            rng.random()  # keep the draw count identical between ROMs

            info = load_move(pb, rom, pick)
            set_hp_before = player['hp']
            if not call_rom(pb, DMG_BANK, DMG_STUB):
                raise RuntimeError('damage call did not return')
            dmg = r16(m, A['Damage'])
            missed = m[A['MoveMissed']]
            hit = rng.randrange(256) < info['acc'] and not missed

            note = ''
            if info['effect'] == HEAL_EFFECT:
                if pick == MOVES['REST']:
                    healed = enemy['maxhp'] - enemy['hp']
                    enemy['hp'] = enemy['maxhp']
                    enemy['sleep'] = 2  # Rest costs the next two turns
                    note = f'heals {healed}, now asleep'
                else:
                    healed = min(enemy['maxhp'] - enemy['hp'], enemy['maxhp'] // 2)
                    enemy['hp'] += healed
                    note = f'heals {healed}'
                dmg = 0
            elif not hit:
                note = 'MISSED'
                dmg = 0
            elif dmg == 0:
                note = 'no damage'
            else:
                player['hp'] = max(0, player['hp'] - dmg)
                note = f'{dmg} dmg'

            log.append((turn, idx + 1, NAMES.get(pick, pick), note, player['hp']))
            if player['hp'] <= 0:
                break
            # player's fixed retaliation
            enemy['hp'] = max(0, enemy['hp'] - player['power'])
        if player['hp'] <= 0 or stalled:
            break
    pb.stop(save=False)
    return dict(log=log, player_hp=player['hp'], turns=turn, stalled=stalled,
                fainted=[t['hp'] <= 0 for t in team])


TEAM = [
    dict(name='Dewgong',  types=('WATER', 'ICE'), level=54, hp=160, maxhp=160,
         atk=120, spc=130, moves=['GROWL', 'AURORA_BEAM', 'REST', 'TAKE_DOWN']),
    dict(name='Cloyster', types=('WATER', 'ICE'), level=53, hp=150, maxhp=150,
         atk=125, spc=140, moves=['SUPERSONIC', 'CLAMP', 'AURORA_BEAM', 'SPIKE_CANNON']),
    dict(name='Jynx',     types=('ICE', 'PSYCHIC_TYPE'), level=56, hp=155, maxhp=155,
         atk=110, spc=165, moves=['DOUBLESLAP', 'ICE_PUNCH', 'BODY_SLAM', 'REST']),
]
PLAYER = dict(types=('FIRE', 'FLYING'), level=60, hp=220, maxhp=220,
              dfn=125, spc=135, power=80)


def show(tag, res):
    print(f'\n=== {tag} ===')
    for turn, mon, mv, note, hp in res['log']:
        print(f'  turn {turn:2}  mon{mon}  {mv:<13} {note:<12} player HP {hp}')
    print(f'  -> player finished on {res["player_hp"]}/{PLAYER["maxhp"]} HP '
          f'after {res["turns"]} turns; enemies KOed: {sum(res["fainted"])}/3')


if __name__ == '__main__':
    seed = 20260805
    a = battle(ORIG, TEAM, PLAYER, 'LORELEI', seed)
    b = battle(MOD, TEAM, PLAYER, 'LORELEI', seed)
    show('ORIGINAL AI', a)
    show('IMPROVED AI (hard mode)', b)
    print(f'\nDamage dealt to the player: original {PLAYER["maxhp"]-a["player_hp"]}, '
          f'improved {PLAYER["maxhp"]-b["player_hp"]}')
