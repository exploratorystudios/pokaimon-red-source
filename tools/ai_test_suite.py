"""A/B test Pokemon Red's trainer AI: original ROM vs modified ROM.

Boots each ROM (so the boot ROM unmaps itself), then calls
AIEnemyTrainerChooseMoves directly with a constructed battle state and reads
back which moves survive selection. The engine then picks uniformly at random
among the surviving moves, so a single survivor means a committed choice.
"""
import logging, sys
logging.disable(logging.WARNING)
sys.path.insert(0, '/tmp/claude-1000/-home-thewindmage-Downloads-pokered-master/8117070b-df20-4d65-992f-d4e1ca535026/scratchpad')
from consts import MOVES, TYPES, TRAINERS
from pyboy import PyBoy

ORIG = '/home/thewindmage/Downloads/pokered-master/PkmnRed.gb'
MOD = '/home/thewindmage/Downloads/pokered-master/pokered.gbc'
AI_ENTRY, AI_BANK = 0x5719, 0x0E
NAMES = {v: k for k, v in MOVES.items()}

A = dict(Buffer=0xcee9, AILayer2=0xccd5, EMonStatus=0xcfe9, EType1=0xcfea,
         EType2=0xcfeb, EMoves=0xcfed, ELevel=0xcff3, EAtk=0xcff6, ESpc=0xcffc,
         PHP=0xd015, PStatus=0xd018, PType1=0xd019, PType2=0xd01a,
         PLevel=0xd022, PMaxHP=0xd023, PDef=0xd027, PSpc=0xd02b,
         TrainerClass=0xd031, Crit=0xd05e, PBS2=0xd063, PBS3=0xd064,
         EBS2=0xd068, EBS3=0xd069, EDisabled=0xd072)


def run(rom, moves, trainer_class, player_types, player_hp,
        enemy_types, level=50, player_status=0, enemy_status=0,
        ebs3=0, enemy_atk=150, enemy_spc=150, player_def=100, player_spc=100,
        player_maxhp=None):
    pb = PyBoy(rom, window='null', sound_emulated=False)
    m, rf = pb.memory, pb.register_file
    for _ in range(400):
        pb.tick(1, False)
    m[0xFFFF] = 0; m[0xFF0F] = 0
    m[0x2000] = AI_BANK; m[0xFFB8] = AI_BANK
    for i, b in enumerate([0x3E, 0xAA, 0xEA, 0x00, 0xC1, 0x18, 0xFE]):
        m[0xC000 + i] = b
    m[0xC100] = 0

    def w16(a, v):
        m[a], m[a + 1] = v >> 8, v & 0xFF
    for i in range(4):
        m[A['EMoves'] + i] = MOVES[moves[i]] if i < len(moves) else 0
    m[A['TrainerClass']] = TRAINERS[trainer_class]
    m[A['ELevel']] = level; m[A['PLevel']] = level
    m[A['EType1']] = TYPES[enemy_types[0]]; m[A['EType2']] = TYPES[enemy_types[1]]
    m[A['PType1']] = TYPES[player_types[0]]; m[A['PType2']] = TYPES[player_types[1]]
    m[A['PStatus']] = player_status; m[A['EMonStatus']] = enemy_status
    w16(A['PHP'], player_hp); w16(A['PMaxHP'], player_maxhp or player_hp)
    w16(A['EAtk'], enemy_atk); w16(A['ESpc'], enemy_spc)
    w16(A['PDef'], player_def); w16(A['PSpc'], player_spc)
    for k in ('EDisabled', 'AILayer2', 'Crit', 'PBS2', 'PBS3', 'EBS2'):
        m[A[k]] = 0
    m[A['EBS3']] = ebs3
    sp = 0xDFF0; m[sp] = 0x00; m[sp + 1] = 0xC0
    rf.SP, rf.PC = sp, AI_ENTRY
    for _ in range(12):
        pb.tick(1, False)
        if m[0xC100] == 0xAA:
            break
    ok = m[0xC100] == 0xAA
    sel = [m[A['Buffer'] + i] for i in range(4)]
    pb.stop(save=False)
    if not ok:
        return None
    return [NAMES.get(x, str(x)) for x in sel if x]


def case(title, note, **kw):
    before = run(ORIG, **kw)
    after = run(MOD, **kw)
    fmt = lambda r: 'ERROR' if r is None else ', '.join(r)
    print(f'\n{title}')
    print(f'  moves      : {", ".join(kw["moves"])}')
    print(f'  ORIGINAL   : {fmt(before)}')
    print(f'  MODIFIED   : {fmt(after)}')
    print(f'  {note}')


print('Each line lists the moves the AI leaves in play (it then picks among them at random).')

case("Sabrina's Alakazam vs a Psychic type, full HP",
     'the Recover-only lock',
     moves=['PSYBEAM', 'RECOVER', 'PSYWAVE', 'REFLECT'], trainer_class='SABRINA',
     player_types=('PSYCHIC_TYPE', 'PSYCHIC_TYPE'),
     enemy_types=('PSYCHIC_TYPE', 'PSYCHIC_TYPE'), player_hp=200)

case("Lorelei's Dewgong vs a Poison type, full HP",
     'Rest is Psychic-type and 0 power, so it scored super effective',
     moves=['GROWL', 'AURORA_BEAM', 'REST', 'TAKE_DOWN'], trainer_class='LORELEI',
     player_types=('POISON', 'POISON'), enemy_types=('WATER', 'ICE'), player_hp=200)

case('Same type, different power: Thundershock vs Thunderbolt',
     'type matchups alone cannot tell these apart',
     moves=['THUNDERSHOCK', 'THUNDERBOLT'], trainer_class='LANCE',
     player_types=('WATER', 'WATER'), enemy_types=('ELECTRIC', 'ELECTRIC'),
     player_hp=200)

case('Player on 12 HP: is there a finishing move?',
     'hard mode should commit to whatever actually kills',
     moves=['THUNDERSHOCK', 'THUNDERBOLT', 'GROWL'], trainer_class='LANCE',
     player_types=('WATER', 'WATER'), enemy_types=('ELECTRIC', 'ELECTRIC'),
     player_hp=12, player_maxhp=200)

case('Normal move vs a Ghost type (immune)',
     'Body Slam can never connect here',
     moves=['BODY_SLAM', 'PSYBEAM'], trainer_class='LANCE',
     player_types=('GHOST', 'POISON'), enemy_types=('NORMAL', 'NORMAL'),
     player_hp=200)

case('Reflect when Reflect is already up',
     'the flag is set, so using it again does nothing',
     moves=['REFLECT', 'PSYBEAM'], trainer_class='SABRINA',
     player_types=('NORMAL', 'NORMAL'), enemy_types=('PSYCHIC_TYPE', 'PSYCHIC_TYPE'),
     player_hp=200, ebs3=1 << 2)
