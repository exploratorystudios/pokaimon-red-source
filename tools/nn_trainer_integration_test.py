"""ROM-level test of the trainer-AI -> feature encoder -> NN -> move path."""
import logging
import os
import sys

logging.disable(logging.WARNING)
from pyboy import PyBoy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROM = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'pokered.gbc')
TRAP = 0xC000
MARK = 0xC100
MOVES = {'GROWL': 45, 'THUNDERSHOCK': 84, 'THUNDERBOLT': 85}
ELECTRIC, WATER = 23, 21


def symbols():
    out = {}
    with open(os.path.join(ROOT, 'pokered.sym')) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and ':' in p[0]:
                bank, addr = p[0].split(':')
                out[p[1]] = (int(bank, 16), int(addr, 16))
    return out


S = symbols()


def set16(m, name, value):
    a = S[name][1]
    m[a], m[a + 1] = (value >> 8) & 0xff, value & 0xff


def run_case(move_names, disabled=0, alive=(3, 3), player_hp=120):
    pb = PyBoy(ROM, window='null', sound_emulated=False)
    for _ in range(400):
        pb.tick(1, False)
    m, rf = pb.memory, pb.register_file
    m[0xffff] = m[0xff0f] = 0
    for i, b in enumerate((0x3e, 0xaa, 0xea, MARK & 0xff,
                           MARK >> 8, 0x18, 0xfe)):
        m[TRAP + i] = b
    moves = [MOVES[x] for x in move_names]
    for i in range(4):
        m[S['wEnemyMonMoves'][1] + i] = moves[i] if i < len(moves) else 0
    m[S['wEnemyDisabledMove'][1]] = disabled << 4
    m[S['wEnemyMonStatus'][1]] = m[S['wBattleMonStatus'][1]] = 0
    m[S['wEnemyPartyCount'][1]] = m[S['wPartyCount'][1]] = 3
    # Three live roster entries per side; PARTYMON_STRUCT_LENGTH is $2c.
    for base_name, n_alive in zip(('wEnemyMon1HP', 'wPartyMon1HP'), alive):
        base = S[base_name][1]
        for i in range(3):
            hp = 100 if i < n_alive else 0
            m[base + i * 0x2c] = 0
            m[base + i * 0x2c + 1] = hp
    for name, value in (
        ('wEnemyMonHP', 120), ('wEnemyMonMaxHP', 180),
        ('wBattleMonHP', player_hp), ('wBattleMonMaxHP', 180),
        ('wEnemyMonSpeed', 110), ('wBattleMonSpeed', 100),
        ('wEnemyMonAttack', 120), ('wEnemyMonSpecial', 120),
        ('wBattleMonDefense', 100), ('wBattleMonSpecial', 100),
    ):
        set16(m, name, value)
    m[S['wEnemyMonLevel'][1]] = m[S['wBattleMonLevel'][1]] = 50
    m[S['wEnemyMonType1'][1]] = m[S['wEnemyMonType2'][1]] = ELECTRIC
    m[S['wBattleMonType1'][1]] = m[S['wBattleMonType2'][1]] = WATER

    bank, entry = S['AIEnemyTrainerChooseMoves']
    m[0x2000] = m[0xffb8] = bank
    m[MARK] = 0
    sp = 0xdff0
    m[sp], m[sp + 1] = TRAP & 0xff, TRAP >> 8
    rf.SP, rf.PC = sp, entry
    for frames in range(1, 61):
        pb.tick(1, False)
        if m[MARK] == 0xaa:
            break
    else:
        raise AssertionError(f'trainer NN timed out at PC={rf.PC:04x}')

    selected = [m[S['wBuffer'][1] + i] for i in range(4)]
    m[0x0000] = 0x0a
    m[0x4000] = 0
    features = [m[0xa000 + i] for i in range(52)]
    pb.stop(save=False)
    return frames, moves, selected, features


def check(move_names, disabled=0, alive=(3, 3), player_hp=120):
    frames, moves, selected, f = run_case(move_names, disabled, alive, player_hp)
    live = [(i, move) for i, move in enumerate(selected) if move]
    assert len(live) == 1, selected
    slot, move = live[0]
    assert move == moves[slot], (moves, selected)
    if disabled:
        assert slot != disabled - 1, (disabled, selected)
    assert f[0] > 0 and f[1] > 0, f[:10]
    assert f[4] == 63, f[4]
    assert f[40:42] == [42, min(96, player_hp * 64 // 180)], f[40:42]
    assert f[48:52] == [64, alive[0] * 21, alive[1] * 21, 21], f[48:52]
    if move_names == ('THUNDERSHOCK', 'THUNDERBOLT', 'GROWL'):
        assert (f[6], f[16], f[29]) == (6, 6, 32), (f[6], f[16], f[29])
    print(f'{move_names}, disabled={disabled}, alive={alive}, player_hp={player_hp}: {frames} frames, slot {slot}, move {move}')


check(('THUNDERSHOCK', 'THUNDERBOLT', 'GROWL'))
check(('THUNDERBOLT', 'GROWL'))
check(('THUNDERSHOCK', 'THUNDERBOLT', 'GROWL'), disabled=2)
check(('THUNDERBOLT', 'GROWL'), alive=(2, 1))
check(('THUNDERSHOCK', 'THUNDERBOLT', 'GROWL'), player_hp=12)

# Regression sweep: whenever either electric attack is encoded as a finish,
# the selected slot must also be one of the finishing attacks, never Growl.
for hp in (5, 10, 15, 20, 30, 50):
    frames, moves, selected, f = run_case(
        ('THUNDERSHOCK', 'THUNDERBOLT', 'GROWL'), player_hp=hp)
    ko_slots = [j for j in range(3) if f[j * 10 + 2] or f[j * 10 + 3]]
    chosen = next(i for i, move in enumerate(selected) if move)
    if ko_slots:
        assert chosen in ko_slots, (hp, ko_slots, selected, [f[j*10:j*10+10] for j in range(3)])
print('trainer NN finishing sweep: PASS')
print('trainer NN integration: PASS')
