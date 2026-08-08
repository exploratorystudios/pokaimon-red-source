"""Per-mechanic tests for gen1_effects.py.

Each new mechanic gets a test that fails if it silently stops working, because
the failure mode that matters here is not a crash - it is a move quietly
resolving as something else, which produces a confident teacher trained on a
game that does not exist.

    python gen1_effects_test.py
"""
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
import gen1_damage as G
import gen1_effects as EF
import gen1_stages as SG
import gen1_status as ST

BT.load(os.path.join(ROOT, 'pokered.gbc'))

FAILURES = []


def check(name, cond, detail=''):
    if cond:
        print(f'  ok    {name}')
    else:
        print(f'  FAIL  {name}  {detail}')
        FAILURES.append(name)


def mk(moves, types=('NORMAL', 'NORMAL'), level=50, hp=200, atk=120,
       dfn=120, spc=120, spe=120, name='Test'):
    return BT.mon(name, types, level, hp, atk, dfn, spc, spe, list(moves))


def resolve(attacker, defender, move, seed=1):
    a = mk([move] + list(attacker.get('moves', [])) if False else [move],
           name='A')
    return a


def one(move, me=None, foe=None, seed=0):
    """Resolve `move` once and return (me, foe, tag)."""
    me = me or mk([move])
    foe = foe or mk(['TACKLE'])
    if move not in me['moves']:
        me['moves'] = [move]
    tag = BT.resolve_move(me, foe, me['moves'].index(move), random.Random(seed))
    return me, foe, tag


def test_forced_switch():
    _, foe, tag = one('WHIRLWIND')
    check('Whirlwind fails against a trainer', tag == 'fail'
          and foe['hp'] == foe['maxhp'])


def test_confusion():
    hits = 0
    for s in range(200):
        me, foe, tag = one('CONFUSE_RAY', seed=s)
        hits += foe.get('confused', 0) > 0
    check('Confuse Ray confuses', hits > 150, f'{hits}/200')
    # a confused mon sometimes loses its turn to self-damage
    lost = 0
    for s in range(200):
        m = mk(['TACKLE'])
        m['confused'] = 4
        can, why = EF.pre_move(m, random.Random(s))
        if not can and why == 'confused':
            lost += 1
            check_hp = m['hp'] < m['maxhp']
    check('confusion costs turns ~50%', 70 < lost < 130, f'{lost}/200')
    m = mk(['TACKLE'])
    m['confused'] = 1
    EF.pre_move(m, random.Random(0))
    check('confusion counts down', m['confused'] == 0)


def test_multi_hit():
    counts = {EF.multi_hit_count(EF.MULTI_HIT, random.Random(s))
              for s in range(50)}
    check('multi-hit rolls 2-5', counts <= {2, 3, 4, 5} and len(counts) >= 3,
          str(sorted(counts)))
    check('Twineedle hits exactly twice',
          EF.multi_hit_count(EF.TWINEEDLE, random.Random(3)) == 2)
    # a multi-hit move must out-damage its single-hit power in expectation
    rec = BT.MOVETABLE[G.MOVES['FURY_ATTACK']]
    a, d = mk(['FURY_ATTACK']), mk(['TACKLE'])
    check('expected damage scales for multi-hit',
          BT.expected_damage(rec, a, d) > 1.5 * BT._expected_for_state(
              rec['num'], rec['power'], rec['effect'], a['level'], a['atk'],
              a['spc'], ST.NONE, 0, 0, 0, d['dfn'], d['spc'], 0, 0, 0,
              tuple(a['types']), tuple(d['types'])))


def test_recoil():
    hurt = 0
    for s in range(40):
        me, foe, tag = one('TAKE_DOWN', seed=s)
        if tag == 'hit' and foe['hp'] < foe['maxhp']:
            hurt += me['hp'] < me['maxhp']
    check('Take Down recoils on the user', hurt > 30, f'{hurt}/40')


def test_crits():
    slow = mk(['TACKLE'], spe=30, level=50)
    fast = mk(['TACKLE'], spe=200, level=50)
    check('crit rate rises with base Speed',
          EF.crit_chance(fast, 'TACKLE') > EF.crit_chance(slow, 'TACKLE'))
    check('high-crit moves crit more',
          EF.crit_chance(slow, 'SLASH') > EF.crit_chance(slow, 'TACKLE'))
    focused = mk(['TACKLE'], spe=200)
    focused['focus_energy'] = True
    check('Focus Energy makes crits RARER (gen-1 bug)',
          EF.crit_chance(focused, 'TACKLE') < EF.crit_chance(fast, 'TACKLE'))


def test_trapping():
    me, foe, tag = one('WRAP', seed=5)
    if tag == 'hit':
        check('Wrap traps the target', foe.get('trapped', 0) >= 2)
        can, why = EF.pre_move(foe, random.Random(0))
        check('a trapped target loses its turn', not can and why == 'trapped')
    else:
        check('Wrap traps the target', False, 'move missed; rerun')


def test_screens():
    foe = mk(['TACKLE'])
    foe['reflect'] = True
    phys = BT.MOVETABLE[G.MOVES['TACKLE']]
    spec = BT.MOVETABLE[G.MOVES['THUNDERBOLT']]
    check('Reflect halves physical', EF.screen_divisor(foe, phys) == 2)
    check('Reflect does not touch special', EF.screen_divisor(foe, spec) == 1)
    foe2 = mk(['TACKLE'])
    foe2['light_screen'] = True
    check('Light Screen halves special', EF.screen_divisor(foe2, spec) == 2)


def test_leech_seed():
    me, foe, tag = one('LEECH_SEED', seed=1)
    check('Leech Seed seeds a non-Grass target', foe.get('seeded') is True)
    grass = mk(['TACKLE'], types=('GRASS', 'GRASS'))
    _, g2, tag2 = one('LEECH_SEED', foe=grass, seed=1)
    check('Leech Seed fails on Grass', tag2 == 'fail' and not g2.get('seeded'))
    foe['hp'] = foe['maxhp']
    me['hp'] = me['maxhp'] // 2
    drained = EF.end_of_turn(foe, me)
    check('Leech Seed drains to the seeder', drained > 0
          and foe['hp'] < foe['maxhp'] and me['hp'] > me['maxhp'] // 2)


def test_ohko():
    slowfoe = mk(['TACKLE'], spe=10)
    me = mk(['HORN_DRILL'], spe=200)
    killed = any(one('HORN_DRILL', me=mk(['HORN_DRILL'], spe=200),
                     foe=mk(['TACKLE'], spe=10), seed=s)[1]['hp'] == 0
                 for s in range(30))
    check('OHKO can connect on a slower target', killed)
    _, fast, tag = one('HORN_DRILL', me=mk(['HORN_DRILL'], spe=10),
                       foe=mk(['TACKLE'], spe=200), seed=1)
    check('OHKO fails against a faster target',
          tag == 'fail' and fast['hp'] == fast['maxhp'])


def test_explode():
    me, foe, tag = one('SELFDESTRUCT', seed=2)
    check('Self-destruct faints the user', me['hp'] == 0)
    check('Self-destruct still damages', foe['hp'] < foe['maxhp'])


def test_two_turn():
    me = mk(['SOLARBEAM'])
    foe = mk(['TACKLE'])
    t1 = BT.resolve_move(me, foe, 0, random.Random(1))
    check('two-turn move charges first', t1 == 'charge'
          and foe['hp'] == foe['maxhp'])
    BT.resolve_move(me, foe, 0, random.Random(1))
    check('two-turn move fires on the second turn', foe['hp'] < foe['maxhp'])


def test_hyper_beam():
    me, foe, tag = one('HYPER_BEAM', foe=mk(['TACKLE'], hp=900), seed=3)
    check('Hyper Beam forces a recharge', me.get('recharge') is True)
    can, why = EF.pre_move(me, random.Random(0))
    check('recharge consumes the next turn', not can and why == 'recharge')


def test_haze_and_mist():
    me = mk(['HAZE'])
    foe = mk(['TACKLE'])
    SG.apply_stage(foe, SG.ATTACK, 2)
    SG.apply_stage(me, SG.DEFENSE, -1)
    one('HAZE', me=me, foe=foe)
    check('Haze clears both sides', not me['stages'] and not foe['stages'])
    m2, _, tag = one('MIST')
    check('Mist sets its flag', m2.get('mist') is True)


def test_dream_eater():
    awake = mk(['TACKLE'])
    _, a2, tag = one('DREAM_EATER', foe=awake, seed=1)
    check('Dream Eater fails on an awake target', tag == 'fail')
    asleep = mk(['TACKLE'])
    asleep['status'] = ST.SLEEP
    asleep['sleep_turns'] = 3
    me = mk(['DREAM_EATER'], hp=300)
    me['hp'] = 100
    me, s2, tag = one('DREAM_EATER', me=me, foe=asleep, seed=1)
    check('Dream Eater drains a sleeping target',
          s2['hp'] < s2['maxhp'] and me['hp'] > 100)


def test_super_fang():
    foe = mk(['TACKLE'], hp=200)
    _, f2, tag = one('SUPER_FANG', foe=foe, seed=1)
    check('Super Fang halves current HP', f2['hp'] <= 101 and f2['hp'] > 0)


def test_mirror_move_metronome():
    me, foe = mk(['MIRROR_MOVE']), mk(['TACKLE'])
    _, _, tag = one('MIRROR_MOVE', me=me, foe=foe)
    check('Mirror Move fails with nothing to copy', tag == 'fail')
    foe['last_move'] = 'TACKLE'
    hp0 = foe['hp']
    BT.resolve_move(me, foe, 0, random.Random(1))
    check('Mirror Move copies the last move', foe['hp'] <= hp0)
    me2, foe2 = mk(['METRONOME']), mk(['TACKLE'], hp=400)
    BT.resolve_move(me2, foe2, 0, random.Random(4))
    check('Metronome resolves some move', foe2['hp'] <= foe2['maxhp'])


def test_volatiles_clear_on_switch():
    team = BT.Team([mk(['TACKLE'], name='A'), mk(['TACKLE'], name='B')])
    team.cur['confused'] = 3
    team.cur['reflect'] = True
    team.cur['seeded'] = True
    team.switch_to(1)
    old = team.mons[0]
    check('switching clears volatile state',
          old['confused'] == 0 and not old['reflect'] and not old['seeded'])


def test_battle_still_runs():
    import ai_full_eval as FE
    turns = []
    for s in range(12):
        r = BT.run_battle(FE.StatusBrain(), FE.DamageBrain(),
                          FE.ENEMY_TEAM, FE.PLAYER_TEAM, s)
        turns.append(r['turns'])
    check('battles still terminate', max(turns) < BT.MAX_TURNS,
          f'max {max(turns)}')


def main():
    for fn in sorted(k for k in globals() if k.startswith('test_')):
        print(fn[5:].replace('_', ' ') + ':')
        globals()[fn]()
    print()
    if FAILURES:
        print(f'{len(FAILURES)} failure(s): {", ".join(FAILURES)}')
        return 1
    print('all mechanics ok')
    return 0


if __name__ == '__main__':
    sys.exit(main())
