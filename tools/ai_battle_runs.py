"""Run the battle simulation over many seeds and two matchups."""
import sys, statistics
sys.path.insert(0, '/tmp/claude-1000/-home-thewindmage-Downloads-pokered-master/8117070b-df20-4d65-992f-d4e1ca535026/scratchpad')
from battle_sim import battle, TEAM, PLAYER, ORIG, MOD

MATCHUPS = [
    ('Fire/Flying attacker (Rest looks useless to both AIs)',
     dict(PLAYER, types=('FIRE', 'FLYING'))),
    ('Poison attacker (Rest is Psychic-type, so it scores super effective)',
     dict(PLAYER, types=('POISON', 'POISON'))),
]
SEEDS = list(range(1000, 1012))

for label, player in MATCHUPS:
    print(f'\n{label}')
    rows = {}
    for tag, rom in (('original', ORIG), ('improved', MOD)):
        dealt, deaths, stalls = [], 0, 0
        for s in SEEDS:
            r = battle(rom, TEAM, player, 'LORELEI', s, verbose=False)
            dealt.append(player['maxhp'] - r['player_hp'])
            if r['player_hp'] <= 0:
                deaths += 1
            if r.get('stalled'):
                stalls += 1
        rows[tag] = (statistics.mean(dealt), min(dealt), max(dealt), deaths, stalls)
    print(f'  {"AI":<10}{"mean dmg":>10}{"min":>7}{"max":>7}{"player KOed":>13}')
    for tag in ('original', 'improved'):
        mean, lo, hi, d, st = rows[tag]
        print(f'  {tag:<10}{mean:>10.1f}{lo:>7}{hi:>7}{d:>9}/{len(SEEDS)}   stalls {st}')
    diff = rows['improved'][0] - rows['original'][0]
    pct = 100 * diff / rows['original'][0] if rows['original'][0] else 0
    print(f'  -> improved AI deals {diff:+.1f} more damage on average ({pct:+.0f}%)')
