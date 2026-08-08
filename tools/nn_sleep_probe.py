"""Measure what the enemy brain does on turns where the player is asleep.

Win rate says which brain is better; this says what it is doing with the free
turns. It is what showed that the shipped model spent 31.6% of every sleep
window re-casting sleep on an already-sleeping target - an action with no
damage, no stat effect and zero landing chance, so the turn is simply gone.

    python nn_sleep_probe.py [seeds] [model.npz ...]

Models must match the current feature schema. A rom52_v1 model scored through
the rom52_v2 extractor plays differently - the graded sleep counter weakens the
very input its re-sleep behaviour keyed on - and the number is meaningless.

Splits every enemy decision into "foe awake" and "foe asleep (N turns left)"
and reports the action histogram in each bucket, plus how much of the sleep
window is spent on moves that accomplish nothing while the foe cannot act.
"""
import os, sys, random, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gen1_battle as BT
import gen1_status as ST
import gen1_damage as G
import ai_full_eval as FE
import parallel_eval as PE

BT.load(os.path.join(ROOT, 'pokered.gbc'))


def probe(espec, pspec, pairs, seeds):
    stats = collections.Counter()
    awake = collections.Counter()
    asleep = collections.Counter()
    window_lengths = []
    for eteam, pteam in pairs:
        for seed in seeds:
            ebrain = PE._build(espec)
            pbrain = PE._build(pspec)
            rng = random.Random(seed)
            ernd = random.Random(seed ^ 0xE)
            prnd = random.Random(seed ^ 0x50)
            E, P = BT.Team(eteam), BT.Team(pteam)
            turns = 0
            cur_window = 0
            while turns < BT.MAX_TURNS and E.alive() and P.alive():
                turns += 1
                ea = ebrain.choose(E, P, ernd)
                pa = pbrain.choose(P, E, prnd)
                foe_asleep = P.cur['status'] == ST.SLEEP
                name = BT.action_name(E, ea)
                if foe_asleep:
                    cur_window += 1
                    asleep[name] += 1
                    stats['asleep_turns'] += 1
                    # classify
                    if not isinstance(ea, tuple):
                        rec = BT.MOVETABLE[G.MOVES[E.cur['moves'][ea]]]
                        exp = BT.expected_damage(rec, E.cur, P.cur)
                        chance, _ = ST.landing_chance(rec, P.cur['status'],
                                                      tuple(P.cur['types']))
                        import gen1_stages as SG
                        eff = SG.stat_effect(rec)
                        if exp > 0:
                            stats['asleep_damage'] += 1
                            # was it the hardest hitting available?
                            best = max(BT.expected_damage(
                                BT.MOVETABLE[G.MOVES[m]], E.cur, P.cur)
                                for m in E.cur['moves'])
                            if exp >= best - 1e-6:
                                stats['asleep_best_damage'] += 1
                        elif eff is not None:
                            stats['asleep_setup'] += 1
                        elif rec['effect'] == BT.HEAL_EFFECT:
                            stats['asleep_heal'] += 1
                        else:
                            stats['asleep_wasted'] += 1
                    else:
                        stats['asleep_switch'] += 1
                else:
                    if cur_window:
                        window_lengths.append(cur_window)
                        cur_window = 0
                    awake[name] += 1
                    stats['awake_turns'] += 1
                if not BT.step(E, P, ea, pa, rng):
                    break
            if cur_window:
                window_lengths.append(cur_window)
            stats['battles'] += 1
            if len(P.alive()) == 0 and len(E.alive()) > 0:
                stats['enemy_wins'] += 1
    return stats, awake, asleep, window_lengths


def show(tag, espec, pspec, pairs, seeds):
    s, aw, asl, wl = probe(espec, pspec, pairs, seeds)
    n = s['battles']
    print(f"\n=== {tag} ===")
    print(f"battles {n}  enemy win {100*s['enemy_wins']/n:.0f}%  "
          f"turns awake {s['awake_turns']}  asleep {s['asleep_turns']} "
          f"({100*s['asleep_turns']/max(1,s['awake_turns']+s['asleep_turns']):.1f}%)")
    if wl:
        print(f"sleep windows: {len(wl)}  mean length {sum(wl)/len(wl):.2f}  max {max(wl)}")
    tot = max(1, s['asleep_turns'])
    for k in ('asleep_damage', 'asleep_best_damage', 'asleep_setup',
              'asleep_heal', 'asleep_wasted', 'asleep_switch'):
        print(f"  {k:<20}{s[k]:>6}  {100*s[k]/tot:5.1f}%")
    print("  actions while foe asleep:",
          dict(sorted(asl.items(), key=lambda kv: -kv[1])[:6]))
    print("  actions while foe awake :",
          dict(sorted(aw.items(), key=lambda kv: -kv[1])[:6]))


if __name__ == '__main__':
    pairs = PE.sample_team_pairs(4)
    seeds = range(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
    models = sys.argv[2:] or [os.path.join(ROOT, 'models/nn52_ko.npz')]
    for m in models:
        show(os.path.basename(m), ('nnlean', dict(model=os.path.abspath(m))),
             ('status', {}), pairs, seeds)
    show('status heuristic', ('status', {}), ('status', {}), pairs, seeds)
