"""Does search on top of the shipped policy actually make it play better?

Benchmarks the ROM-integrated network alone against the same network wrapped in
AlphaGo-style MCTS, over a budget sweep, on the standard matchup sample. Reports
wall-clock per decision alongside win rate, because a Game Boy has a frame
budget and a result that costs 200x is a different claim than one that does not.

Everything is measured against the same team pairs and the same seed list, and
each row also reports the per-matchup spread - `evaluate_multi`'s docstring notes
one model scored 12/25/38/45% across four pairs, so a single aggregate without
the spread is not enough to select on.

    python tools/nn_mcts_benchmark.py models/nn60_c70.npz
    python tools/nn_mcts_benchmark.py models/nn60_c70.npz --iters 32,128 --seeds 40
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from parallel_eval import evaluate_multi, sample_team_pairs


def run(label, espec, pspecs, seed_list, team_pairs, procs, decisions):
    """One brain against every opponent. Returns a row dict."""
    row = {'brain': label, 'opponents': {}}
    wins = []
    t0 = time.time()
    turns_total = 0.0
    for oname, ospec in pspecs:
        wr, turns, pleft, use, per = evaluate_multi(espec, ospec, seed_list,
                                                    team_pairs, procs)
        row['opponents'][oname] = {'win': wr, 'turns': turns,
                                   'per_matchup': [round(v, 1) for v in per]}
        wins.append(wr)
        turns_total += turns
    row['mean_win'] = sum(wins) / len(wins)
    row['wall_s'] = time.time() - t0
    # decisions made = battles * turns, summed over opponents and matchups
    n_dec = len(seed_list) * len(team_pairs) * turns_total
    row['ms_per_decision'] = 1000.0 * row['wall_s'] * (procs or 1) / max(1.0, n_dec)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model', nargs='?',
                    default=os.path.join(ROOT, 'models/nn60_c70.npz'),
                    help='the model integrated in the ROM')
    ap.add_argument('--iters', default='32,128,400',
                    help='comma-separated MCTS budgets to sweep')
    ap.add_argument('--seeds', type=int, default=24)
    ap.add_argument('--team-pairs', type=int, default=4)
    ap.add_argument('--procs', type=int, default=os.cpu_count() or 1)
    ap.add_argument('--baseline-mcts', action='store_true',
                    help='also run the heuristic teacher MCTS for reference')
    ap.add_argument('--ablate', action='store_true',
                    help='also run prior-only and rollout-only variants')
    ap.add_argument('--opp-off', action='store_true',
                    help='also run with opponent_model=False, so the player is '
                         'searched as a UCB1 adversary rather than modelled as '
                         'the network. Tests whether modelling the player with '
                         'the net only helps against opponents that resemble it.')
    ap.add_argument('--json')
    a = ap.parse_args()

    budgets = [int(x) for x in a.iters.split(',') if x.strip()]
    seed_list = list(range(7200, 7200 + a.seeds))
    team_pairs = sample_team_pairs(a.team_pairs, seed=2468)
    opponents = [('damage', ('damage', {})), ('status', ('status', {}))]

    specs = [('NN alone (ROM)', ('nnfixed', {'model': a.model}))]
    for it in budgets:
        specs.append((f'NN+MCTS {it}',
                      ('nnmcts', dict(model=a.model, iterations=it, seed=5))))
    if a.opp_off:
        for it in budgets:
            specs.append((f'NN+MCTS {it} oppoff',
                          ('nnmcts', dict(model=a.model, iterations=it, seed=5,
                                          opponent_model=False))))
    if a.ablate:
        it = budgets[-1]
        specs.append((f'  prior only {it}',
                      ('nnmcts', dict(model=a.model, iterations=it, seed=5,
                                      nn_rollout=False))))
        specs.append((f'  no prior {it}',
                      ('mcts', dict(iterations=it, seed=5, allow_switch=True,
                                    opponent_model=True))))
        # rollouts are ~87% of search runtime; scoring the leaf statically buys
        # roughly 2x the iterations for the same wall clock, and iterations are
        # the lever that has reliably bought strength in this project
        specs.append((f'  depth0 {it}',
                      ('nnmcts', dict(model=a.model, iterations=it, seed=5,
                                      rollout_depth=0))))
    if a.baseline_mcts:
        for it in budgets:
            specs.append((f'teacher MCTS {it}',
                          ('mcts', dict(iterations=it, seed=5, allow_switch=True))))

    print(f'model      {a.model}')
    print(f'seeds      {len(seed_list)}  team pairs {len(team_pairs)}  '
          f'procs {a.procs}')
    print(f'opponents  {", ".join(n for n, _ in opponents)}\n')
    hdr = f'{"brain":<20}{"vs dmg":>8}{"vs sts":>8}{"mean":>8}{"wall":>8}{"ms/dec":>9}'
    print(hdr)
    print('-' * len(hdr))

    rows = []
    for label, spec in specs:
        row = run(label, spec, opponents, seed_list, team_pairs, a.procs, None)
        rows.append(row)
        print(f'{label:<20}{row["opponents"]["damage"]["win"]:>7.1f}%'
              f'{row["opponents"]["status"]["win"]:>7.1f}%'
              f'{row["mean_win"]:>7.1f}%{row["wall_s"]:>7.0f}s'
              f'{row["ms_per_decision"]:>9.1f}', flush=True)

    base = rows[0]['mean_win']
    print()
    for row in rows[1:]:
        d = row['mean_win'] - base
        print(f'{row["brain"]:<20}{d:+6.1f} pts vs NN alone   '
              f'per-matchup(dmg) {row["opponents"]["damage"]["per_matchup"]}')

    out = {'model': a.model, 'seeds': len(seed_list),
           'team_pairs': len(team_pairs), 'rows': rows}
    if a.json:
        with open(a.json, 'w') as f:
            json.dump(out, f, indent=2)
        print(f'\nwrote {a.json}')


if __name__ == '__main__':
    main()
