"""Which teacher actually wins? Paired over the same fights, same seeds.

`oracle_eval.py` scores single decisions against exact Nash. This scores whole
battles, because a teacher that agrees with the solver on every turn is only
interesting if that adds up to winning games.

    python teacher_eval.py --battles 160 --procs 8
"""
import argparse, collections, os, sys, time
from multiprocessing import Pool, cpu_count

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gen1_battle as BT
BT.load(os.path.join(ROOT, 'pokered.gbc'))
import ai_full_eval as FE, gen1_mcts as MC, gen1_solver_brain as SB
import nn_playthrough as NP


def brains(iters, seed):
    return [
        ('MCTS %d' % iters, lambda: MC.MCTSBrain(
            iterations=iters, rollout_brain=FE.StatusBrain(), allow_switch=True,
            seed=seed, state_keyed=True, reuse_tree=True)),
        ('greedy damage', lambda: FE.DamageBrain()),
        ('heuristic switch', lambda: FE.SwitchBrain()),
        ('exact solver', lambda: SB.SolverBrain(fallback=FE.SwitchBrain())),
    ]


def _one(args):
    (pteam, eteam, boss, reps, sd, idx), iters = args
    out = {}
    for tag, make in brains(iters, sd + idx):
        ptm = [dict(m, stages=dict(m.get('stages', {})),
                    moves=list(m['moves'])) for m in pteam]
        etm = [dict(m, stages=dict(m.get('stages', {})),
                    moves=list(m['moves'])) for m in eteam]
        t0 = time.time()
        r = BT.run_battle(make(), FE.SwitchBrain(), etm, ptm, seed=sd * 977 + idx)
        out[tag] = dict(won=int(r['enemy_won']), turns=r['turns'],
                        left=sum(1 for hp, mx, st in r['e_hp'] if hp > 0),
                        of=len(r['e_hp']), secs=time.time() - t0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--battles', type=int, default=160)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--procs', type=int, default=cpu_count() or 1)
    a = ap.parse_args()
    plan = []
    NP.play('', 'CHARMANDER', 1000, 50, [], [], [], catch=True, team_size=6,
            player_brain='switch', wild_battles=7, boss_repeat=1, rotate=True,
            roster='diverse', spread=True, plan=plan)
    step = max(1, len(plan) // a.battles)
    picked = plan[::step][:a.battles]
    print(f'{len(plan)} fights; {len(picked)} paired battles', flush=True)
    agg = collections.defaultdict(collections.Counter); n = 0
    t0 = time.time()
    with Pool(min(a.procs, len(picked))) as pool:
        for i, res in enumerate(pool.imap_unordered(
                _one, [(s, a.iters) for s in picked]), 1):
            n += 1
            for tag, d in res.items():
                for k, v in d.items(): agg[tag][k] += v
            if i % 20 == 0 or i == len(picked):
                el = time.time() - t0
                print(f'  {i}/{len(picked)}, {el:.0f}s, eta '
                      f'{el/i*(len(picked)-i):.0f}s', flush=True)
    print(f'\n{n} paired battles, player = SwitchBrain')
    print(f'  {"enemy teacher":<18}{"wins":>8}{"turns":>8}{"survivors":>12}{"s/battle":>11}')
    for tag, _ in brains(a.iters, 0):
        d = agg[tag]
        print(f'  {tag:<18}{100*d["won"]/n:>7.1f}%{d["turns"]/n:>8.1f}'
              f'{d["left"]/max(1,d["of"]):>11.1%}{d["secs"]/n:>11.2f}')


if __name__ == '__main__':
    main()
