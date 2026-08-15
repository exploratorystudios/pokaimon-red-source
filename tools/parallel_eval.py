"""Run battle evaluations across every core.

Threads do not help: this is CPU-bound pure Python, so the GIL serialises it.
Processes do, because each gets its own interpreter and battles are completely
independent.

Brains are described by a spec rather than passed as objects, so nothing has to
survive pickling - workers build their own. That also keeps each worker's RNG
independent instead of accidentally shared.

    from parallel_eval import evaluate
    evaluate(('mcts', dict(iterations=1000)), ('status', {}), seeds=range(40))
"""
import os
import sys
from multiprocessing import Pool, cpu_count

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_WORKER = {}


def _build(spec):
    """Construct a brain from (kind, kwargs). Imports happen inside the worker."""
    import gen1_battle as BT
    import gen1_mcts as MC
    import ai_full_eval as FE
    kind, kw = spec
    if kind == 'damage':
        return FE.DamageBrain()
    if kind == 'status':
        return FE.StatusBrain()
    if kind == 'stage':
        return FE.StageBrain()
    if kind == 'switch':
        return FE.SwitchBrain()
    if kind in ('setup', 'setup_only', 'setup_nomask', 'maskonly'):
        import ai_setup_teacher as SU
        return SU.BRAINS[kind]()
    if kind in ('feature', 'feature_nosetup'):
        import ai_feature_teacher as FT
        return FT.BRAINS[kind](**kw)
    if kind in ('crystal', 'crystal_plus', 'crystal_plus_noturn',
                'crystal_offensive'):
        import ai_crystal_brain as CB
        return CB.BRAINS[kind](**kw)
    if kind == 'nnfixed_fguard':
        # Exactly the ROM's AIPolicyGuardArm: liveness read off the Q6 feature
        # columns, not off the battle state. This is deliberately *weaker* than
        # `BT.dead_move` - a heal at full HP still reads live here, because
        # column 5 is a flag for "this is a heal", not "this heal accomplishes
        # something" - so benchmarking the state-based guard would overstate
        # what shipping the assembly actually buys.
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nnbrain_fixed import NNBrainFixed
        import nn_features_lean as _NF

        LIVE_COLS = (0, 5, 6, 7, 8, 9)

        class FeatureGuarded(NNBrainFixed):
            label = 'NN fixed-point + ROM feature guard'

            def choose(self, side, other, rng):
                acts = BT.legal_actions(side, False)
                if len(acts) == 1:
                    return acts[0]
                x = _NF.extract(side, other)
                # the ROM sees Q6 bytes, so a column below 1/128 is a zero there
                def live(i):
                    return any(round(x[i * 10 + c] * 64) > 0 for c in LIVE_COLS)
                mask = [i for i in acts if isinstance(i, int) and live(i)]
                pool = mask if mask else acts
                out = self.scores(x)
                best, bv = None, None
                for a in pool:
                    j = _NF.action_index(side, a)
                    if j is not None and (bv is None or out[j] > bv):
                        best, bv = a, out[j]
                return best if best is not None else pool[0]

        return FeatureGuarded(kw['model'])
    if kind == 'nnfixed_guard':
        # the trained policy behind the same dead-move mask the setup teacher
        # uses. `nnbrain_guard` predates the lean extractor and approximates
        # uselessness from the feature vector; this asks `BT.dead_move`, which
        # is a fact about the state, so teacher and student are held to one
        # definition and the comparison is not measuring two different guards.
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nnbrain_fixed import NNBrainFixed
        import ai_setup_teacher as SU

        # `moves_only` is the "switching removed at serve time" condition: the
        # two switch logits are computed and discarded, which is exactly what
        # AIPolicyChooseTrainerMove did before they were wired up.
        moves_only = kw.get('moves_only', False)

        class GuardedFixed(NNBrainFixed):
            label = ('NN fixed-point + dead-move mask'
                     + (', moves only' if moves_only else ''))

            def choose(self, side, other, rng):
                if moves_only:
                    acts = BT.legal_actions(side, False)
                    if len(acts) == 1:
                        act = acts[0]
                    else:
                        import nn_features_lean as _NF
                        out = self.scores(_NF.extract(side, other))
                        best, bv = None, None
                        for a in acts:
                            i = _NF.action_index(side, a)
                            if i is not None and (bv is None or out[i] > bv):
                                best, bv = a, out[i]
                        act = best if best is not None else acts[0]
                else:
                    act = NNBrainFixed.choose(self, side, other, rng)
                return SU.SetupBrain.undead(SU.SetupBrain(), side, other, act)

        return GuardedFixed(kw['model'])
    if kind == 'mcts':
        return MC.MCTSBrain(rollout_brain=FE.StatusBrain(), **kw)
    if kind == 'nnmcts':
        # the shipped policy used as prior + rollout inside the search
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nn_mcts import NNGuidedMCTS
        kw = dict(kw)
        kw.pop('path_dir', None)
        return NNGuidedMCTS(kw.pop('model'), **kw)
    if kind == 'nnfixed':
        # the model as the Game Boy computes it, integer for integer
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nnbrain_fixed import NNBrainFixed
        return NNBrainFixed(kw['model'])
    if kind == 'nnshared':
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nn_shared_head import SharedHeadBrain
        return SharedHeadBrain(kw['model'])
    if kind == 'nnmoves':
        # The ROM as it behaved *before* the switch logits were wired up:
        # AIPolicyChooseTrainerMove reduced only the first four output slots, so
        # the two switch logits were computed and discarded. Emulating that here
        # is the only way to measure what wiring them up is worth, because the
        # host brain has always been allowed to switch.
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nnbrain_fixed import NNBrainFixed
        import nn_features_lean as _NF

        class NNMovesOnly(NNBrainFixed):
            label = 'NN fixed-point, moves only (old ROM)'

            def choose(self, side, other, rng):
                acts = [a for a in BT.legal_actions(side, False)]
                if not acts:
                    return BT.legal_actions(side, True)[0]
                if len(acts) == 1:
                    return acts[0]
                out = self.scores(_NF.extract(side, other))
                best, bv = None, None
                for a in acts:
                    i = _NF.action_index(side, a)
                    if i is not None and (bv is None or out[i] > bv):
                        best, bv = a, out[i]
                return best if best is not None else acts[0]

        return NNMovesOnly(kw['model'])
    if kind == 'nnlean':
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nnbrain_lean import NNBrainLean
        return NNBrainLean(kw['model'])
    if kind == 'stagev1':
        # A rom60_v1 model, fed the encoding it was trained on. v2 stores
        # (stage+6)/12 and v1 stored stage/6, so old = 2*new - 1. Without this
        # the old model would be scored on inputs it never saw, which measures a
        # train/serve mismatch rather than the encoding.
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nnbrain_fixed import NNBrainFixed

        class StageV1(NNBrainFixed):
            label = 'NN fixed-point, v1 stage encoding'

            def scores(self, x):
                x = list(x)
                for i in range(52, 60):
                    x[i] = 2.0 * x[i] - 1.0
                return NNBrainFixed.scores(self, x)

        return StageV1(kw['model'])
    if kind == 'binsleep':
        # a model trained on the rom52_v1 binary sleep indicator, fed inputs
        # thresholded to match. Only nn_sleep_ablation.py should need this: it
        # exists so the feature can be compared without a train/serve mismatch
        # standing in for the result.
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nnbrain_fixed import NNBrainFixed
        import nn_sleep_ablation as AB

        class BinarySleep(NNBrainFixed):
            label = 'NN fixed-point, binary sleep'

            def scores(self, x):
                x = list(x)
                for col in AB.SLEEP_COLS:
                    x[col] = 1.0 if x[col] > 0 else 0.0
                return NNBrainFixed.scores(self, x)

        return BinarySleep(kw['model'])
    if kind == 'nn60':
        # 60-feature snapshot model, evaluated with the matching extractor
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nnbrain60 import NNBrain60
        return NNBrain60(kw['model'])
    if kind == 'nng':
        # NN with the option to refuse provably-useless moves at inference
        sys.path.insert(0, kw.get('path_dir', os.path.dirname(os.path.abspath(__file__))))
        from nnbrain_guard import NNBrainGuard
        return NNBrainGuard(kw['model'], guard=kw.get('guard', False))
    if kind == 'nn':
        sys.path.insert(0, kw.get('path_dir', '.'))
        from nnbrain import NNBrain
        return NNBrain(kw['model'])
    raise ValueError(f'unknown brain {kind}')


def _init(espec, pspec, eteam, pteam):
    import gen1_battle as BT
    import ai_full_eval as FE
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    BT.load(os.path.join(ROOT, 'pokered.gbc'))
    _WORKER['e'] = _build(espec)
    _WORKER['p'] = _build(pspec)
    _WORKER['eteam'] = eteam or FE.ENEMY_TEAM
    _WORKER['pteam'] = pteam or FE.PLAYER_TEAM


def _run(seed):
    import gen1_battle as BT
    use = {}
    r = BT.run_battle(_WORKER['e'], _WORKER['p'], _WORKER['eteam'],
                      _WORKER['pteam'], seed, usage=use)
    return r['enemy_won'], r['turns'], r['p_left'], use


def evaluate_multi(espec, pspec, seeds, team_pairs, procs=None):
    """Average over several team matchups.

    A single fixed matchup is not representative: the same model measured 12% on
    one team pair and 25/38/45% on three others drawn from the training pool.
    Selecting models on one matchup can therefore be wrong by 20+ points, so
    every reported score averages across a sample of matchups.
    """
    tot_w = tot_t = tot_p = 0.0
    usage = {}
    per_pair = []
    for eteam, pteam in team_pairs:
        wr, tn, pl, use = evaluate(espec, pspec, seeds, eteam, pteam, procs)
        per_pair.append(wr)
        tot_w += wr; tot_t += tn; tot_p += pl
        for k, v in use.items():
            usage[k] = usage.get(k, 0) + v
    n = len(team_pairs)
    return tot_w / n, tot_t / n, tot_p / n, usage, per_pair


def sample_team_pairs(n=4, seed=1234):
    """Fixed set of matchups drawn from the training pool, plus the classic one."""
    import random
    import ai_full_eval as FE
    from nn_dataset_mcts import POOL
    rng = random.Random(seed)
    pairs = [(FE.ENEMY_TEAM, FE.PLAYER_TEAM)]
    while len(pairs) < n:
        pairs.append((rng.sample(POOL, 3), rng.sample(POOL, 3)))
    return pairs


def evaluate(espec, pspec, seeds, eteam=None, pteam=None, procs=None):
    """Returns (win_rate, mean_turns, mean_player_left, move_usage)."""
    seeds = list(seeds)
    procs = procs or min(cpu_count(), len(seeds))
    with Pool(procs, initializer=_init,
              initargs=(espec, pspec, eteam, pteam)) as pool:
        out = pool.map(_run, seeds)
    wins = sum(o[0] for o in out)
    turns = sum(o[1] for o in out) / len(out)
    pleft = sum(o[2] for o in out) / len(out)
    usage = {}
    for o in out:
        for k, v in o[3].items():
            usage[k] = usage.get(k, 0) + v
    return 100.0 * wins / len(out), turns, pleft, usage


def main():
    import time
    seeds = list(range(7000, 7040))
    specs = [('status heuristic', ('status', {})),
             ('MCTS-1000', ('mcts', dict(iterations=1000, allow_switch=True, seed=5)))]
    for plabel, pspec in (('damage player', ('damage', {})),
                          ('status player', ('status', {}))):
        print(f'\n=== vs {plabel} ===')
        print(f'{"enemy brain":<20}{"win%":>7}{"turns":>7}{"wall":>8}  top moves')
        for lbl, espec in specs:
            t0 = time.time()
            wr, tn, pl, use = evaluate(espec, pspec, seeds)
            tot = sum(use.values()) or 1
            top = '  '.join(f'{k}:{100*v/tot:.0f}%'
                            for k, v in sorted(use.items(), key=lambda kv: -kv[1])[:3])
            print(f'{lbl:<20}{wr:>6.0f}%{tn:>7.1f}{time.time()-t0:>7.0f}s  {top}',
                  flush=True)


if __name__ == '__main__':
    main()
