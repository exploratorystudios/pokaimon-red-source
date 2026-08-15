"""Training data from the setup heuristic, over the trainers actually in the game.

`nn_trainer_pipeline.generate` records MCTS visit shares over the real roster.
This records the same rows from `ai_setup_teacher.SetupBrain` instead, because
the thing being taught here is a *policy shape* the search does not have: §"The
sleep window" measured the MCTS teacher spending 0.3% of its free turns on stat
moves, so no amount of MCTS data can teach setup. A heuristic that provably
sets up when safe and cashes the boost in can.

Labels are one-hot on the teacher's choice rather than a visit distribution.
That loses the search's uncertainty, which the confidence filter downstream
reads - so `--min-confidence` must be 0 for this data, and `run_setup_training.py`
passes it. A one-hot label is maximally confident by construction and filtering
on it would either keep everything or drop everything.

The mask is every action `BT.useful_actions` still considers live, matching
`nn_annotate`'s masking rather than labelling provably-dead moves as valid
alternatives.

    python nn_setup_dataset.py --battles 200 --out out_setup/raw.npz
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool, cpu_count

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import nn_contract as C
import nn_trainer_pipeline as TP

_W = {}


def _init(teacher, boss_only, min_level, switch_mask=True, soft=False):
    import gen1_battle as BT
    BT.load(os.path.join(ROOT, 'pokered.gbc'))
    import ai_full_eval as FE
    import nn_features_lean as NF
    import parallel_eval as PE
    _W.update(BT=BT, FE=FE, NF=NF, PE=PE, teacher=teacher,
              switch_mask=switch_mask, soft=soft,
              pairs=TP.matchups(boss_only=boss_only, min_level=min_level))


class HeuristicRecorder:
    """Wraps any heuristic brain and records (features, one-hot, mask)."""

    def __init__(self, brain, NF, BT, X, Y, M, switch_mask=True, soft=False):
        self.brain, self.NF, self.BT = brain, NF, BT
        self.X, self.Y, self.M = X, Y, M
        self.switch_mask = switch_mask
        # `soft` records how much the teacher preferred its choice, not merely
        # which one it made. A one-hot label throws away every margin the
        # scoring stack computed, and that loss is measurable: the student took
        # Sing on 72% of the turns it could land against its teacher's 90%,
        # on a decision whose every input is already a feature column. See
        # AI_IMPROVEMENT_NOTES.md "Why Sing looks rare in play".
        self.soft = soft and hasattr(brain, 'score_features')

    def choose(self, side, other, rng):
        act = self.brain.choose(side, other, rng)
        # Switches must be in the mask even though the teacher never takes one.
        # With `allow_switch=False` the two switch logits get no gradient at all,
        # and `nnbrain_fixed` still ranks them at inference: the first model
        # trained this way switched on 7% of its turns having never seen a switch
        # labelled either way. Masking them in teaches "ranked below the move I
        # chose", which is the actual lesson.
        acts = self.BT.useful_actions(side, other,
                                      allow_switch=self.switch_mask)
        if len(acts) < 2:
            return act
        feats = self.NF.extract(side, other)
        y = np.zeros(self.NF.NOUT, np.float32)
        m = np.zeros(self.NF.NOUT, np.float32)
        for a in acts:
            idx = self.NF.action_index(side, a)
            if idx is not None:
                m[idx] = 1.0
        chosen = self.NF.action_index(side, act)
        if chosen is None or m[chosen] == 0:
            # the teacher picked something the mask calls dead. That is a bug in
            # the teacher, not a label - drop the row rather than teach it.
            return act
        if self.soft:
            # exp(-(score - best)) turns the additive scores into positive
            # preference weights whose ratios are the score gaps. nn_train_ce
            # then raises them to 1/temp, so --temp is a temperature on the
            # teacher's own margins and --onehot remains the degenerate case.
            import math
            sc = self.brain.score_features(feats)
            best_s = min(sc[i] for i in range(len(sc)) if m[i] > 0)
            for i in range(len(sc)):
                if m[i] > 0:
                    y[i] = math.exp(-(sc[i] - best_s))
        else:
            y[chosen] = 1.0
        if m.sum() >= 2:
            self.X.append(feats)
            self.Y.append(y)
            self.M.append(m)
        return act


def _battle(seed):
    BT, FE, NF, PE = _W['BT'], _W['FE'], _W['NF'], _W['PE']
    label, eteam, pteam = _W['pairs'][seed % len(_W['pairs'])]
    X, Y, M = [], [], []
    rec = HeuristicRecorder(PE._build((_W['teacher'], {})), NF, BT, X, Y, M,
                            switch_mask=_W['switch_mask'], soft=_W['soft'])
    # the same three opponents dataset generation has always used, so the states
    # visited stay comparable with the MCTS-sourced datasets
    opp = [FE.DamageBrain(), FE.StatusBrain(), FE.StageBrain()][seed % 3]
    BT.run_battle(rec, opp, eteam, pteam, seed=seed)
    return (np.array(X, np.float32), np.array(Y, np.float32),
            np.array(M, np.float32))


def generate(battles, procs, out, teacher='setup', boss_only=False,
             min_level=1, switch_mask=True, soft=False):
    seeds = [700_000 + i for i in range(battles)]
    print(f'{battles} battles over the real roster, teacher={teacher}, '
          f'{procs} processes', flush=True)
    t0 = time.time()
    X, Y, M = [], [], []
    done = 0
    with Pool(procs, initializer=_init,
              initargs=(teacher, boss_only, min_level, switch_mask,
                        soft)) as pool:
        for x, y, m in pool.imap_unordered(_battle, seeds, chunksize=1):
            if len(x):
                X.append(x); Y.append(y); M.append(m)
            done += 1
            if done % 25 == 0:
                rows = sum(len(v) for v in X)
                print(f'  {done}/{battles} battles, {rows:,} rows, '
                      f'{time.time() - t0:.0f}s', flush=True)
    X, Y, M = np.vstack(X), np.vstack(Y), np.vstack(M)
    C.validate_dataset(X, Y, M, out)
    np.savez_compressed(out, X=X, Y=Y, M=M,
                        format_version=np.int64(C.FORMAT_VERSION),
                        feature_schema=np.str_(C.SCHEMA),
                        pool_version=np.int64(C.POOL_VERSION),
                        source=np.str_(f'rom_trainers/{teacher}'))
    print(f'\nwrote {out}: {len(X):,} rows in {time.time() - t0:.0f}s')
    return X, Y, M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--battles', type=int, default=200)
    ap.add_argument('--teacher', default='setup')
    ap.add_argument('--procs', type=int, default=cpu_count())
    ap.add_argument('--boss-only', action='store_true')
    ap.add_argument('--no-switch-mask', action='store_true',
                    help='label only the four move slots, leaving the switch '
                         'logits untrained. Only valid when the model is then '
                         'served moves-only (parallel_eval moves_only=True); '
                         'serving an argmax over untrained logits is the bug '
                         'this flag exists to measure, not a configuration.')
    ap.add_argument('--soft', action='store_true',
                    help="record the teacher's score margins as a distribution "
                         'rather than a one-hot on its choice. Requires a '
                         'teacher exposing score_features().')
    ap.add_argument('--min-level', type=int, default=1)
    ap.add_argument('--out', default=os.path.join(ROOT, 'out_setup', 'raw.npz'))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    generate(a.battles, a.procs, a.out, teacher=a.teacher,
             boss_only=a.boss_only, min_level=a.min_level,
             switch_mask=not a.no_switch_mask, soft=a.soft)


if __name__ == '__main__':
    main()
