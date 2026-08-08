"""Generate training data from the MCTS teacher.

Unlike the solver-labelled dataset, this teacher can see status, stat stages and
switching - the mechanics where the measured headroom actually is. Labels are
per-action values read from the same tree search the teacher plays with, with a
mask for actions it never visited so training does not learn from a fabricated
zero.

States come from real self-play battles rather than random sampling, so the
distribution matches what the policy will actually face.

Usage: python nn_dataset_mcts.py [n_battles] [out.npz] [--iters N]
"""
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen1_battle as BT
import gen1_damage as G
import gen1_mcts as MC
import nn_features as NF
import nn_contract as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BT.load(os.path.join(ROOT, 'pokered.gbc'))

import ai_full_eval as FE     # teams and heuristic brains

T = BT.mon

# Bumped whenever POOL changes. Owned by nn_contract so there is one definition;
# datasets record it, because a dataset only means something relative to the pool
# it was drawn from - and `sample_team_pairs` draws the benchmark matchups from
# POOL too, so widening it moves the yardstick as well as the training set.
# Numbers from different pool versions are not comparable.
POOL_VERSION = C.POOL_VERSION

# v2 (2026-08-06). Eight Pokemon could not express the questions being asked of
# it: no moveset paired sleep with setup, none paired sleep with healing, one
# carried Rest and none carried Recover, and 56 team combinations per side meant
# more battles bought repetition rather than information.
#
# Three moves were also removed as unfaithful, not as a balance choice.
# gen1_battle.py has no recoil code, so TAKE_DOWN was free damage; a 2-5 hit move
# resolves as a single hit, so DOUBLESLAP was under-valued; CLAMP is Wrap-style
# trapping, which is not modelled at all. `tools/nn_pool_check.py` enforces this.
POOL = [
    T('Jynx', ('ICE', 'PSYCHIC_TYPE'), 55, 155, 110, 100, 165, 130,
      ['LOVELY_KISS', 'ICE_PUNCH', 'BODY_SLAM', 'PSYCHIC_M']),
    T('Cloyster', ('WATER', 'ICE'), 53, 150, 125, 180, 140, 100,
      ['SCREECH', 'BLIZZARD', 'AURORA_BEAM', 'SURF']),
    T('Dewgong', ('WATER', 'ICE'), 54, 160, 120, 130, 130, 110,
      ['AURORA_BEAM', 'ICE_BEAM', 'REST', 'SURF']),
    T('Charizard', ('FIRE', 'FLYING'), 55, 165, 140, 120, 130, 140,
      ['FLAMETHROWER', 'SLASH', 'SWORDS_DANCE', 'BODY_SLAM']),
    T('Raichu', ('ELECTRIC', 'ELECTRIC'), 54, 145, 125, 105, 145, 155,
      ['THUNDERBOLT', 'THUNDER_WAVE', 'BODY_SLAM', 'AGILITY']),
    T('Machamp', ('FIGHTING', 'FIGHTING'), 55, 175, 165, 125, 95, 95,
      ['KARATE_CHOP', 'BODY_SLAM', 'LEER', 'SEISMIC_TOSS']),
    T('Gengar', ('GHOST', 'POISON'), 54, 140, 105, 100, 170, 150,
      ['HYPNOSIS', 'PSYCHIC_M', 'NIGHT_SHADE', 'THUNDERBOLT']),
    T('Golem', ('ROCK', 'GROUND'), 55, 180, 170, 190, 90, 75,
      ['EARTHQUAKE', 'BODY_SLAM', 'DEFENSE_CURL', 'ROCK_SLIDE']),

    # --- v2: sleep paired with setup, the pairing the policy could never learn
    T('Venusaur', ('GRASS', 'POISON'), 55, 170, 130, 130, 140, 125,
      ['SLEEP_POWDER', 'SWORDS_DANCE', 'BODY_SLAM', 'MEGA_DRAIN']),
    # Spore never misses, where Lovely Kiss is 75% and Hypnosis 60%. The landing
    # -chance feature is otherwise nearly constant across the pool, so this is
    # the only row that separates "sleep is worth a turn" from "this particular
    # sleep move is worth a turn".
    T('Parasect', ('BUG', 'GRASS'), 55, 165, 155, 145, 105, 70,
      ['SPORE', 'SWORDS_DANCE', 'SLASH', 'MEGA_DRAIN']),
    # --- v2: sleep paired with healing, and the only poison in the pool
    T('Exeggutor', ('GRASS', 'PSYCHIC_TYPE'), 55, 180, 145, 130, 165, 95,
      ['SLEEP_POWDER', 'PSYCHIC_M', 'POISONPOWDER', 'MEGA_DRAIN']),
    T('Hypno', ('PSYCHIC_TYPE', 'PSYCHIC_TYPE'), 54, 170, 120, 125, 145, 110,
      ['HYPNOSIS', 'PSYCHIC_M', 'REST', 'SEISMIC_TOSS']),
    # --- v2: setup paired with healing, on a wall that can afford the turns
    T('Snorlax', ('NORMAL', 'NORMAL'), 55, 230, 155, 125, 125, 75,
      ['BODY_SLAM', 'REST', 'AMNESIA', 'EARTHQUAKE']),
    T('Slowbro', ('WATER', 'PSYCHIC_TYPE'), 55, 190, 145, 165, 145, 75,
      ['SURF', 'AMNESIA', 'REST', 'PSYCHIC_M']),
    # --- v2: Recover rather than Rest, so healing is not synonymous with sleep
    T('Alakazam', ('PSYCHIC_TYPE', 'PSYCHIC_TYPE'), 55, 140, 95, 95, 180, 165,
      ['PSYCHIC_M', 'RECOVER', 'THUNDER_WAVE', 'SEISMIC_TOSS']),
    T('Starmie', ('WATER', 'PSYCHIC_TYPE'), 55, 150, 120, 130, 155, 160,
      ['SURF', 'PSYCHIC_M', 'RECOVER', 'THUNDER_WAVE']),
    # --- v2: more type coverage and a second paralysis+setup carrier
    T('Zapdos', ('ELECTRIC', 'FLYING'), 55, 165, 140, 135, 165, 145,
      ['THUNDERBOLT', 'DRILL_PECK', 'THUNDER_WAVE', 'AGILITY']),
    T('Rhydon', ('GROUND', 'ROCK'), 55, 195, 180, 175, 95, 95,
      ['EARTHQUAKE', 'ROCK_SLIDE', 'BODY_SLAM', 'LEER']),
    T('Tauros', ('NORMAL', 'NORMAL'), 55, 165, 155, 145, 120, 165,
      ['BODY_SLAM', 'EARTHQUAKE', 'BLIZZARD', 'THUNDERBOLT']),
]


class RecordingBrain:
    """Plays with MCTS and records (features, action values) for each decision."""

    def __init__(self, mcts, X, Y, M):
        self.mcts = mcts
        self.X, self.Y, self.M = X, Y, M

    def choose(self, side, other, rng):
        acts = BT.legal_actions(side, self.mcts.allow_switch)
        if len(acts) == 1:
            return acts[0]
        feats = NF.extract(side, other)
        vals, root_e = self.mcts.visit_policy(side, other)
        y = np.zeros(NF.NOUT, np.float32)
        m = np.zeros(NF.NOUT, np.float32)
        best, bestv = None, -1e18
        for act, v in zip(root_e, vals):
            idx = NF.action_index(side, act)
            if idx is None:
                continue
            y[idx] = v            # share of the search's visits
            m[idx] = 1.0          # every legal action is labelled now
            if v > bestv:
                best, bestv = act, v
        if m.sum() >= 2:                 # a single option teaches nothing
            self.X.append(feats)
            self.Y.append(y)
            self.M.append(m)
        return best if best is not None else acts[0]


def main():
    n_battles = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'nn_mcts_dataset.npz')
    iters = 300
    if '--iters' in sys.argv:
        iters = int(sys.argv[sys.argv.index('--iters') + 1])

    rng = random.Random(31337)
    X, Y, M = [], [], []
    mcts = MC.MCTSBrain(iterations=iters, rollout_brain=FE.StatusBrain(),
                        allow_switch=True, seed=7, state_keyed=True,
                        reuse_tree=True)
    rec = RecordingBrain(mcts, X, Y, M)
    opponents = [FE.DamageBrain(), FE.StatusBrain(), FE.StageBrain()]

    t0 = time.time()
    for b in range(n_battles):
        mcts.reset_tree()  # battles are independent; only reuse within one battle
        eteam = rng.sample(POOL, 3)
        pteam = rng.sample(POOL, 3)
        opp = opponents[b % len(opponents)]
        BT.run_battle(rec, opp, eteam, pteam, seed=1000 + b)
        if (b + 1) % 5 == 0:
            print(f'  [{b+1}/{n_battles}] {len(X):,} rows, '
                  f'{time.time()-t0:.0f}s', flush=True)
            np.savez_compressed(out + '.partial', X=np.array(X, np.float32),
                                Y=np.array(Y, np.float32), M=np.array(M, np.float32))

    X = np.array(X, np.float32); Y = np.array(Y, np.float32); M = np.array(M, np.float32)
    C.validate_dataset(X, Y, M, out)
    np.savez_compressed(out, X=X, Y=Y, M=M, format_version=np.int64(C.FORMAT_VERSION),
                            feature_schema=np.str_(C.SCHEMA), pool_version=np.int64(C.POOL_VERSION))
    if os.path.exists(out + '.partial'):
        os.remove(out + '.partial')
    print(f'\nwrote {out}')
    print(f'  rows {len(X):,}  features {X.shape[1]}  outputs {Y.shape[1]}')
    legal = M.sum(axis=1)
    print(f'  mean legal actions {legal.mean():.2f}')
    sw = M[:, NF.NMOVES:].sum() / max(1, M.sum())
    print(f'  switch actions were {100*sw:.1f}% of legal options')
    spread = np.array([y[m > 0].max() - y[m > 0].min() for y, m in zip(Y, M)])
    print(f'  decision spread: median {np.median(spread):.4f}, '
          f'{100*np.mean(spread > 0.05):.1f}% above 0.05')


if __name__ == '__main__':
    main()
