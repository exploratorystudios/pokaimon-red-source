"""Annotate a dataset: remove labels that are provably wrong.

MCTS visit counts are noisy. When several actions look similar the argmax can
land on a move that cannot possibly do anything - most often a status move
aimed at a target that is already statused or immune, where the landing chance
is exactly zero. In the 60-feature dataset that was **16.1% of all labels**, and
it is precisely what the trained policy reproduced: Lovely Kiss on 43% of turns
against the teacher's 23%.

These are not judgement calls. A status move with zero landing chance, no
damage, no heal and no stat effect does nothing whatsoever. Masking it out is
correcting a label error, not injecting an opinion.

What this does, per row:
  - mask any move that provably cannot act (status with 0 chance and no other
    effect; a heal at full health)
  - renormalise the remaining targets
  - drop rows left with fewer than two live options, which teach nothing

Usage: python nn_annotate.py in.npz out.npz [--sleep-window]
                            [--min-confidence=0.35]

``--sleep-window`` additionally redirects a label onto the hardest-hitting move
when the foe's remaining sleep counter alone pays for the kill. That one is an
opinion, not a proof; measure it before shipping it.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nn_features as NF
import nn_contract as C

PM, NM = NF.PER_MOVE, NF.NMOVES
FULL_HP = 0.95
CAP = 1.0 - 1e-6          # a stage feature is stage/6, so +-1.0 is the +-6 cap
STAGE_ME, STAGE_FOE = 52, 56   # atk, dfn, spc, spe per side


def _stat_capped(x, offup, othup, foedn):
    """True when a stat move provably cannot move any stage it might target.

    The per-move features record *which class* of stat change a move makes, not
    which stat, so this only fires when every stat in that class is already
    pegged. Conservative on purpose: masking a move that could still do
    something would be an opinion, and opinions have measured negative here.

    Worth the care - 85% of the network's stat moves were used at the cap, where
    `apply_stage` clamps and returns False, so they did nothing whatsoever.
    """
    me, foe = x[STAGE_ME:STAGE_ME + 4], x[STAGE_FOE:STAGE_FOE + 4]
    atk, dfn, spc, spe = me
    if offup > 0 and not (atk >= CAP and spc >= CAP):
        return False                     # attack or special can still rise
    if othup > 0 and not (dfn >= CAP and spe >= CAP):
        return False
    if foedn > 0 and not all(v <= -CAP for v in foe):
        return False                     # some foe stat can still fall
    return True


def useless_move(x, j, own_hp):
    """True if move j provably cannot accomplish anything in this state."""
    b = j * PM
    dmg, heal, chance = x[b], x[b + 5], x[b + 6]
    offup, othup, foedn = x[b + 7], x[b + 8], x[b + 9]
    if heal > 0.5:
        return own_hp > FULL_HP          # healing at full health does nothing
    if dmg > 0:
        return False                     # it deals damage; always a real option
    if offup > 0 or othup > 0 or foedn > 0:
        # a stat move only counts as a real option while a stage can still move
        return _stat_capped(x, offup, othup, foedn) and chance <= 1e-3
    return chance <= 1e-3                # a status move that cannot land


def ko_available(x, M_row):
    """Move indices whose expected damage already exceeds the target's HP."""
    return [j for j in range(NM)
            if M_row[j] > 0 and x[j * PM + 3] > 0.5]


def dominated_by(x, M_row, a):
    """OFF BY DEFAULT - it measured worse in battle (-3 points).

    The comparison looks at damage, accuracy and KO status but ignores status
    chance and stat effects, so it overrides a lower-damage move that carries a
    paralysis or freeze chance with a bigger pure-damage one. That is not
    dominance, and it discards exactly the conditional value the teacher was
    capturing. Kept for reference; enable only with a measurement to justify it.

    The general lesson: removing *provably wrong* labels (an action that cannot
    do anything) was worth 15 points. Encoding an opinion about which of two
    real options is better was worth nothing or less.
    """
    if a >= NM or x[a * PM] <= 0:
        return None
    ba = a * PM
    best, bestd = None, x[ba]
    for j in range(NM):
        if j == a or M_row[j] <= 0:
            continue
        c = j * PM
        if (x[c] > bestd + 0.05 and x[c + 4] >= x[ba + 4] - 1e-6
                and x[c + 3] >= x[ba + 3]):
            best, bestd = j, x[c]
    return best


def sleep_window_finish(x, M_row):
    """Hardest-hitting move when the remaining sleep window alone is lethal.

    OFF BY DEFAULT, and an opinion rather than a proof - but a narrow one. The
    foe cannot act for the k turns left on its sleep counter (feature 45, Q6 of
    k/7), so k unopposed attacks are available. When the best expected damage
    repeated over those turns already exceeds the foe's remaining HP, spending
    one of them on anything else gives back a kill that was already banked.

    Measured and rejected: 62% against 72% for the same data without it, ten
    points worse. It does what it claims - hardest-hit during the window rises
    from 33.6% to 86.5% of turns - and playing that way is worse, because
    accuracy and type coverage beat raw expected damage often enough that the
    biggest number is not the right move even on a free turn. Kept for the
    record, like dominated_by; do not enable without a fresh measurement.

    This is deliberately *not* "set up during sleep". That was measured twice -
    an MCTS teacher with a rollout policy that can cash in a boost still chose
    setup on 0.3% of sleep turns, and lost 10 points doing it. The free turns
    are already worth their face value in damage.
    """
    k = int(round(x[45] * 7))
    if k < 1:
        return None
    best = max((j for j in range(NM) if M_row[j] > 0 and x[j * PM] > 0),
               key=lambda j: x[j * PM], default=None)
    if best is None:
        return None
    # feature 0 is expected damage as a fraction of the foe's current HP
    return best if x[best * PM] * k >= 1.0 else None


def annotate(X, Y, M, report=False, take_kills=True, fix_dominated=False,
             sleep_window=False, min_confidence=0.0, prov=None):
    """`min_confidence` drops rows where the search never committed.

    Labels are visit shares. When the winning action holds only a small share,
    the argmax is noise rather than judgement, and training on it teaches a
    preference the teacher does not actually hold. Measured on the playthrough
    set: 30% of rows have a winner below 30% of visits, and switches are
    over-represented among them (winning share 0.339 against 0.409 for moves)
    because a six-Pokemon team offers up to nine actions for 300 iterations to
    split between.

    `prov` is the per-row (boss, enemy won) provenance the playthrough
    generator attaches. It carries no information this function uses, but this
    function drops rows, so it has to be subset alongside them or the outcome
    signal cannot be recovered downstream - which is what used to happen, and
    is why nn_outcome_filter.py could only ever be run on raw datasets.

    That is the mechanism behind the policy switching on 57% of its turns while
    its labels only chose switch 27% of the time - the same amplification the
    sleep bug showed, where 23% in the labels became 43% in play. Unlike a rule
    about which action is better, this discards only labels the search itself
    was unsure of.
    """
    keep, masked, dropped, kills, domfix, slpfix, weak = [], 0, 0, 0, 0, 0, 0
    Y = Y.copy(); M = M.copy()
    for i in range(len(X)):
        own_hp = X[i, NM * PM]
        for j in range(NM):
            if M[i, j] > 0 and useless_move(X[i], j, own_hp):
                M[i, j] = 0.0
                Y[i, j] = 0.0
                masked += 1
        # take the kill. If a move already finishes the target, the label
        # should be that move: MCTS visit counts on a near-tie often wander off
        # a winning line, and 13.1% of labels passed up a lethal hit. Not
        # strictly optimal in every position, but wrong far less often than the
        # noise it replaces.
        if take_kills:
            kos = ko_available(X[i], M[i])
            if kos and int(np.argmax(np.where(M[i] > 0, Y[i], -1e9))) not in kos:
                pick = max(kos, key=lambda j: X[i, j * PM])   # hardest-hitting
                Y[i] = np.zeros_like(Y[i])
                Y[i][pick] = 1.0
                kills += 1

        # a strictly dominated attack is never the right attack. 12% of labels
        # picked one, which is exactly the largest observed disagreement with
        # the teacher: same category (damage), wrong move within it.
        if fix_dominated:
            cur = int(np.argmax(np.where(M[i] > 0, Y[i], -1e9)))
            better = dominated_by(X[i], M[i], cur)
            if better is not None:
                Y[i] = np.zeros_like(Y[i])
                Y[i][better] = 1.0
                domfix += 1

        if sleep_window:
            pick = sleep_window_finish(X[i], M[i])
            if pick is not None and int(np.argmax(np.where(M[i] > 0, Y[i], -1e9))) != pick:
                Y[i] = np.zeros_like(Y[i])
                Y[i][pick] = 1.0
                slpfix += 1

        live = M[i] > 0
        if live.sum() < 2:
            dropped += 1
            continue
        if min_confidence > 0:
            b = int(np.argmax(np.where(live, Y[i], -1e9)))
            tot = Y[i][live].sum()
            if tot <= 0 or Y[i][b] / tot < min_confidence:
                weak += 1
                continue
        s = Y[i][live].sum()
        if s > 0:
            Y[i][live] /= s
        else:
            Y[i][live] = 1.0 / live.sum()
        keep.append(i)
    keep = np.array(keep)
    if report:
        print(f'  masked {masked:,} impossible actions')
        print(f'  redirected {kills:,} labels onto an available kill')
        print(f'  redirected {domfix:,} labels off a strictly dominated attack')
        print(f'  redirected {slpfix:,} labels onto a kill the sleep window pays for')
        print(f'  dropped {weak:,} rows the search was unsure of')
        print(f'  dropped {dropped:,} rows left with <2 options')
        print(f'  kept {len(keep):,} of {len(X):,} rows')
    if prov is None:
        return X[keep], Y[keep], M[keep]
    return X[keep], Y[keep], M[keep], np.asarray(prov)[keep]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    flags = {a for a in sys.argv[1:] if a.startswith('--')}
    src, dst = args[0], args[1]
    d = np.load(src)
    C.validate_archive(d, src)
    X, Y, M = d['X'], d['Y'], d['M']
    print(f'{src}: {len(X):,} rows, {X.shape[1]} features')
    C.validate_dataset(X, Y, M, src)

    # how often was the labelled best action one of the impossible ones
    best = np.argmax(np.where(M > 0, Y, -1e9), axis=1)
    bad = sum(1 for i in range(len(X))
              if best[i] < NM and useless_move(X[i], best[i], X[i, NM * PM]))
    print(f'  labels pointing at an impossible action: {bad:,} ({100*bad/len(X):.1f}%)')

    conf = 0.0
    for f in flags:
        if f.startswith('--min-confidence='):
            conf = float(f.split('=', 1)[1])
    prov = d['prov'] if 'prov' in d and len(d['prov']) == len(X) else None
    # `--no-take-kills` matters for a solver-labelled set. Redirecting a label
    # onto the hardest-hitting available KO was a repair for an MCTS teacher
    # that passed up a lethal hit 13.1% of the time. The solver does not: it
    # already values the KO exactly, and may be declining it on purpose when the
    # KO is only *expected* and the safer line wins more often. Overriding that
    # replaces an optimal label with a heuristic one.
    out = annotate(X, Y, M, report=True,
                   take_kills='--no-take-kills' not in flags,
                   sleep_window='--sleep-window' in flags,
                   min_confidence=conf, prov=prov)
    X2, Y2, M2 = out[:3]
    C.validate_dataset(X2, Y2, M2, dst)
    extra = {'prov': np.asarray(out[3], np.int8)} if prov is not None else {}
    if prov is None:
        print('  no per-row provenance in the source; the win/lose signal will '
              'not reach the training set')
    np.savez_compressed(dst, X=X2, Y=Y2, M=M2,
                        format_version=np.int64(C.FORMAT_VERSION),
                        feature_schema=np.str_(C.SCHEMA),
                        pool_version=np.int64(C.POOL_VERSION), **extra)

    best2 = np.argmax(np.where(M2 > 0, Y2, -1e9), axis=1)
    bad2 = sum(1 for i in range(len(X2))
               if best2[i] < NM and useless_move(X2[i], best2[i], X2[i, NM * PM]))
    print(f'  after: {bad2:,} impossible labels remain')
    print(f'wrote {dst}')


if __name__ == '__main__':
    main()
