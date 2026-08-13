"""Walk the game in order against a progressing player, recording enemy decisions.

Pallet Town through the Elite Four with a Charmander starter, or any prefix of
that with --upto. The player carries a team forward - experience, evolutions, catches -
and each trainer is fought in the order the game presents them, so the states
the enemy AI sees are the ones it will actually see in the ROM.

The enemy plays MCTS and records (features, visit counts) exactly as
`nn_dataset_mcts.RecordingBrain` does, so the output drops straight into
`run_all.py --skip-data`.

    python nn_playthrough.py --upto PEWTER_CITY --runs 20 --out out/slice.npz
    python nn_playthrough.py --upto PEWTER_CITY --runs 1 --trace

`--trace` prints the team state at every chunk, which is the thing to read
first: if the level curve does not track the game's own, nothing downstream
means anything.
"""
import argparse
import collections
import os
import random
import sys
import time
from multiprocessing import Pool, cpu_count

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
BT.load(os.path.join(ROOT, 'pokered.gbc'))

import ai_full_eval as FE
import gen1_mcts as MC
import gen1_solver_brain as SB
import nn_contract as C
import rom_player as RP
import rom_progression as RPG
from nn_dataset_mcts import RecordingBrain
import rom_progression as _RPG

BOSSES = _RPG.hard_mode_classes()

# how far above the local trainers a player's catches and grinding may reach
LEVEL_MARGIN = 3


class CountingBrain:
    """Passes every decision through, and counts how many were switches.

    The player's switching is a property of the *data*, not of the AI under
    training, so it has to be measured rather than assumed: a brain that is
    allowed to switch and never does produces exactly the single-Pokemon
    distribution the rotation was added to avoid.
    """

    def __init__(self, inner):
        self.inner = inner
        self.decisions = self.switches = 0

    def choose(self, side, other, rng):
        act = self.inner.choose(side, other, rng)
        self.decisions += 1
        if isinstance(act, tuple) and act and act[0] == 'switch':
            self.switches += 1
        return act


def teacher_policy(o, seed, iters, prune):
    """The enemy brain whose decisions become the labels.

    Adaptive is not simply a bigger budget: measured over 645 whole-game
    decisions against a 6000-iteration reference, a flat 200 agrees 49% of the
    time overall but only 41% in the contested band, and the contested band is
    a third of all decisions. Spending the same total compute unevenly - a
    cheap probe everywhere, a deep search only where the position is still
    live - is what `tools/teacher_trace.py --adaptive` measures.
    """
    if isinstance(o, dict) and o.get('teacher') == 'solver':
        # Exact play for the move decision. Measured against exact Nash on 682
        # real decisions, MCTS agreed 17.3% of the time and a greedy heuristic
        # 86.8%; the solver is the thing both were being compared to.
        return SB.SolverBrain(fallback=FE.SwitchBrain())
    ad = o.get('adaptive') if isinstance(o, dict) else None
    if ad:
        probe, deep, contested = ad
        return MC.AdaptiveBrain(probe=probe, deep=deep, contested=contested,
                                rollout_brain=FE.StatusBrain(),
                                allow_switch=True, seed=seed, prune=prune)
    return MC.MCTSBrain(iterations=iters, rollout_brain=FE.StatusBrain(),
                        allow_switch=True, seed=seed,
                        state_keyed=True, reuse_tree=True, prune=prune)


def player_policy(kind, seed, iters):
    """The heuristic on the player's side of every recorded battle."""
    if kind == 'mcts':
        return MC.MCTSBrain(iterations=iters, rollout_brain=FE.StatusBrain(),
                            allow_switch=True, seed=seed ^ 0x5A5A,
                            state_keyed=True, reuse_tree=True)
    if kind == 'switch':
        return FE.SwitchBrain()
    if kind == 'stage':
        return FE.StageBrain()
    return FE.StatusBrain()


def play(upto, starter, seed, iters, X, Y, M, trace=False, catch=True,
         team_size=3, player_brain='status', wild_battles=3, boss_repeat=1,
         counts=None, progress=False, tag='', prov=None, rotate=False,
         roster='keep', spread=False, pstats=None, plan=None, prune=False,
         adaptive=None, teacher='mcts', chunk_lo=0, chunk_hi=None,
         state=None, record=True, snapshot_at=(), snapshots=None):
    """One playthrough. Returns (player, battles, wins for the enemy).

    Boss battles are replayed `boss_repeat` times to saturate the dataset with
    skilled-trainer states. Only the first pass is canonical: the repeats record
    decisions but award no experience and are not counted in the win rate, or
    the player would over-level on exactly the fights that matter and the curve
    calibrated against Brock would drift.

    Passing `plan` switches the walk into planning mode: every fight is appended
    to it as a (player team, enemy team, boss, repeats, seed, index) tuple and
    resolved with a cheap enemy so the player still progresses, but nothing is
    recorded. `replay` then regenerates the decisions from those tuples, and
    that pass parallelises across fights rather than across runs.
    """
    if state is None:
        player = RP.Player(starter=starter, catch=catch)
        rng = random.Random(seed)
        battles = enemy_wins = 0
    else:
        # Resumed mid-run in another process. The RNG travels with the player so
        # a segment continues the pilot's stream instead of restarting it, and
        # `battles` continues too because it seeds every battle - restarting it
        # would make two segments replay identical fights.
        psnap, battles, enemy_wins, rngstate = state
        player = RP.Player.restore(psnap)
        rng = random.Random()
        rng.setstate(rngstate)

    chunks = RPG.chunks(upto=upto, starter=starter, all_rivals=True)
    if chunk_hi is None:
        chunk_hi = len(chunks)
    for _ci, (map_const, fights, wild) in enumerate(chunks):
        # The snapshot is taken before the chunk is walked, so the segment that
        # starts here resumes from exactly the state the pilot had on entry.
        if snapshots is not None and _ci in snapshot_at:
            snapshots[_ci] = (player.snapshot(), battles, enemy_wins,
                              rng.getstate())
        if not (chunk_lo <= _ci < chunk_hi):
            continue
        # A player's team tracks the local difficulty. Without a cap the walk
        # order hands them Diglett's Cave before Pewter, they farm level 29
        # Dugtrio, and arrive at Brock (party L12-14) at level 29. Encounters
        # above what the area itself fields are simply not what an on-curve
        # player is fighting there.
        local = [m['level'] for _, _, mons in fights for m in mons]
        cap = max(local + player.levels() + [5]) + LEVEL_MARGIN
        near = [(lv, sp) for lv, sp in wild if lv <= cap]
        player.consider_catch(near, roster=roster)
        player.grind(near, wild_battles, rng, spread=spread)
        player.heal()                      # a Centre between areas
        for label, idx, eteam in fights:
            # All three starter branches of a rival are fought for data, but the
            # player only ever chose one starter, so only that branch is real:
            # the others award no experience and do not count as progression.
            canonical = (not label.startswith('Rival')
                         or idx == RPG.rival_index(label.split('#')[0] + '#1',
                                                   ((idx - 1) // 3) * 3 + 1,
                                                   starter))
            pteam, participants = player.battle_team(size=team_size,
                                                     foe=eteam[0], rotate=rotate)
            if not pteam:
                continue
            boss = label.split('#')[0] in BOSSES
            reps = (boss_repeat if boss else 1) if record else 1
            if plan is not None:
                # Planning walk: hand the fight to the parallel replay pass and
                # keep only what moves the player forward. The search is 99% of
                # the cost of a battle, so a walk without it is close to free.
                plan.append((pteam, eteam, boss, reps, seed, battles))
                reps = 1
            for rep in range(reps):
                before = len(X)
                prov_start = before
                if not record:
                    # the pilot: it only needs the outcome, because the outcome
                    # is what moves the player forward
                    rec = FE.StatusBrain()
                elif plan is None:
                    mcts = teacher_policy({'adaptive': adaptive,
                                           'teacher': teacher},
                                          seed + battles + 7919 * rep,
                                          iters, prune)
                    rec = RecordingBrain(mcts, X, Y, M)
                else:
                    rec = FE.StatusBrain()
                opp = CountingBrain(player_policy(player_brain, seed, iters))
                # a fresh player team each pass; run_battle mutates its teams
                ptm = [dict(m, stages=dict(m.get('stages', {})),
                            moves=list(m['moves'])) for m in pteam]
                etm = [dict(m, stages=dict(m.get('stages', {})),
                            moves=list(m['moves'])) for m in eteam]
                r = BT.run_battle(rec, opp, etm, ptm,
                                  seed=seed * 977 + battles + 104729 * rep)
                if pstats is not None:
                    pstats['decisions'] += opp.decisions
                    pstats['switches'] += opp.switches
                if counts is not None:
                    counts['boss' if boss else 'regular'] += len(X) - before
                # Outcome is only known once the battle ends, so the rows it
                # produced are tagged retrospectively by index range.
                if prov is not None:
                    for _ in range(prov_start, len(X)):
                        prov.append((1 if boss else 0,
                                     1 if r['enemy_won'] else 0))
                if rep:
                    continue                  # repeats are data only
                battles += 1
                enemy_wins += r['enemy_won']
                beaten = [(m['name'].upper(), m['level']) for m in eteam]
                if not r['enemy_won'] and canonical:
                    player.award(beaten, participants)
                if trace:
                    res = 'LOSS' if r['enemy_won'] else 'win '
                    tag = ' [boss x%d]' % reps if boss else ''
                    print(f'    {label:<16} {res} vs {[m["name"] for m in eteam]}'
                          f'{tag}')
        if trace and fights:
            boss_lv = [m['level'] for l, i, mm in fights
                       if l.split('#')[0] in BOSSES for m in mm]
            top = max(player.levels())
            note = (f'  | boss L{max(boss_lv)} vs player L{top} '
                    f'({top - max(boss_lv):+d})') if boss_lv else ''
            print(f'  [{map_const}] top L{top}{note}')
        elif progress and fights:
            # one line per area, so a run that takes minutes is not silent
            print(f'{tag}{map_const:<24} {battles:>3} battles, '
                  f'{len(X):>6,} rows, top L{max(player.levels())}', flush=True)
    return player, battles, enemy_wins


def starter_for(o, run):
    """Which starter run `run` walks with.

    Cycling matters beyond flavour: the starter decides which branch of every
    rival battle is canonical, which Pokemon travels in every party, and - by
    way of the type it covers - which wild catches the roster ends up leaning
    on. Four runs from one starter are four samples of one trajectory.
    """
    s = o['starters']
    return s[run % len(s)]


def _summary(player, battles, wins, X, counts, pstats, t0):
    """What one playthrough produced, for the aggregate report."""
    return dict(rows=len(X), battles=battles, wins=wins,
                top=max(player.levels()), boss=counts['boss'],
                regular=counts['regular'], owned=set(player.owned),
                usage=dict(player.usage), leads=dict(player.leads),
                decisions=pstats['decisions'], switches=pstats['switches'],
                secs=time.time() - t0)


def _run_one(args):
    """One playthrough in a worker. Returns arrays plus a summary.

    Playthroughs are sequential *internally* - team state carries forward - so
    this parallelism is across runs. Each worker gets its own interpreter and
    its own seed, and nothing has to survive pickling except the arrays.
    """
    seed, idx, narrate, o = args
    starter = starter_for(o, idx)
    X, Y, M, prov = [], [], [], []
    counts = collections.Counter()
    pstats = collections.Counter()
    t0 = time.time()
    # only one worker narrates chunk by chunk; 8 of them interleaving is noise
    player, battles, wins = play(
        o['upto'], starter, seed, o['iters'], X, Y, M, trace=False,
        catch=o['catch'], team_size=o['team_size'],
        player_brain=o['player_brain'], wild_battles=o['wild'],
        boss_repeat=o['boss_repeat'], counts=counts, progress=narrate,
        tag='    [run 0] ', prov=prov, rotate=o['rotate'],
        roster=o['roster'], spread=o['spread'], pstats=pstats,
        prune=o.get('prune', False), adaptive=o.get('adaptive'),
        teacher=o.get('teacher', 'mcts'))
    s = _summary(player, battles, wins, X, counts, pstats, t0)
    print(f'  run {idx:>3} finished: {battles} battles, {len(X):,} rows, '
          f'top L{s["top"]}, {s["secs"]:.0f}s', flush=True)
    s.update(X=np.array(X, np.float32), Y=np.array(Y, np.float32),
             M=np.array(M, np.float32), prov=np.array(prov, np.int8))
    return s


def _replay_fight(args):
    """Re-run one planned fight with the recording search. Data only.

    This is the expensive half of a playthrough and it depends on nothing but
    the two teams, so it parallelises across every fight of every run at once.
    That is the difference between `--runs 1` using one core and using all of
    them.
    """
    (pteam, eteam, boss, rep, seed, battles), o = args
    X, Y, M, prov = [], [], [], []
    mcts = teacher_policy(o, seed + battles + 7919 * rep, o['iters'],
                          o.get('prune', False))
    rec = RecordingBrain(mcts, X, Y, M)
    opp = CountingBrain(player_policy(o['player_brain'], seed, o['iters']))
    ptm = [dict(m, stages=dict(m.get('stages', {})),
                moves=list(m['moves'])) for m in pteam]
    etm = [dict(m, stages=dict(m.get('stages', {})),
                moves=list(m['moves'])) for m in eteam]
    r = BT.run_battle(rec, opp, etm, ptm,
                      seed=seed * 977 + battles + 104729 * rep)
    for _ in range(len(X)):
        prov.append((1 if boss else 0, 1 if r['enemy_won'] else 0))
    return (np.array(X, np.float32), np.array(Y, np.float32),
            np.array(M, np.float32), np.array(prov, np.int8),
            boss, len(X), opp.decisions, opp.switches)


def generate_split(o, runs, procs):
    """Plan every run sequentially, then replay every fight in parallel.

    The planning walk resolves each battle with the plain heuristic enemy rather
    than with the search, because the only thing the walk needs from a battle is
    who won - that is what decides whether experience is awarded and therefore
    what the next fight looks like. The recorded decisions all come from the
    replay pass, which does use the search.

    The cost of that shortcut is a level curve driven by heuristic outcomes
    instead of search outcomes. The search enemy wins more, so the player loses
    slightly more experience, and a run planned this way sits a little above one
    that is not. `--trace` prints the curve for both; check it before trusting a
    long generation to this path.
    """
    plans, summaries = [], []
    t0 = time.time()
    for r in range(runs):
        plan = []
        counts = collections.Counter()
        pstats = collections.Counter()
        X = []
        player, battles, wins = play(
            o['upto'], starter_for(o, r), 1000 + r, o['iters'], X, [], [],
            catch=o['catch'], team_size=o['team_size'],
            player_brain=o['player_brain'], wild_battles=o['wild'],
            boss_repeat=o['boss_repeat'], counts=counts, rotate=o['rotate'],
            roster=o['roster'], spread=o['spread'], pstats=pstats, plan=plan,
            prune=o.get('prune', False), adaptive=o.get('adaptive'),
            teacher=o.get('teacher', 'mcts'))
        summaries.append(_summary(player, battles, wins, X, counts, pstats, t0))
        # one job per replay, not per fight: a gym leader fought three times is
        # three times the work of a bug catcher fought once, and leaving them
        # bundled left the pool finishing 50 short jobs and then waiting on a
        # handful of long ones. Longest first for the same reason.
        for pteam, eteam, boss, reps, sd, idx in plan:
            plans += [((pteam, eteam, boss, rep, sd, idx), o)
                      for rep in range(reps)]
    plans.sort(key=lambda j: (j[0][2], len(j[0][0]) + len(j[0][1])),
               reverse=True)
    print(f'  planned {runs} runs, {len(plans)} battles in '
          f'{time.time()-t0:.0f}s', flush=True)

    X, Y, M, PROV = [], [], [], []
    counts = collections.Counter()
    pstats = collections.Counter()
    t1 = time.time()
    with Pool(min(procs, max(1, len(plans)))) as pool:
        for i, (x, y, m, pv, boss, n, dec, sw) in enumerate(
                pool.imap_unordered(_replay_fight, plans, chunksize=1), 1):
            if len(x):
                X.append(x); Y.append(y); M.append(m); PROV.append(pv)
            counts['boss' if boss else 'regular'] += n
            pstats['decisions'] += dec
            pstats['switches'] += sw
            if i % 25 == 0 or i == len(plans):
                rows = sum(len(v) for v in X)
                el = time.time() - t1
                print(f'  == {i}/{len(plans)} fights, {rows:,} rows, '
                      f'{el:.0f}s elapsed, eta {el/i*(len(plans)-i):.0f}s',
                      flush=True)
    # the planning walk recorded nothing, so the row counts come from here
    for s in summaries:
        s['rows'] = 0
    return (_stack(X), _stack(Y), _stack(M), _stack(PROV), summaries, counts,
            pstats)


def _weighted_split(n_chunks, segments, weights=None):
    """Contiguous ranges of near-equal cost.

    Weighted by trainer count rather than chunk count, because the battles are
    not evenly spread: an Elite Four chunk holds one trainer and Route 15 holds
    ten. Splitting on index alone makes the last segment set the wall time.
    """
    if weights is None:
        weights = [1] * n_chunks
    total = sum(weights)
    target = total / max(1, segments)
    bounds, lo, acc = [], 0, 0
    for i, w in enumerate(weights):
        acc += w
        if acc >= target * (len(bounds) + 1) and len(bounds) < segments - 1:
            bounds.append((lo, i + 1))
            lo = i + 1
    bounds.append((lo, n_chunks))
    return [b for b in bounds if b[0] < b[1]]


def _pilot_one(args):
    """Walk a run cheaply end to end, returning the state each segment starts from.

    This is the sequential half, and the reason splitting a run is possible at
    all. It plays the same battles with the plain heuristic enemy and records
    nothing, so it costs a few percent of the real pass while producing the team
    trajectory the parallel segments resume from.
    """
    seed, idx, o, boundaries = args
    snaps = {}
    t0 = time.time()
    player, battles, wins = play(
        o['upto'], starter_for(o, idx), seed, o['iters'], [], [], [],
        catch=o['catch'], team_size=o['team_size'],
        player_brain=o['player_brain'], wild_battles=o['wild'],
        boss_repeat=1, rotate=o['rotate'], roster=o['roster'],
        spread=o['spread'], record=False, snapshot_at=set(boundaries),
        snapshots=snaps)
    return idx, snaps, battles, wins, max(player.levels()), time.time() - t0


def _run_segment(args):
    """One contiguous slice of one playthrough, resumed from a pilot snapshot."""
    seed, run_idx, seg_idx, lo, hi, state, o = args
    X, Y, M, prov = [], [], [], []
    counts = collections.Counter()
    pstats = collections.Counter()
    t0 = time.time()
    play(o['upto'], starter_for(o, run_idx), seed, o['iters'], X, Y, M,
         catch=o['catch'], team_size=o['team_size'],
         player_brain=o['player_brain'], wild_battles=o['wild'],
         boss_repeat=o['boss_repeat'], counts=counts, prov=prov,
         rotate=o['rotate'], roster=o['roster'], spread=o['spread'],
         pstats=pstats, prune=o.get('prune', False),
         adaptive=o.get('adaptive'), teacher=o.get('teacher', 'mcts'),
         chunk_lo=lo, chunk_hi=hi, state=state)
    print(f'  run {run_idx:>3} seg {seg_idx}: chunks {lo}-{hi - 1}, '
          f'{len(X):,} rows, {time.time() - t0:.0f}s', flush=True)
    return (run_idx, seg_idx, np.array(X, np.float32), np.array(Y, np.float32),
            np.array(M, np.float32), np.array(prov, np.int8),
            counts['boss'], counts['regular'], pstats['decisions'],
            pstats['switches'])


def generate_segmented(o, runs, procs, segments):
    """Runs in parallel, and each run split across whatever cores are left.

    A playthrough is sequential - the team carries forward - so run count alone
    cannot fill a large machine. The two ways to spend spare cores answer
    different questions:

        more runs       more data, same wall time
        more segments   the same data, less wall time

    `runs` is how much data you want. Everything past it goes into segments, so
    32 runs on 256 cores runs 8 segments each and finishes ~8x sooner rather
    than quietly becoming 256 runs' worth of data nobody asked for. With
    segments == 1 this is an ordinary parallel-across-runs generation and the
    walk is exact.
    """
    chunks = RPG.chunks(upto=o['upto'], starter=o['starters'][0],
                        all_rivals=True)
    weights = [max(1, len(f)) for _, f, _ in chunks]
    bounds = _weighted_split(len(chunks), segments, weights)
    segments = len(bounds)
    starts = sorted({lo for lo, _ in bounds if lo > 0})

    summaries, snaps_by_run = [], {}
    t0 = time.time()
    if segments > 1:
        print(f'  {runs} runs x {segments} segments = {runs * segments} tasks '
              f'on {procs} CPUs', flush=True)
        jobs = [(1000 + r, r, o, starts) for r in range(runs)]
        with Pool(min(procs, len(jobs))) as pool:
            for idx, snaps, battles, wins, top, secs in pool.imap_unordered(
                    _pilot_one, jobs):
                snaps_by_run[idx] = snaps
                summaries.append(dict(rows=0, battles=battles, wins=wins,
                                      top=top, boss=0, regular=0, owned=set(),
                                      usage={}, leads={}, decisions=0,
                                      switches=0, secs=secs))
        print(f'  pilot pass done in {time.time()-t0:.0f}s; '
              f'replaying {runs * segments} segments', flush=True)
    else:
        print(f'  {runs} runs on {procs} CPUs, no splitting '
              f'(runs >= CPUs, or --segments 1)', flush=True)
        snaps_by_run = {r: {} for r in range(runs)}

    seg_jobs = []
    for r in range(runs):
        for si, (lo, hi) in enumerate(bounds):
            state = snaps_by_run[r].get(lo) if lo > 0 else None
            if lo > 0 and state is None:
                continue              # pilot never reached here; nothing to do
            seg_jobs.append((1000 + r, r, si, lo, hi, state, o))

    parts = {}
    counts = collections.Counter()
    pstats = collections.Counter()
    t1 = time.time()
    with Pool(min(procs, max(1, len(seg_jobs)))) as pool:
        for i, (r, si, x, y, m, pv, nb, nr, dec, sw) in enumerate(
                pool.imap_unordered(_run_segment, seg_jobs), 1):
            parts[(r, si)] = (x, y, m, pv)
            counts['boss'] += nb
            counts['regular'] += nr
            pstats['decisions'] += dec
            pstats['switches'] += sw
            if i % 10 == 0 or i == len(seg_jobs):
                rows = sum(len(v[0]) for v in parts.values())
                el = time.time() - t1
                print(f'  == {i}/{len(seg_jobs)} segments, {rows:,} rows, '
                      f'{el:.0f}s elapsed, eta {el/i*(len(seg_jobs)-i):.0f}s',
                      flush=True)

    # stitched back in run then segment order, so the dataset is the same rows
    # a sequential generation would have produced, in the same sequence
    order = sorted(parts)
    X = _stack([parts[k][0] for k in order if len(parts[k][0])])
    Y = _stack([parts[k][1] for k in order if len(parts[k][1])])
    M = _stack([parts[k][2] for k in order if len(parts[k][2])])
    PROV = _stack([parts[k][3] for k in order if len(parts[k][3])])
    if not summaries:
        summaries = [dict(rows=0, battles=0, wins=0, top=0, boss=0, regular=0,
                          owned=set(), usage={}, leads={}, decisions=0,
                          switches=0, secs=0)]
    return X, Y, M, PROV, summaries, counts, pstats


def _stack(parts):
    return np.vstack(parts) if parts else np.zeros((0, 0), np.float32)


def report(runs, upto, summaries, counts, pstats, rows, boss_repeat, secs,
           prov=None, walk_only=False):
    b = sum(s['battles'] for s in summaries)
    w = sum(s['wins'] for s in summaries)
    print(f'\n{runs} playthroughs to {upto or "the Elite Four"}, {b} battles, '
          f'{rows:,} recorded decisions in {secs:.0f}s')
    where = ' (planning walk, not the recorded battles)' if walk_only else ''
    print(f'  enemy win rate across the stretch: '
          f'{100*w/max(1,b):.1f}%{where}')
    # The label on every row is the search's judgement; whether that judgement
    # ended in a win is the other half of the signal, and it is the half that
    # only exists per row. Report it here so an imbalance is visible before a
    # long generation rather than after training on it.
    if prov is not None and len(prov):
        p = np.asarray(prov)
        won = p[:, 1] == 1
        bs = p[:, 0] == 1
        print(f'  recorded decisions from battles the enemy won: '
              f'{int(won.sum()):,} of {len(p):,} ({100*won.mean():.1f}%) - '
              f'boss {100*won[bs].mean() if bs.any() else 0:.1f}%, '
              f'regular {100*won[~bs].mean() if (~bs).any() else 0:.1f}%')
    tot = max(1, counts['boss'] + counts['regular'])
    print(f'  decisions from boss battles: {counts["boss"]:,} '
          f'({100*counts["boss"]/tot:.1f}%), regular {counts["regular"]:,} '
          f'(--boss-repeat {boss_repeat})')
    lv = sorted(s['top'] for s in summaries)
    print(f'  player top level at the end: min {lv[0]}, '
          f'median {lv[len(lv)//2]}, max {lv[-1]}')

    # The point of the playthrough path is that the enemy meets a varied team.
    # An unvaried one is the failure mode that looks like success - the rows
    # are there, they are just all the same matchup - so it is reported every
    # run rather than left to a separate audit.
    owned = set().union(*[s['owned'] for s in summaries]) if summaries else set()
    usage = collections.Counter()
    leads = collections.Counter()
    for s in summaries:
        usage.update(s['usage'])
        leads.update(s['leads'])
    ltot = max(1, sum(leads.values()))
    print(f'\n  player roster: {len(owned)} species owned across the runs, '
          f'{len(usage)} of them took part in a battle, {len(leads)} led one')
    top = leads.most_common(8)
    if top:
        print(f'  most common lead {top[0][0].title()} at '
              f'{100*top[0][1]/ltot:.1f}% of battles led')
        print('  leads: ' + ', '.join(f'{k.title()} {100*v/ltot:.0f}%'
                                      for k, v in top))
    d = max(1, pstats['decisions'])
    print(f'  player switched out on {pstats["switches"]:,} of {d:,} '
          f'decisions ({100*pstats["switches"]/d:.1f}%)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upto', default='',
                    help='stop after this map constant; empty walks the whole '
                         'game through the Elite Four')
    ap.add_argument('--starter', default='CHARMANDER',
                    help='comma-separated; runs cycle through the list, so '
                         '--starter CHARMANDER,SQUIRTLE,BULBASAUR walks a '
                         'different line each run')
    ap.add_argument('--runs', type=int, default=20)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--team-size', type=int, default=3,
                    help='player party size; the ROM allows up to 6')
    ap.add_argument('--rotate', action='store_true',
                    help='spread the lead across the roster instead of always '
                         'sending the hardest counter')
    ap.add_argument('--roster', default='keep', choices=['keep', 'diverse'],
                    help="'diverse' rotates the least-used party member out for "
                         'an unseen species and trains the newcomer to the '
                         "party's median level, instead of only ever accepting "
                         'a catch that out-levels the weakest member')
    ap.add_argument('--spread-grind', action='store_true',
                    help='give the bench a catch-up pass in the grass as well '
                         'as the lead, so a rotated-in species is worth using')
    ap.add_argument('--no-catch', action='store_true',
                    help='solo starter, no wild captures')
    ap.add_argument('--player-brain', default='status',
                    choices=['status', 'stage', 'switch', 'mcts'],
                    help="'switch' retreats from a losing matchup, which is the "
                         'only setting under which the enemy ever sees the '
                         'player leave a Pokemon in play and come back to it')
    ap.add_argument('--boss-repeat', type=int, default=3,
                    help='replay gym leaders, rivals and the other hard-mode '
                         'classes this many times for data (experience is '
                         'awarded once, so the level curve is unaffected)')
    ap.add_argument('--wild', type=int, default=3,
                    help='wild battles per route - the grinding knob, '
                         'calibrated against Brock (party L12-14): '
                         '0 -> L7, 2 -> L14, 3 -> L14-15, 8 -> L19, 16 -> L22')
    ap.add_argument('--out')
    ap.add_argument('--procs', type=int, default=cpu_count() or 1,
                    help='playthroughs run in parallel; one run is sequential '
                         'because team state carries forward')
    ap.add_argument('--segments', type=int, default=0,
                    help='split each run into this many contiguous chunk '
                         'ranges, replayed in parallel from a cheap pilot pass '
                         'and stitched back in order. 0 auto-sizes to '
                         'procs // runs, so spare cores make the same dataset '
                         'finish sooner instead of silently making a bigger '
                         'one. 1 disables splitting and the walk is exact')
    ap.add_argument('--split-fights', action='store_true',
                    help='parallelise across fights instead of across runs: '
                         'walk each run cheaply to enumerate its battles, then '
                         'replay them all through the pool. Use every core even '
                         'with fewer runs than cores; see generate_split for '
                         'what it costs')
    ap.add_argument('--teacher', default='mcts', choices=['mcts', 'solver'],
                    help="'solver' labels with exact Nash play from "
                         'gen1_solver instead of MCTS visit counts. See '
                         'tools/oracle_eval.py for why')
    ap.add_argument('--adaptive', default='',
                    help="'probe,deep,threshold' - spend a cheap probe on "
                         'every decision and the deep budget only on positions '
                         'still contested, e.g. 100,1200,0.40. Overrides '
                         '--iters for the teacher')
    ap.add_argument('--prune', action='store_true',
                    help='drop provably dead actions before the search builds '
                         'its tree - a status the foe already has, an attack '
                         'the foe is immune to, a stat move already pinned at '
                         'the cap. See tools/prune_eval.py for what it is worth')
    ap.add_argument('--trace', action='store_true')
    a = ap.parse_args()

    starters = [s.strip().upper() for s in a.starter.split(',') if s.strip()]
    adaptive = None
    if a.adaptive:
        _p, _d, _t = a.adaptive.split(',')
        adaptive = (int(_p), int(_d), float(_t))
    o = dict(upto=a.upto, starters=starters, iters=a.iters,
             catch=not a.no_catch, team_size=a.team_size,
             player_brain=a.player_brain, wild=a.wild,
             boss_repeat=a.boss_repeat, rotate=a.rotate, roster=a.roster,
             spread=a.spread_grind, prune=a.prune, adaptive=adaptive,
             teacher=a.teacher)

    t0 = time.time()
    counts = collections.Counter()
    pstats = collections.Counter()
    summaries = []

    segments = a.segments or max(1, a.procs // max(1, a.runs))
    if segments > 1 and not a.trace and not a.split_fights:
        X, Y, M, PROV, summaries, counts, pstats = generate_segmented(
            o, a.runs, a.procs, segments)
    elif a.split_fights and not a.trace:
        X, Y, M, PROV, summaries, counts, pstats = generate_split(
            o, a.runs, a.procs)
    elif a.trace or a.procs <= 1 or a.runs <= 1:
        X, Y, M, PROV = [], [], [], []
        for r in range(a.runs):
            if a.trace:
                print(f'--- run {r} ---')
            t1 = time.time()
            player, battles, wins = play(
                a.upto, starter_for(o, r), 1000 + r, a.iters, X, Y, M,
                trace=a.trace,
                catch=not a.no_catch, team_size=a.team_size,
                progress=(not a.trace and r == 0), tag='    [run 0] ',
                prov=PROV, rotate=a.rotate, roster=a.roster,
                spread=a.spread_grind, pstats=pstats, prune=a.prune,
                adaptive=adaptive, teacher=a.teacher,
                player_brain=a.player_brain, wild_battles=a.wild,
                boss_repeat=a.boss_repeat, counts=counts)
            summaries.append(_summary(player, battles, wins, X, counts,
                                      pstats, t1))
            if not a.trace:
                print(f'  run {r:>3} finished: {battles} battles, '
                      f'{len(X):,} rows total, top L{max(player.levels())}, '
                      f'{time.time()-t0:.0f}s', flush=True)
        X = np.array(X, np.float32); Y = np.array(Y, np.float32)
        M = np.array(M, np.float32); PROV = np.array(PROV, np.int8)
    else:
        jobs = [(1000 + r, r, r == 0, o) for r in range(a.runs)]
        Xs, Ys, Ms, Ps = [], [], [], []
        with Pool(min(a.procs, len(jobs))) as pool:
            done = 0
            for s in pool.imap_unordered(_run_one, jobs):
                if len(s['X']):
                    Xs.append(s.pop('X')); Ys.append(s.pop('Y'))
                    Ms.append(s.pop('M')); Ps.append(s.pop('prov'))
                counts['boss'] += s['boss']
                counts['regular'] += s['regular']
                pstats['decisions'] += s['decisions']
                pstats['switches'] += s['switches']
                summaries.append(s)
                done += 1
                rows = sum(len(v) for v in Xs)
                el = time.time() - t0
                print(f'  == {done}/{a.runs} runs, {rows:,} rows, {el:.0f}s '
                      f'elapsed, eta {el/done*(len(jobs)-done):.0f}s', flush=True)
        X, Y, M, PROV = _stack(Xs), _stack(Ys), _stack(Ms), _stack(Ps)

    report(a.runs, a.upto, summaries, counts, pstats, len(X), a.boss_repeat,
           time.time() - t0, prov=PROV, walk_only=a.split_fights)

    if a.out:
        X = np.asarray(X, np.float32); Y = np.asarray(Y, np.float32)
        M = np.asarray(M, np.float32)
        C.validate_dataset(X, Y, M, a.out)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        np.savez_compressed(a.out, X=X, Y=Y, M=M,
                            format_version=np.int64(C.FORMAT_VERSION),
                            feature_schema=np.str_(C.SCHEMA),
                            pool_version=np.int64(C.POOL_VERSION),
                            source=np.str_('playthrough:%s:%s'
                                           % ('+'.join(starters), a.upto)),
                            # per row: was it a boss battle, did the enemy win.
                            # Outcome-based filtering needs this and it cannot
                            # be recovered from the feature vector afterwards.
                            prov=np.asarray(PROV, np.int8))
        print(f'  wrote {a.out}: {len(X):,} rows')


if __name__ == '__main__':
    main()
