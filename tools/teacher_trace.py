"""Watch the MCTS teacher decide, and check it against something that cannot be wrong.

Every label in the dataset is a visit distribution produced by `gen1_mcts` at
`--iters` iterations. The trained policy's 90% agreement with those labels says
only that it copies the teacher faithfully; it says nothing about whether the
teacher was right. If the teacher is wrong 15% of the time, the ceiling of this
whole pipeline is 85% and no amount of training data moves it.

So this measures the teacher against two references it cannot argue with:

  deep search   the same search at `--deep` times the iterations. Where 200
                iterations disagree with 4000, the 200-iteration label is
                sampling noise rather than judgement. This is available at
                every decision.

  exact Nash    `gen1_solver.MatchupSolver` enumerates the reachable states of
                a fixed 1v1 matchup and solves it exactly - no evaluation
                function, no tuned weights, just +1/-1 on a faint. Where the
                teacher disagrees with this, the teacher is simply wrong. Only
                available on move-only decisions in a matchup small enough to
                enumerate, which is why the deep-search reference carries the
                rest.

It also flags the pathologies the pipeline already patches after the fact in
`nn_annotate.py` - passing up a lethal hit, spending a turn on a move that
cannot do anything. Those patches exist because someone noticed the teacher
doing it; counting them here says how much is left.

    python teacher_trace.py --upto CERULEAN_CITY --battles 2
    python teacher_trace.py --upto CERULEAN_CITY --battles 30 --quiet --no-exact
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
import gen1_damage as G
import gen1_effects as EF
import gen1_mcts as MC
import gen1_solver as SV
import gen1_stages as SG
import gen1_status as ST
import nn_playthrough as NP

MT = BT.MOVETABLE
BUCKETS, MODEL_ACC, MAX_STATES = 3, True, 600_000


def rec_of(m, i):
    return MT[G.MOVES[m['moves'][i]]]


def act_name(side, act):
    if isinstance(act, tuple):
        return f'switch->{side.mons[act[1]]["name"]}'
    return side.cur['moves'][act]


# Effects `gen1_battle.apply_effect` really implements. None of them is a
# status in `gen1_status.PRIMARY`, none is a stat stage, and none deals damage,
# so the 60-feature vector renders every one of them as a move that does
# nothing - and `nn_annotate.useless_move` then masks it as impossible. The
# teacher plays in the simulator, where they work; the annotator scores it
# against the features, where they do not. That gap is not the teacher being
# wrong, and this tool must not report it as such.
SIMULATED_BUT_INVISIBLE = {
    EF.CONFUSION: 'confusion', EF.CONFUSION_SIDE: 'confusion',
    EF.LEECH_SEED: 'leech seed', EF.LIGHT_SCREEN: 'light screen',
    EF.REFLECT: 'reflect', EF.MIST: 'mist', EF.HAZE: 'haze',
    EF.FOCUS_ENERGY: 'focus energy',
}


def invisible_to_features(rec):
    """The move does something in the simulator that no feature can express."""
    return (rec['power'] == 0
            and rec['effect'] in SIMULATED_BUT_INVISIBLE
            and ST.status_from_move(rec) is None
            and SG.stat_effect(rec) is None)


def flags(side, other, act):
    """Pathologies that need no reference to call wrong."""
    me, foe = side.cur, other.cur
    out = []
    dmg = [BT.expected_damage(rec_of(me, i), me, foe)
           for i in range(len(me['moves']))]
    kills = [i for i, d in enumerate(dmg) if d >= foe['hp']]
    if kills and not (isinstance(act, int) and act in kills):
        out.append('passed up a kill')
    if isinstance(act, int):
        rec = rec_of(me, act)
        info = ST.status_from_move(rec)
        if invisible_to_features(rec):
            # not an error by the teacher: an error the *pipeline* will make
            # about the teacher, which is the more useful thing to count
            out.append(f'{SIMULATED_BUT_INVISIBLE[rec["effect"]]}: '
                       f'real in sim, masked by the annotator')
        elif rec['power'] == 0:
            eff = SG.stat_effect(rec)
            if info is not None and foe['status'] != ST.NONE:
                out.append('status on a statused foe')
            elif info is None and eff is None:
                out.append('move with no effect')
        elif dmg[act] <= 0:
            out.append('attack that cannot damage')
    else:
        inc = max((BT.expected_damage(rec_of(foe, j), foe, me)
                   for j in range(len(foe['moves']))), default=0)
        if max(dmg, default=0) > inc * 1.5:
            out.append('switched out of a winning matchup')
    return out


class SolverOracle:
    """Exact Nash play for the enemy in a fixed matchup, cached per pairing."""

    def __init__(self):
        self.cache = {}
        self.solved = self.missed = 0

    def best(self, enemy, player):
        key = (tuple(enemy['moves']), enemy['maxhp'], enemy['atk'],
               enemy['spc'], enemy['spe'], tuple(enemy['types']),
               enemy['level'], player['maxhp'], tuple(player['moves']),
               player['atk'], player['spc'], player['spe'])
        if key not in self.cache:
            try:
                e0 = dict(enemy, hp=enemy['maxhp'], sleep=0)
                p0 = dict(player, hp=player['maxhp'], sleep=0)
                s = SV.MatchupSolver(e0, p0, MT, buckets=BUCKETS,
                                     model_accuracy=MODEL_ACC,
                                     max_states=MAX_STATES, team_mode=True)
                if s.truncated:
                    self.cache[key] = None
                else:
                    s.solve()
                    self.cache[key] = s
            except Exception:
                self.cache[key] = None
        s = self.cache[key]
        if s is None:
            self.missed += 1
            return None
        st = (enemy['hp'], player['hp'], enemy.get('sleep', 0),
              player.get('sleep', 0))
        if st not in s.index:
            self.missed += 1
            return None
        self.solved += 1
        x, _ = s.policy(st)
        return int(np.argmax(x))


class TracingTeacher:
    """The recording MCTS brain, with its own decisions put on trial.

    `sweep` evaluates extra budgets at the same decision points. Running one
    trace per budget would compare them on different trajectories - each budget
    plays differently, so by turn five they are in different battles - and the
    reference search would be paid for again every time. Evaluating them all at
    one state answers the question that actually matters: holding the position
    fixed, how much of the disagreement is budget?
    """

    def __init__(self, iters, deep_iters, seed, oracle=None, verbose=True,
                 sweep=(), prune_arm=False, adaptive=None, rm_arm=False):
        self.mcts = MC.MCTSBrain(iterations=iters, rollout_brain=FE.StatusBrain(),
                                 allow_switch=True, seed=seed,
                                 state_keyed=True, reuse_tree=True)
        self.deep = MC.MCTSBrain(iterations=deep_iters,
                                 rollout_brain=FE.StatusBrain(),
                                 allow_switch=True, seed=seed ^ 0xD,
                                 state_keyed=True, reuse_tree=True)
        self.sweep = [(b, MC.MCTSBrain(iterations=b,
                                       rollout_brain=FE.StatusBrain(),
                                       allow_switch=True, seed=seed ^ (b * 7919),
                                       state_keyed=True, reuse_tree=True))
                      for b in sweep]
        # The pruned arm is judged at the same positions as the baseline and
        # against the same *unpruned* reference. Playing with it would move the
        # trajectory, and then the two arms would be answering questions about
        # different battles. Leaving the reference unpruned means a reference
        # that picks a dead action counts against pruning, which is the
        # conservative direction.
        self.pruned = (MC.MCTSBrain(iterations=iters,
                                    rollout_brain=FE.StatusBrain(),
                                    allow_switch=True, seed=seed ^ 0x9E37,
                                    state_keyed=True, reuse_tree=True,
                                    prune=True)
                       if prune_arm else None)
        # the adaptive teacher, judged at the same positions as the baseline
        self.adaptive = (MC.AdaptiveBrain(probe=adaptive[0], deep=adaptive[1],
                                          contested=adaptive[2],
                                          rollout_brain=FE.StatusBrain(),
                                          allow_switch=True,
                                          seed=seed ^ 0xAD)
                         if adaptive else None)
        self.rm = (MC.MCTSBrain(iterations=iters, rollout_brain=FE.StatusBrain(),
                                allow_switch=True, seed=seed ^ 0x12D,
                                state_keyed=True, reuse_tree=True,
                                regret_matching=True)
                   if rm_arm else None)
        self.oracle = oracle
        self.verbose = verbose
        self.turn = 0
        self.rows = []

    def choose(self, side, other, rng):
        acts = BT.legal_actions(side, True)
        if len(acts) == 1:
            return acts[0]
        # one search, both readings off the same tree. visit_policy and
        # action_values each call search() again, which would either double the
        # budget or add to a reused tree - so neither is used here.
        rootnode, root = self.mcts.search(side, other)
        tot = sum(rootnode.ne) or 1
        share = [c / tot for c in rootnode.ne]
        vals = list(share)
        bi = max(range(len(root)), key=lambda i: rootnode.ne[i])
        pick = root[bi]
        conf = share[bi]

        # The value margin, over actions the search looked at enough for their
        # mean to mean anything. Visit share answers "where did UCB spend its
        # budget"; this answers "how much better is the best action than the
        # next one". They are not the same question, and only the second one is
        # what a confidence filter is supposed to be asking.
        MINV = max(2, int(0.05 * tot))
        seen = [i for i in range(len(root)) if rootnode.ne[i] >= MINV]
        q = {i: rootnode.we[i] / rootnode.ne[i] for i in seen}
        if len(q) >= 2:
            order = sorted(q, key=lambda i: -q[i])
            margin = q[order[0]] - q[order[1]]
            q_best_is_visit_best = order[0] == bi
            # How the enemy stands here, and whether the choice changes
            # anything. A position where every action leads to the same place
            # is not a hard decision the label captures - it is a decision that
            # does not exist, and a battle outcome pinned to it is noise.
            vbest = q[order[0]]
            vspread = q[order[0]] - q[order[-1]]
            decided = abs(vbest)
        else:
            margin, q_best_is_visit_best = None, None
            vbest = vspread = decided = None

        want = self.deep.choose(side, other, random.Random(self.turn))
        deep_ok = act_name(side, want) == act_name(side, pick)

        # The solver models a fixed 1v1 matchup and has no notion of
        # switching, so it can only judge decisions where switching is not on
        # the table. Scoring a switch against it would count "the solver has no
        # such action" as the teacher being wrong.
        exact = None
        if (self.oracle is not None
                and not any(isinstance(a, tuple) for a in acts)):
            e = self.oracle.best(side.cur, other.cur)
            if e is not None:
                exact = (isinstance(pick, int) and pick == e)

        # every extra budget judged on this same position, against the same
        # reference, so the only thing varying is the number of iterations
        by_budget = {}
        for b, brain in self.sweep:
            bv, broot = brain.visit_policy(side, other)
            bt = sum(bv) or 1.0
            bbi = max(range(len(broot)), key=lambda i: bv[i])
            by_budget[b] = (act_name(side, broot[bbi]) == act_name(side, want),
                            bv[bbi] / bt)

        pruned = None
        if self.pruned is not None:
            pr, proot = self.pruned.search(side, other)
            ptot = sum(pr.ne) or 1
            pbi = max(range(len(proot)), key=lambda i: pr.ne[i])
            pruned = (act_name(side, proot[pbi]) == act_name(side, want),
                      pr.ne[pbi] / ptot, len(proot), len(acts))

        adapt = None
        if self.adaptive is not None:
            before = self.adaptive.iterations_spent
            av, aroot = self.adaptive.visit_policy(side, other)
            abi = max(range(len(aroot)), key=lambda i: av[i])
            atot = sum(av) or 1.0
            adapt = (act_name(side, aroot[abi]) == act_name(side, want),
                     av[abi] / atot,
                     self.adaptive.iterations_spent - before)

        rmres = None
        if self.rm is not None:
            rv, rroot = self.rm.visit_policy(side, other)
            rbi = max(range(len(rroot)), key=lambda i: rv[i])
            rtot = sum(rv) or 1.0
            rmres = (act_name(side, rroot[rbi]) == act_name(side, want),
                     rv[rbi] / rtot)

        bad = flags(side, other, pick)
        self.rows.append(dict(conf=conf, deep_ok=deep_ok, exact=exact,
                              bad=bad, nact=len(acts), budget=by_budget,
                              margin=margin, qtop=q_best_is_visit_best,
                              pruned=pruned, vbest=vbest, vspread=vspread,
                              decided=decided, adapt=adapt, rm=rmres,
                              is_switch=not isinstance(pick, int)))
        self.turn += 1
        if self.verbose:
            me, foe = side.cur, other.cur
            print(f'  turn {self.turn:>2}  {me["name"]:<10}'
                  f'{me["hp"]:>4}/{me["maxhp"]:<4} vs {foe["name"]:<10}'
                  f'{foe["hp"]:>4}/{foe["maxhp"]:<4}   ({len(acts)} actions)')
            order = sorted(range(len(root)), key=lambda i: -vals[i])[:4]
            spread = '  '.join(f'{act_name(side, root[i])} {100*share[i]:.0f}%'
                               for i in order)
            print(f'      visits: {spread}')
            notes = []
            if not deep_ok:
                notes.append(f'deep search wanted {act_name(side, want)}')
            if exact is False:
                notes.append('disagrees with exact Nash')
            notes += bad
            tail = ('   <-- ' + '; '.join(notes)) if notes else ''
            print(f'      picks {act_name(side, pick)} '
                  f'at {100*conf:.0f}% confidence{tail}')
        return pick


def summarise(rows, oracle, label='', iters_flat=0):
    n = len(rows)
    if not n:
        print('no multi-action decisions recorded')
        return {}
    deep = sum(r['deep_ok'] for r in rows)
    ex = [r['exact'] for r in rows if r['exact'] is not None]
    weak = sum(r['conf'] < 0.60 for r in rows)
    sw = sum(r['is_switch'] for r in rows)
    bad = collections.Counter(b for r in rows for b in r['bad'])
    print(f'\n{label}{n} decisions with more than one option')
    print(f'  mean confidence in the chosen action: '
          f'{100*sum(r["conf"] for r in rows)/n:.1f}%')
    print(f'  below the 0.60 label filter: {weak:,} ({100*weak/n:.1f}%)')
    print(f'  chose a switch: {sw:,} ({100*sw/n:.1f}%)')
    print(f'  agrees with the deep search: {100*deep/n:.1f}%')
    if ex:
        print(f'  agrees with exact Nash: {100*sum(ex)/len(ex):.1f}% '
              f'(on {len(ex):,} decisions it could be solved for)')
    elif oracle is None:
        print('  exact Nash: not run (pass without --no-exact to enable)')
    else:
        print('  exact Nash: the solver was asked but could not resolve any '
              'decision in this sample')
    if oracle is not None:
        print(f'  solver coverage: {oracle.solved:,} solved, '
              f'{oracle.missed:,} unavailable')
    # Which confidence measure actually identifies a correct label? Bucket the
    # decisions by each and compare agreement with the reference inside the
    # buckets. A measure that does not separate is not a filter, it is a tax.
    def buckets(key, edges, label):
        have = [r for r in rows if r.get(key) is not None]
        if not have:
            return
        print(f'\n  agreement with the reference, bucketed by {label}:')
        print(f'    {"bucket":<18}{"rows":>7}{"share":>8}{"agrees":>9}')
        for lo, hi in zip(edges, edges[1:] + [None]):
            sel = [r for r in have
                   if r[key] >= lo and (hi is None or r[key] < hi)]
            if not sel:
                continue
            name = f'{lo:.2f} - {hi:.2f}' if hi is not None else f'>= {lo:.2f}'
            ok = sum(r['deep_ok'] for r in sel) / len(sel)
            print(f'    {name:<18}{len(sel):>7}{100*len(sel)/len(have):>7.1f}%'
                  f'{100*ok:>8.1f}%')

    buckets('conf', [0.0, 0.3, 0.45, 0.6, 0.75], 'visit share (the current filter)')
    buckets('margin', [0.0, 0.02, 0.05, 0.10, 0.20], 'value margin')
    buckets('vspread', [0.0, 0.05, 0.15, 0.30, 0.60],
            'value spread (does the choice change anything)')
    buckets('decided', [0.0, 0.25, 0.50, 0.75, 0.90],
            'how decided the position already is')

    # The question this is really for: inside the battles the enemy lost, are
    # the decisions taken from a live position worth more than the ones taken
    # from a position that was already gone? If so, "drop the losses" is the
    # wrong filter and "drop the hopeless positions" is the right one.
    signed = [-1.01, -0.75, -0.40, 0.0, 0.40, 0.75]
    for won, name in ((0, 'battles the enemy LOST'), (1, 'battles the enemy WON')):
        sel = [r for r in rows if r.get('won') == won and r.get('vbest') is not None]
        if not sel:
            continue
        print(f'\n  {name}: {len(sel):,} decisions, '
              f'agreement by how the position stood')
        print(f'    {"enemy value":<18}{"rows":>7}{"share":>8}{"agrees":>9}')
        for lo, hi in zip(signed, signed[1:] + [None]):
            b = [r for r in sel
                 if r['vbest'] >= lo and (hi is None or r['vbest'] < hi)]
            if not b:
                continue
            nm = f'{lo:+.2f} to {hi:+.2f}' if hi is not None else f'>= {lo:+.2f}'
            ok = sum(r['deep_ok'] for r in b) / len(b)
            print(f'    {nm:<18}{len(b):>7}{100*len(b)/len(sel):>7.1f}%'
                  f'{100*ok:>8.1f}%')
    qt = [r for r in rows if r.get('qtop') is not None]
    if qt:
        agree = sum(r['qtop'] for r in qt) / len(qt)
        print(f'\n  the most-visited action was also the highest-value one in '
              f'{100*agree:.1f}% of {len(qt):,} decisions')

    rm = [r['rm'] for r in rows if r.get('rm') is not None]
    if rm:
        base_ok = sum(r['deep_ok'] for r in rows) / len(rows)
        base_cf = sum(r['conf'] for r in rows) / len(rows)
        print('\n  same positions, same reference, regret matching instead of '
              'decoupled UCB1:')
        print(f'    {"":<20}{"agrees":>9}{"mean conf":>12}')
        print(f'    {"UCB1 (current)":<20}{100*base_ok:>8.1f}%'
              f'{100*base_cf:>11.1f}%')
        print(f'    {"regret matching":<20}'
              f'{100*sum(a for a, _ in rm)/len(rm):>8.1f}%'
              f'{100*sum(c for _, c in rm)/len(rm):>11.1f}%')

    ad = [r for r in rows if r.get('adapt') is not None]
    if ad:
        base_ok = sum(r['deep_ok'] for r in rows) / len(rows)
        ok = sum(r['adapt'][0] for r in ad) / len(ad)
        cf = sum(r['adapt'][1] for r in ad) / len(ad)
        keep = sum(r['adapt'][1] >= 0.60 for r in ad) / len(ad)
        spend = sum(r['adapt'][2] for r in ad) / len(ad)
        bcf = sum(r['conf'] for r in rows) / len(rows)
        bkeep = sum(r['conf'] >= 0.60 for r in rows) / len(rows)
        print('\n  same positions, same reference, adaptive budget:')
        print(f'    {"":<16}{"agrees":>9}{"mean conf":>12}{"above 0.60":>12}'
              f'{"iters/decision":>17}')
        print(f'    {"flat baseline":<16}{100*base_ok:>8.1f}%{100*bcf:>11.1f}%'
              f'{100*bkeep:>11.1f}%{iters_flat:>17.0f}')
        print(f'    {"adaptive":<16}{100*ok:>8.1f}%{100*cf:>11.1f}%'
              f'{100*keep:>11.1f}%{spend:>17.0f}')
        # the whole claim is that it helps where the flat budget fails, so the
        # contested band is reported separately rather than folded into a mean
        mid = [r for r in ad if r.get('vbest') is not None
               and abs(r['vbest']) < 0.40]
        if mid:
            bm = sum(r['deep_ok'] for r in mid) / len(mid)
            am = sum(r['adapt'][0] for r in mid) / len(mid)
            print(f'    contested band (|value| < 0.40), {len(mid)} decisions:'
                  f'  flat {100*bm:.1f}%  ->  adaptive {100*am:.1f}%')

    pr = [r['pruned'] for r in rows if r.get('pruned') is not None]
    if pr:
        base_ok = sum(r['deep_ok'] for r in rows) / len(rows)
        base_cf = sum(r['conf'] for r in rows) / len(rows)
        base_keep = sum(r['conf'] >= 0.60 for r in rows) / len(rows)
        ok = sum(a for a, _, _, _ in pr) / len(pr)
        cf = sum(c for _, c, _, _ in pr) / len(pr)
        keep = sum(c >= 0.60 for _, c, _, _ in pr) / len(pr)
        cut = sum(na for _, _, na, _ in pr) / len(pr)
        full = sum(nl for _, _, _, nl in pr) / len(pr)
        print('\n  same positions, same reference, with dead actions pruned:')
        print(f'    {"":<16}{"agrees":>9}{"mean conf":>12}{"above 0.60":>12}'
              f'{"actions":>10}')
        print(f'    {"baseline":<16}{100*base_ok:>8.1f}%{100*base_cf:>11.1f}%'
              f'{100*base_keep:>11.1f}%{full:>10.2f}')
        print(f'    {"pruned":<16}{100*ok:>8.1f}%{100*cf:>11.1f}%'
              f'{100*keep:>11.1f}%{cut:>10.2f}')

    budgets = sorted({b for r in rows for b in r.get('budget', {})})
    if budgets:
        print('\n  holding the position fixed, agreement with the reference:')
        print(f'    {"iterations":<14}{"agrees":>9}{"mean conf":>12}'
              f'{"above 0.60":>12}')
        for b in budgets:
            hit = [r['budget'][b] for r in rows if b in r.get('budget', {})]
            ok = sum(a for a, _ in hit) / len(hit)
            cf = sum(c for _, c in hit) / len(hit)
            keep = sum(c >= 0.60 for _, c in hit) / len(hit)
            print(f'    {b:<14}{100*ok:>8.1f}%{100*cf:>11.1f}%{100*keep:>11.1f}%')
    if bad:
        print('  self-evident errors:')
        for k, v in bad.most_common():
            print(f'    {k:<34}{v:>6}  ({100*v/n:.1f}% of decisions)')
    else:
        print('  self-evident errors: none')
    return dict(n=n, deep=deep / n, weak=weak / n,
                exact=(sum(ex) / len(ex)) if ex else None)


def _trace_one(args):
    """One traced battle. The deep reference dominates cost, so this is the
    unit of parallelism - it depends on nothing but the two teams."""
    (pteam, eteam, boss, reps, sd, idx), iters, deep, use_exact, verbose, n, sweep, prune_arm, adaptive, rm_arm = args
    oracle = SolverOracle() if use_exact else None
    tt = TracingTeacher(iters, deep, sd + idx, oracle, verbose, sweep, prune_arm,
                        adaptive, rm_arm)
    ptm = [dict(m, stages=dict(m.get('stages', {})),
                moves=list(m['moves'])) for m in pteam]
    etm = [dict(m, stages=dict(m.get('stages', {})),
                moves=list(m['moves'])) for m in eteam]
    if verbose:
        print(f'battle {n}: enemy {[m["name"] for m in etm]}')
        print(f'        vs {[m["name"] for m in ptm]}')
    t0 = time.time()
    r = BT.run_battle(tt, FE.SwitchBrain(), etm, ptm, seed=sd * 977 + idx)
    # the outcome is only known at the end, so the rows it produced are tagged
    # retrospectively - the same trick nn_playthrough uses for prov
    for row in tt.rows:
        row['won'] = int(r['enemy_won'])
    if verbose:
        print(f'  -> {"enemy won" if r["enemy_won"] else "enemy lost"} '
              f'in {r["turns"]} turns\n')
    solved = oracle.solved if oracle else 0
    missed = oracle.missed if oracle else 0
    return tt.rows, solved, missed, n, time.time() - t0


def trace(upto, battles, iters, deep_iters, starter, verbose, wild, team_size,
          use_exact, procs=1, sweep=(), prune_arm=False, adaptive=None,
          rm_arm=False):
    plan = []
    NP.play(upto, starter, 1000, iters, [], [], [], catch=True,
            team_size=team_size, player_brain='switch', wild_battles=wild,
            boss_repeat=1, rotate=True, roster='diverse', spread=True,
            plan=plan)
    # spread the sample across the walk instead of taking a tail, or every
    # conclusion is about one gym's worth of Pokemon
    step = max(1, len(plan) // battles) if battles else 1
    picked = plan[::step][:battles] if battles else plan
    print(f'{len(plan)} fights walked to {upto or "the Elite Four"}; '
          f'tracing the last {len(picked)} at {iters} iterations '
          f'(reference {deep_iters}'
          + (f', sweeping {list(sweep)}' if sweep else '') + ')\n', flush=True)

    jobs = [(spec, iters, deep_iters, use_exact, verbose, n, tuple(sweep),
             prune_arm, adaptive, rm_arm)
            for n, spec in enumerate(picked, 1)]
    rows, solved, missed = [], 0, 0
    t0 = time.time()
    if procs > 1 and not verbose:
        with Pool(min(procs, len(jobs))) as pool:
            for i, (rs, sv, ms, n, secs) in enumerate(
                    pool.imap_unordered(_trace_one, jobs), 1):
                rows += rs; solved += sv; missed += ms
                el = time.time() - t0
                print(f'  battle {n:>3} done ({len(rs)} decisions, {secs:.0f}s)'
                      f'  [{i}/{len(jobs)}, {el:.0f}s elapsed, '
                      f'eta {el/i*(len(jobs)-i):.0f}s]', flush=True)
    else:
        for job in jobs:
            rs, sv, ms, n, secs = _trace_one(job)
            rows += rs; solved += sv; missed += ms
            if not verbose:
                print(f'  battle {n:>3} done ({len(rs)} decisions, {secs:.0f}s)',
                      flush=True)

    class _Counts:
        pass
    o = _Counts()
    o.solved, o.missed = solved, missed
    return summarise(rows, o if use_exact else None, iters_flat=iters)


def _adaptive(spec):
    """'probe,deep,threshold' -> (int, int, float). Iteration counts are counts."""
    if not spec:
        return None
    p, d, t = spec.split(',')
    return int(p), int(d), float(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--upto', default='CERULEAN_CITY')
    ap.add_argument('--battles', type=int, default=2)
    ap.add_argument('--iters', type=int, default=200,
                    help='the budget the dataset was generated at')
    ap.add_argument('--deep', type=int, default=0,
                    help='absolute iteration count for the reference search; '
                         '0 means iters * 20')
    ap.add_argument('--sweep', default='',
                    help='comma-separated budgets to judge at the same '
                         'positions, e.g. 200,400,800,1600')
    ap.add_argument('--starter', default='CHARMANDER')
    ap.add_argument('--wild', type=int, default=7)
    ap.add_argument('--team-size', type=int, default=6)
    ap.add_argument('--no-exact', action='store_true',
                    help='skip the Nash solver; it dominates runtime')
    ap.add_argument('--procs', type=int, default=cpu_count() or 1,
                    help='traced battles run in parallel; the deep reference '
                         'search is the whole cost and it is per battle')
    ap.add_argument('--prune', action='store_true',
                    help='judge a dead-action-pruned search at the same '
                         'positions, against the same unpruned reference')
    ap.add_argument('--adaptive', default='',
                    help='probe,deep,threshold - judge an adaptive-budget '
                         'teacher at the same positions, e.g. 100,1200,0.40')
    ap.add_argument('--rm', action='store_true',
                    help='judge regret matching against decoupled UCB1 at the '
                         'same positions')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()
    sweep = [int(x) for x in a.sweep.split(',') if x.strip()]
    trace(a.upto, a.battles, a.iters, a.deep or a.iters * 20, a.starter,
          not a.quiet, a.wild, a.team_size, not a.no_exact, a.procs, sweep,
          a.prune,
          _adaptive(a.adaptive), a.rm)


if __name__ == '__main__':
    main()
