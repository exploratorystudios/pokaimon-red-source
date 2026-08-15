# Trainer AI — improvement notes

Working notes for the enemy trainer AI in `engine/battle/trainer_ai.asm`.
Everything here was measured, not guessed; the numbers cite the harness that
produced them. Deferred until after the neural-network work.

---

## 1. Already shipped (in `pokered.gbc`)

| change | where |
|---|---|
| Dual-type effectiveness (was: first matching table entry only) | `AIGetTypeEffectiveness`, `core.asm` |
| Sabrina's Alakazam Recover lock — a move counted as a better alternative to itself | `AIMoveChoiceModification3` |
| Lorelei's Dewgong Rest bug — Rest is Psychic-type/0-power, so it scored super-effective | `AIMoveChoiceModification3` |
| Immunity moves heavily discouraged | `AIMoveChoiceModification3` |
| Redundant-move suppression (Reflect/Light Screen/Mist/Focus Energy/Leech Seed already active) | `AICheckIfEffectRedundant` |
| Redundant healing at high HP discouraged | `AIMoveChoiceModification1` |
| **Hard mode**: real damage prediction, commits to the strongest move, big bonus for a KO | `AIMoveChoiceModification4` + `AIPredictMoveDamage` |
| KO test uses **minimum-roll** damage, not accuracy-weighted (a 100-dmg move at 70% acc read as 70 and never registered as lethal) | `AIMoveChoiceModification4` |
| Situational healing — heal when hurt and no KO available; **Rest excluded** | `AIFindWorthwhileHeal` |

Hard mode is assigned to boss classes in `data/trainers/move_choices.asm`
(gym leaders, Elite Four, rivals, Giovanni, Oak, Cooltrainers, Channelers).
Add `4` to every row there to make it universal.

**Measured value of all the above:** enemy win rate 3–10% → 23–37% in 3v3.

---

## 2. Pending improvements, ranked by measured value

### 2.1 Status awareness — **by far the biggest win available**

**Measured: 37% → 73% enemy win rate** (3v3, vs a status-aware player;
77% vs a greedy player). Roughly double. This dwarfs every other change.

The AI currently *never deliberately uses a status move*: layer 4 scores every
non-damaging move as zero damage, so sleep and paralysis are invisible to it.
It only lands status incidentally, as side effects of moves it picked for damage.

**The heuristic that produced the result** (`StatusBrain` in
`tools/ai_status_eval.py`) — deliberately simple, and it beat everything:

> If the target has **no status**, we carry a **primary** sleep or paralysis
> move with a **≥50% landing chance**, the target is above **~45% HP**, and
> **no move KOs this turn** — use the status move. Otherwise hit hardest.

Implementation sketch (new layer, or extend layer 4 before the damage bonus):

- read `wBattleMonStatus`; bail if non-zero (nothing lands on a statused target)
- walk the moveset for `SLEEP_EFFECT` / `PARALYZE_EFFECT` (primary only —
  side-effect variants are 10–30% and not worth a turn)
- check the landing rules in §4 below (they are not optional; Thunder Wave on a
  Ground-type is a wasted turn)
- require accuracy ≥ ~128 (50%)
- skip if `wBattleMonHP` is below ~45% of `wBattleMonMaxHP`
- skip if layer 4 already found a KO
- encourage the status move by ~4

Constants already parsed in `tools/gen1_status.py`: `SLEEP_EFFECT = 32`,
`PARALYZE_EFFECT = 67`, `POISON_EFFECT = 66`.

### 2.2 Rebalance the evaluation teams (measurement, not AI)

`enemy mons left` saturates near 0.00 in most rows — the enemy team loses on
attrition regardless of skill, so that column cannot resolve differences. Fix
before attributing gains to any new mechanic, or we will be blind to exactly the
class of difference the metric rewrite just fixed.

### 2.3 Mechanics now modelled — and measured

`tools/gen1_battle.py` is a full simulator (damage, status, stat stages,
switching). `tools/ai_full_eval.py` layers one capability per brain so each
mechanic's marginal value is isolated. 60 battles per row:

| enemy brain | vs damage-only player | vs full-capability player |
|---|---|---|
| damage only | 5% | 63% |
| + status | **40%** (+35) | **73%** (+10) |
| + stat stages | 40% (+0) | 58% (−15) |
| + switching | 48% (+8) | 15% (−43) |

**Only status robustly pays.** Stat stages are neutral; switching is mildly
positive against a weak opponent and catastrophic against a strong one — a
gen-1 switch costs the whole turn and the incoming mon takes a free hit, so
unless the matchup gain is large it is pure tempo loss.

Two limits on what this proves:

- these are **hand-written heuristics, not optimal play**. It bounds the value
  of simple rules, not of the mechanics. When setup or a retreat pays depends on
  speed, bulk, bench and incoming damage together — exactly the kind of
  interacting boundary a threshold gets wrong and a learned policy might not.
- the "full-capability player" runs the *same* switch/stage rules, so it
  handicaps itself and inflates every enemy win rate in that column. Compare
  within a column, never across.

**Implication for the network:** train it on status decisions first, where the
value is proven. Stat stages and switching are where a learned policy could
plausibly beat a rule — but the measurement says do not assume they are worth
anything until a better policy demonstrates it.

### 2.35 MCTS teacher (`tools/gen1_mcts.py`)

Open-loop **decoupled** MCTS over `gen1_battle.py`. Decoupled because moves are
simultaneous (vanilla UCT assumes alternation and is exploitable here);
open-loop because damage rolls, accuracy, status landing and sleep duration make
explicit chance nodes explode, so outcomes are resampled every visit and the
statistics average over chance naturally.

**It stalled on the first attempt** — 41.6 turns/battle vs ~9 for the
heuristics — for the third time in this project. Leaf value was
`own HP - their HP`, so healing raised the score without progress. Fixed by
scoring **progress** (`damage dealt - 0.5 * damage taken`) and by discounting
**wins but not losses**: discounting both makes a delayed loss better than an
immediate one, which is an incentive to stall.

Results (40 seeds, vs the status player), with move-usage instrumentation —
which is what made the behaviour legible, not the win rate:

| brain | win% | what it does |
|---|---|---|
| damage only | 5% | never picks Lovely Kiss at all |
| + status | 60% | Lovely Kiss 23% |
| + switching | 32% | **Switch 17%** — the rule bleeds 28 points |
| MCTS-800 | 62% | Lovely Kiss 20%, **Switch only 5%** |

MCTS **rediscovers the status policy without being told**, and — with switching
fully available — calibrates it down to 5%, learning the thing the hand-written
threshold got wrong. It scales with compute (200 iters 48% -> 800 iters 62%).

62% vs 60% is inside noise at 40 seeds. The credible signals are the switching
calibration and the iteration scaling.

**Always instrument move usage when comparing brains.** Win rate says which is
better; the histogram says why, and it is what revealed that the damage AI is
blind to sleep rather than merely undervaluing it.

### 2.4 Still unmodelled

- **stat stages** — Growl, Screech, Amnesia, Swords Dance. Expected to matter
  because they change the damage numbers themselves, so they touch every later
  decision rather than a slice of them.
- **switching** — the AI barely switches in gen 1; the player does.
- Both explode the state space (~10⁴–10⁵×) and **kill exact solving**. That is
  the point where MCTS becomes the right tool (see §5).

---

## 3. Measurement toolchain (`tools/`, needs `.venv`)

    ./.venv/bin/python tools/<script>.py     # numpy, scipy, pyboy

| script | what it does |
|---|---|
| `gen1_damage.py` | host-side damage oracle, faithful to the ROM |
| `gen1_damage_difftest.py` | **differential test vs the real ROM** — 1199/1199 match |
| `gen1_status.py` | status conditions, read from the ROM |
| `gen1_search.py` | maximin search (superseded by the solver) |
| `gen1_solver.py` | **exact Nash solver** over the reachable state graph |
| `mine_disagreements.py` | states where search and greedy disagree, + training features |
| `ai_test_suite.py` | 6-scenario move-selection A/B against the original ROM |
| `ai_battle_eval.py` | 3v3 battles scored on **win rate** |
| `ai_status_eval.py` | 3v3 with status conditions live |
| `ai_ceiling_eval.py` | optimal play vs the ROM AIs |
| `ai_player_models.py` | greedy / Nash / human-like player models |
| `nn_sleep_probe.py` | what a brain does with the free turns while the player sleeps |
| `nn_ko_audit.py` | **in-battle** check that a kill is never passed up for a non-damaging move |
| `nn_sleep_setup_probe.py` | sleep-window setup, on Pokemon that carry both |
| `nn_pool_check.py` | **fails if POOL uses a move the simulator does not model** |
| `rom_trainers.py` | rebuilds all 391 real trainer parties from the game data |
| `gen1_effects.py` | the 23 move mechanics beyond damage/status/stages |
| `gen1_effects_test.py` | **one test per mechanic** — a silent mis-resolve is the failure that matters |
| `nn_trainer_pipeline.py` | MCTS data + evaluation over the real roster |
| `nn_switch_coverage.py` | what the 2-slot rolling window cannot express |
| `rom_progression.py` | where every trainer stands and in what order |
| `rom_player.py` | a player who levels, evolves and rotates a team |
| `nn_playthrough.py` | walks the game in order, recording enemy decisions |
| `nn_playthrough_eval.py` | **cost imposed on a real player** — the right metric for progression data |
| `nn_sleep_ablation.py` | graded vs binary sleep feature, same states and labels |
| `nn_status_difftest.py` | **ROM `AIPolicyStatusBits` vs the Python feature** |
| `integrate_model.py` | export, build, both difftests, IPS — aborts instead of shipping a mismatch |

The ROM AI is driven **inside the real ROM** under PyBoy: boot, write wram,
point PC at `AIEnemyTrainerChooseMoves`, read back `wBuffer`. Not a
reimplementation.

---

## 4. Gen-1 mechanics worth not re-deriving

- **Damage roll**: ×R/255, R uniform on [217,255] — only when damage ≥ 2.
  Fixed-damage moves never reach `RandomizeDamage`.
- **Accuracy**: hit if `random < accuracy` on a byte, so 255 acc still misses 1/256.
- **Fixed damage**: Seismic Toss/Night Shade have **1 base power**;
  `CalculateDamage` returns ~2 and the real value is applied later by the move
  effect handler. Use `ai_damage_estimate()`, not the raw chain.
- **`CalculateDamage` jumps into move-effect code for OHKO moves** — never call
  it speculatively on them.
- **Fire does not resist Ice in gen 1** (that arrived in gen 2).
- **Status landing rules**: nothing lands on an already-statused target;
  secondary effects fail when the move's type matches a target type (Body Slam
  can't paralyze a Normal-type); Thunder Wave fails on Ground-types;
  Poison-types can't be poisoned.
- Sleep = 1–7 turns; paralysis = 25% turn loss + ¼ Speed; burn = ½ Attack +
  1/16 chip; poison = 1/16 chip.
- `wTypeEffectiveness` and `wMoveType` are **the same byte**.

---

## 5. Budget for the neural network

- **Free ROM**: 161 KB across 44 banks; largest contiguous blocks 15.5 KB
  (bank 42) and 14.8 KB (bank 44). MBC3 addresses 2 MB; the ROM is at 1 MB.
- **Free WRAM0: 30 bytes.** Adding a variable shifts every later address and
  breaks the Python harnesses, which hardcode them. Use `wBuffer`'s tail
  (30 bytes, ~12 used) — see `AI_MIN_ROLL_DAMAGE`.
- **CPU**: one full damage evaluation costs **41,146 cycles** (~0.6 frames);
  `CalculateDamage` is 89% of it. Move selection runs once per turn and 1–4
  frames of latency is invisible behind battle animation.
- **A 64→32→8 int8 MLP** is ~2,300 MACs ≈ under 2 frames, ~2.3 KB of weights.
  Comfortable. Compute is not the constraint.
- **Exact solving** is viable while state counts stay ≤ ~10⁵ per matchup
  (typical: 1k–40k). Healing inflates it — state count approaches
  `emax × pmax` once a heal move is present.

### Feature design — plan for stat stages and switching now

The input vector is currently **29 features**: 6 per move (expected damage as a
fraction of remaining HP and of the full bar, certain-KO flag, likely-KO flag,
accuracy, is-heal) plus 5 global (both HP fractions, speed order, both sleep
counters). See `tools/nn_dataset.py:features()`.

**Changing the vector length forces a full retrain**, so leave room now:

- **stat stages** — at minimum both sides' Attack/Defence/Special/Speed stages
  normalised to [-1,1] (8 features). These change the damage numbers themselves,
  so they affect every later decision rather than a slice of them, and a net
  that cannot see them will mispredict after a single Growl.
- **switching** — needs team-level context the current per-matchup framing does
  not have: how many Pokemon remain each side, and the best matchup available on
  the bench. Realistically ~6 more features, plus a policy head over
  "switch to slot N" rather than only the 4 move slots. That is a structural
  change to the output, not just the input.
- **status** — 5 more per side (asleep, paralysed, burned, poisoned, frozen)
  once the teacher can model them.

Ordering consequence: the output head should be sized for
`4 moves + N switch options` from the start if switching is ever wanted, because
retrofitting an output head is worse than retrofitting inputs.

### Distillation status — pipeline works, policy does not (yet)

Three attempts, all with the same 52->40->6 int8 model:

| teacher / target | offline vs greedy | in battle | Lovely Kiss |
|---|---|---|---|
| exact solver, value targets | worse on decisions that matter | not run | — |
| MCTS, value targets | +42.6% less value lost | 18% / 32% | 60% (teacher: 20%) |
| MCTS, value + DAgger | +31.2% | 10% / 10% | 72% |
| MCTS, **visit** targets | +39.5% | 12% / 14% | <4% |

(status heuristic: 42% / 54%; MCTS teacher: 40% / 56%)

**Offline metrics have been consistently misleading.** Every model "beat greedy"
offline; all played worse than a three-rule heuristic. Offline scoring asks
"given the teacher's states, do you rank actions well"; battle asks "given the
states *you* drive yourself into, do you play well". Always run the battle eval.

Failure modes, in order discovered:

1. **Value targets** → sleep spam. Actions the search dislikes get ~1 visit, so
   a single lucky rollout reports a high value. DAgger *amplified* this, because
   masking unvisited actions removed the corrective signal exactly where the
   policy erred.
2. **Visit targets** → sleep never used. Robust labels, but the model now
   predicts the *marginal* policy ("sleep 20% of the time") instead of the
   *conditional* one ("sleep when it lands"), collapsing to never.

Both are symptoms of the same thing: **~3,849 rows for 2,366 parameters** is
~1.6 rows/param. Not enough to learn a conditional rule.

Next, in order:
- **more data** — `expected_damage` caching gave 3.1x (6.71s -> 2.19s/battle);
  dataset generation is embarrassingly parallel and there are 8 cores, so ~20x
  total is available for ~15 lines of multiprocessing. Target 10^5 rows.
- **more capacity**, which needs activations in SRAM (see below).
- only then revisit DAgger, with visit targets so it corrects instead of amplifies.

Numba would not help training (tiny BLAS matmuls, never in the profile). It
could help rollouts, but mons are dicts of strings and would need restructuring
into flat arrays — a rewrite of the one component that is finally correct.

### MCTS tuning — what worked and what did not

Four attempts on top of the working DUCT teacher (40 battles each):

| change | vs damage | vs status | verdict |
|---|---|---|---|
| DUCT-300 (baseline) | 42% | 52% | |
| **DUCT-1000** | **50%** | **58%** | **the only gain: +8 pts** |
| regret matching, 300 | 25% | 20% | much worse |
| regret matching, 1000 | 22% | 25% | much worse |
| exploration C=0.3 / 0.6 | 45% | 55% / 52% | no gain; C=1.2 already best |
| static eval, no rollouts, 4x iters | 10% | 5% | catastrophic |

(status heuristic: 45% / 60%)

Three lessons:

- **Regret matching is right in theory and wrong at this budget.** It converges
  to Nash asymptotically, but at <=1000 iterations its diffuse sampling is far
  noisier than UCB's concentrated sampling - and the brain then takes an argmax,
  discarding the mixing that was the whole point. If revisited it needs *both*
  a much larger budget *and* sampling from the mixed strategy at play time.
- **Rollouts are load-bearing.** Trading 12-turn rollouts for 4x the iterations
  collapses play (45% -> 5%). The static evaluator cannot rank leaves; the 87%
  of runtime spent rolling out is buying real information.
- **The search is compute-bound, not design-bound.** Iterations are the only
  lever that reliably helps, which is what makes parallelism the right spend.

### Making it faster (`tools/parallel_eval.py`)

- `expected_damage` memoisation: **3.1x** (6.71s -> 2.19s per battle), 98.9%
  cache hit rate. The hot path was 875k damage evaluations and 3.4M stage
  lookups per dataset, all from the MCTS rollout policy.
- multiprocessing across battles: **3.6x** on 8 cores, identical results.
  Below the ideal 8x because 40 battles over 8 workers is coarse and battle
  lengths vary; larger runs should approach 6x.
- Combined: **~11x** over the unoptimised code.

**Threads do not help** - this is CPU-bound pure Python and the GIL serialises
it. Processes do. Brains are passed as `(kind, kwargs)` specs so workers build
their own and nothing has to survive pickling.

**Numba** would not touch training (tiny BLAS matmuls, never in the profile). It
could accelerate rollouts, but mons are dicts keyed by strings and would need
restructuring into flat arrays - a rewrite of the one component that is finally
correct, for a workload that is now ~11x cheaper anyway.

### What finally made the network work: annotating the labels

Two fixes, in order, took the policy from unusable to parity with the
hand-written heuristic:

**1. Features that can see stat moves.** The old vector flagged only self-boosts
to Attack/Special, so Screech, Growl, Leer and Agility were indistinguishable
from a move that does nothing - 22% of the teacher's choices were unlearnable.
Fixed: 52 -> 60 features. Roughly doubled data efficiency.

**2. Removing labels that point at impossible actions** (`tools/nn_annotate.py`).
MCTS visit counts are noisy, and on near-ties the argmax often lands on a status
move aimed at an already-statused target - zero landing chance, no damage, no
stat effect, so it does nothing at all. That was **16.5% of all labels**, and it
is exactly what the policy reproduced.

| model | vs damage | vs status | Lovely Kiss usage |
|---|---|---|---|
| status heuristic | 34% | 50% | 23% |
| MCTS teacher | 49% | 62% | 23% |
| NN, raw labels | 20% | 22% | **43%** |
| **NN, annotated** | **35%** | **50%** | **24%** |

Label quality beat everything else tried - data volume (44k rows, 19/param),
capacity (a 384-unit model gained 0.3 points), loss function, DAgger, and label
type all failed to move it. Masking 16.5% of the labels moved it 15 points.

An inference-time guard against the same impossible moves adds **nothing** once
the labels are clean (35%/50% either way), which is the good outcome: the policy
learned the condition rather than needing a rule to enforce it.

`run_auto.py` now annotates automatically after every collection round.

### The sleep window: what the AI does with the free turns (2026-08-05)

Instrumented every enemy decision, split by whether the player was asleep
(`asleep_wasted` = a move with no damage, no stat effect and zero landing
chance — an action that does literally nothing). 4 matchups x 20 seeds:

| brain | win | sleep turns | wasted | hardest hit | setup |
|---|---|---|---|---|---|
| shipped `models/nn52_ko.npz` | 71% | 45.2% of turns | **31.6%** | 59.2% | 0% |
| same model, inference guard | 74% | 42.2% | 0% | 88.2% | 0% |
| status heuristic | 60% | 39.7% | 0% | 100% | 0% |
| MCTS-300 teacher | 76% | 28.4% | 16.7% | 41.6% | 0.3% |

The waste is one move: **Lovely Kiss re-cast on an already-sleeping target**,
249 times out of 789 sleep turns. Nothing lands on a statused target, so the
turn is simply thrown away. The teacher does it too, on 16.7% of its own.

**Root cause on the pipeline side:** `run_all.py` — the contract path in
`REMOTE_TRAINING.md` — never called `nn_annotate.py`, which `run_auto.py` has
called since the label-quality work. On a fresh 7,600-row collection, **19.5% of
labels point at an impossible action**, the same rate §"annotating the labels"
records. Fixed; `run_all.py` now annotates between generation and relabeling.

**Ablation on identical states and labels** (7,600 MCTS rows, 4 matchups x 30
seeds, so ±~4.5 per cell and ±~9 on a difference):

| sleep feature | labels | win | wasted |
|---|---|---|---|
| binary bit (v1) | raw | 58% | 0% |
| binary bit (v1) | annotated | **75%** | 0% |
| graded counter (v2) | raw | 64% | 0% |
| graded counter (v2) | annotated | 72% | 0% |

**Annotation is worth +17 / +8 points.** The graded sleep counter is **+6 with
raw labels and −3 with annotated: unproven at this data volume**, and it should
be re-measured at production scale (44k rows, 1000 iters) before being trusted.
It is in the tree because it is the only way the policy *could* condition on
window length; reverting is one hunk in `nn_features_lean.py` and one in
`trainer_ai.asm`.

Note this run did not reproduce the shipped model's waste from raw labels alone
(0% in every ablation cell), so "run_all skipped annotation" is consistent with
the shipped behaviour but is not proven to be its sole cause.

**Do not chase "set up during the sleep window".** Measured three ways and it
is not there:

- the MCTS teacher spends 0.3% of sleep turns on stat moves;
- giving it a rollout policy that *can* cash in a boost (`StageBrain` instead of
  `StatusBrain`) left setup at 0.3%, raised waste 16.7% → 23.3%, and cost 10
  points (73% → 63%);
- no trained policy, at any label quality, ever picked one.

Free turns are already worth their face value in damage, and a boost has to
survive long enough to be spent. "Use the window" means *hit hardest and do not
waste the turn*, which is what the annotated models do.

`nn_annotate.py --sleep-window` implements the one remaining idea — redirect the
label onto the hardest hitter when the remaining sleep counter alone pays for
the kill. It fires on 231 of 7,600 rows (3.0%) and **measured 62% against 72%**:
ten points worse. It does exactly what it claims — hardest-hit during the window
rises from 33.6% to 86.5% — and that is the problem. Off by default.

Which is the third instance of the same lesson, after `fix_dominated` and the
threat features: **masking actions that provably do nothing is worth points;
encoding an opinion about which real action is better is worth negative
points.** Note also that the good model hits hardest on only 33.6% of sleep
turns — accuracy and type coverage beat raw expected damage often enough that
"spend the window on your biggest number" is simply wrong.

**New guard:** `tools/nn_status_difftest.py` drives the real
`AIPolicyStatusBits` under PyBoy over every reachable status byte and compares
it against `nn_features_lean.status_bits`. 12/12 exact. The feature extractor
had no differential test at all; `nn_policy_difftest.py` covers only the matmul.

### First full remote run — not integrated (2026-08-05)

20,208 rows came back as `rom52_v2` with all seven graded sleep levels, so the
bundle worked. The model was **not integrated**: it is 11 points worse than what
is already in the ROM.

Scored on the held-out matchup sample `nn_benchmark` uses
(`sample_team_pairs(6, seed=2468)`, seeds 7200+), 480 battles per cell, 1 s.e. 2.3:

| model | vs damage | vs status | mean |
|---|---|---|---|
| `out/nn_model.npz` (new) | 46.0% | 50.6% | **48.3%** |
| `models/nn52_ko.npz` (shipped) | 64.8% | 53.8% | **59.3%** |

**The graded sleep feature is not the cause** — the binary variant trained on the
same new data scored 45.4%, also well below the shipped model.

How much of the gap is real? Retraining from the *same* rows with four different
train/benchmark split seeds spans **47.5% – 55.0%, a 7.5-point range**. At 20k
rows and 2,366 parameters (8.5 rows/param) model selection is largely a lottery,
so most of the 11 points is noise.

The rest is one matchup. Excluding matchup 3, the two models are 60.0% and 56.0%
- four points apart, inside the split lottery. Matchup 3 alone accounts for ~14
of the 17.7-point gap in the damage column, and it is bimodal: it is won by
Rest-stalling, and a policy either learns that or scores what a Rest-less
heuristic scores. See "Why the score stopped moving" below.

**Next step is volume, not another feature.** `more data - target 10^5 rows` has
been the top pending item for a while and this run is the evidence: 20k rows
cannot be selected on reliably. Roughly 5x the battles of this run.

Two traps found while measuring this, both worth keeping:

- **`nn_benchmark` deliberately uses a held-out matchup sample**
  (`seed=2468`, seeds 7200+), not the `seed=1234` default used elsewhere.
  `nn_sleep_ablation.py` originally scored on the default sample and reported
  the graded counter at **+17.2 points**; on the held-out sample the same two
  models are **+2.9 ± 2.3, inside noise**. Same models, same code, 14 points of
  difference from the matchup sample alone. Score on 2468/7200 or the number is
  not comparable to `results.json`.
- **Do not compare two datasets row-by-row.** `models/nn52_lean_dataset.npz` and
  `out/nn_dataset_annot.npz` agree on only 45.3% of row-wise labels, which reads
  as two different collections. They are the *same 20,206 states*: 100% match
  once row order is ignored. `pool.imap_unordered` reorders rows between runs of
  identical settings. Compare sorted row hashes.

### POOL v2 — 8 Pokemon to 19 (2026-08-06)

`POOL_VERSION = 2`, owned by `nn_contract.py` and recorded in every dataset.
`nn_benchmark` warns when data predates it. **Scores are not comparable across
pool versions**: `sample_team_pairs` draws the benchmark matchups from POOL, so
widening it moves the yardstick as well as the training set.

What v1 could not express, and now can:

| | v1 | v2 |
|---|---|---|
| sleep | 2 | 6 |
| paralysis | 1 | 4 |
| poison | 0 | 1 |
| setup | 5 | 11 |
| heal (Recover) | 0 | 2 |
| Rest | 1 | 4 |
| **sleep + setup on one moveset** | **0** | **2** |
| **sleep + healing** | **0** | **1** |
| **setup + healing** | **0** | **2** |
| team combinations per side | 56 | **969** |

Parasect carries Spore, which never misses, against Lovely Kiss at 75% and
Hypnosis at 60% — the landing-chance feature was otherwise nearly constant, so
nothing separated "sleep is worth a turn" from "*this* sleep move is worth a
turn".

**Three moves were removed as unfaithful, not for balance.** `gen1_battle.py`
has no recoil code at all, so `TAKE_DOWN` was free damage and the teacher
over-valued it; a 2-5 hit move resolves as a single hit, so `DOUBLESLAP` was
under-valued; `CLAMP` is Wrap-style trapping, which is not modelled at all. All
three were in the v1 pool, and `TAKE_DOWN`/`CLAMP`/`DOUBLESLAP` were also in
`ai_full_eval.ENEMY_TEAM`, which `sample_team_pairs` returns as matchup 0 — so
they were in every benchmark ever run. `tools/nn_pool_check.py` now fails on any
unmodelled effect, and the current pool is clean.

### The MCTS action-list bug, and the ceiling it was hiding (2026-08-06)

**The bug.** In the tree descent, `search` guarded a cached node against a
mid-search faint by comparing *lengths*:

```python
if len(node.eacts) != len(BT.legal_actions(E, self.allow_switch)):
```

Lengths are not identity. A four-move Pokemon with no bench gives `[0,1,2,3]`;
a two-move one with two live benchmates gives
`[0,1,('switch',1),('switch',2)]` — same length, different meaning. The guard
passed and `node.eacts[2]` became **move index 2 on a Rattata with two moves**.
`POOL` never exposed it because every Pokemon there carries four moves and every
team is three; real trainer parties have 1-3 move Pokemon and 1-6 members.

It surfaced as a bare `IndexError` six frames deep, which reads as a simulator
fault rather than a search fault. Fixed by comparing the action lists
themselves, on **both** sides. `resolve_move` now also raises a named error with
the Pokemon, its moves and the index, so a recurrence is diagnosable instead of
cryptic.

**What it cost.** Whenever it fired, the search *simulated the wrong action* -
scoring "switch to bench slot 1" as "use move 2" - so the visit statistics
backing the labels were noise in those subtrees. Labels themselves stayed legal
(they come from the root's current action list, never a cached one), and the
123k-row playthrough dataset checks clean: **0 labels point at an absent move
slot, 0 absent slots left unmasked**. The damage is to label *values*, not label
legality.

**The ceiling it was hiding.** Scored by cost imposed over playthrough boss
battles (`tools/nn_playthrough_eval.py`):

| brain | win% | turns | faints/battle |
|---|---|---|---|
| `nn52_ko` (POOL-trained) | 15.7% | 11.5 | 0.59 |
| damage heuristic | 17.4% | 12.5 | 0.73 |
| status heuristic | 20.3% | 13.1 | 0.83 |
| **playthrough model** | **20.9%** | 13.9 | 0.72 |
| **MCTS-300 teacher** | **22.1%** | 10.9 | 0.74 |
| **MCTS-800 teacher** | **24.4%** | 12.0 | 0.90 |

Two conclusions, and they point the same way:

1. **The student is at its teacher's ceiling** — 20.9% against 22.1% at the
   iteration count the data was generated with. More rows or more hidden units
   buy essentially nothing.
2. **The ceiling rises with iterations** — 300 to 800 is +2.3 points and +0.16
   faints. Iterations are the lever, exactly as §2.35 found for the POOL
   benchmark, and the 123k rows were generated at 300 with the bug live.

**Do not spend on data volume next. Regenerate at 800-1000 iterations with the
fixed search.** That raises the ceiling and repairs the label values in one pass.

**Win rate is the wrong headline for progression data.** The game's trainers are
fixed while the player levels, so every brain loses most battles - the whole
table above sits between 15% and 25%. What separates them is turns spent and
Pokemon dropped. `nn_playthrough_eval.py` holds the player identical across
brains so the enemy policy is the only variable.

(HP removed is deliberately not reported: `BT.Team` resets its mons to full
health on construction, so reading HP back from the caller's list returns a flat
0%. Faints carry the signal without the false precision.)

### Playthrough model — the full game (2026-08-06)

Extended from the Pallet-to-Pewter slice to all **49 chunks and 335 battles**,
Pallet Town through the Elite Four and the Champion. A complete run is ~30s at
60 iterations. `--upto` still takes any prefix.

**Gyms are placed by badge order, not by town order**, read from
`data/maps/badge_maps.asm`. The two are not the same: Viridian City is the third
stop but its gym is the eighth badge, and Saffron's gym comes after Fuchsia's.
When a gym lands later than its own town the player is doubling back, so it gets
its own chunk (`SAFFRON_CITY (gym)`) instead of being appended to whatever route
sits at that index — otherwise Sabrina appears in the Safari Zone and Giovanni
on Route 21.

43 trainer maps were unreachable by name alone — every Silph Co floor, Rocket
Hideout, Pokemon Tower 3F-7F, Rock Tunnel, Victory Road, the Mansion, the S.S.
Anne, and all four Elite Four rooms. `AREAS` maps each stop to the name prefixes
that belong to it. The Champion is not a map object at all (the script runs it),
so `SCRIPTED` adds Rival3.

**The level curve is the thing to check, and it caught three modelling errors:**

| | Brock | Misty | Koga | Champion |
|---|---|---|---|---|
| boss level | 14 | 21 | 43 | 65 |
| player, before fixes | 29 (+15) | 30 (+9) | 50 (+7) | 59 (−6) |
| player, after | 11 (−3) | 17 (−4) | 49 (+6) | 57 (−8) |

1. **Diglett's Cave sits between Viridian Forest and Pewter in the town map
   order and fields level 29 Dugtrio.** The player farmed it and reached Brock
   (party L12-14) at level 29. Catching and grinding are now capped at the local
   trainers' level plus `LEVEL_MARGIN`; a player's team tracks the difficulty
   curve rather than whatever the walk order exposes early. The curve is now
   stable across `--wild 3/4/5`, because the cap does the work rather than the
   grind count — which is the property worth having.
2. **The starter stalled at level 24** while the rest of the team reached 58.
   Experience went to the three best matchups, so whoever was already strongest
   got stronger and the starter stopped participating. The starter now always
   travels.
3. **A full run ended with a level 3 Weedle and a level 5 Kakuna still aboard**
   at the Elite Four, so the player fought the endgame three-handed. Catches now
   rotate out the weakest non-starter when the candidate is genuinely stronger.

Remaining, and visible in the trace rather than hidden: evolution can produce a
duplicate species (a caught Diglett and a caught Dugtrio become two Dugtrio,
which the real game also allows); HP does not carry between battles within a
chunk; story gating beyond gym badges is still the hand-listed `GATED` set;
and the player is a heuristic, not MCTS, unless `--player-brain mcts`.

### Playthrough model — vertical slice, Pallet to Pewter (2026-08-06)

The enemy AI is deployed against a human who arrives at each trainer with a team
shaped by everything before it. Neither `POOL` nor level-matched random parties
produce that, so this simulates the other side: a player who walks the game in
order, gains experience, evolves and rotates.

- `rom_progression.py` — 334 trainer placements from `data/maps/objects/*.asm`,
  ordered by `town_map_order.asm`, with per-route encounters. Sub-maps attach to
  their town by name.
- `rom_player.py` — experience (`base_exp * level / 7`, x1.5 for trainers),
  the growth-rate polynomials the ROM itself indexes, level-up evolution with
  experience carried across, movesets re-derived at each level.
- `nn_playthrough.py` — walks the chunks recording enemy MCTS decisions in the
  usual format, so the output drops straight into `run_all.py --skip-data`.

**Grinding is the load-bearing parameter, and it had to be measured.**
Trainer battles alone leave the team far under the game's curve, because gen 1
splits experience between *participants* and a real player also fights
everything in the grass. Calibrated against Brock, whose party is **L12-14**:

| wild battles per route | player level at Brock |
|---|---|
| 0 | 7 |
| **2** | **14** |
| **3** (default) | **14-15** |
| 8 | 19 |
| 16 | 22 |

Two bugs found by reading the trace rather than the totals:

- experience was split across the **whole party**, not the participants, which
  left Charmander at level 6 because five caught Pokemon that never entered the
  fight diluted every payout. Gen 1 divides by participants.
- `submaps` matched by prefix, so `Route1` swallowed Routes 10-19 and Route 1
  acquired **82 trainers it does not have**; and the gym files are `PewterGym`,
  not `PewterCityGym`, so Pewter Gym was missing entirely. Both fixed, plus a
  `GATED` set because attaching by name put Giovanni's eighth gym in Viridian
  City, which the player reaches at about level 5.

25 playthroughs: 125 battles, 939 recorded decisions, 58s. **Enemy win rate
16.8%** - which is correct, not a failure. Players beat the game; the headline
number for playthrough data has to be per-chunk or cost-imposed, never a single
win rate, or it will saturate exactly like the six-matchup benchmark did.

Also of note: **0% of playthrough labels point at an impossible action**, against
~19% for pool data and 30-66% for the trainer roster. Early-game Pokemon barely
have status moves, so annotation has nothing to correct. That will change as the
slice extends past Cerulean.

**Boss oversampling.** `--boss-repeat N` replays the serious fights N times for
data. Which trainers count is read from the ROM rather than hand-listed:
`data/trainers/move_choices.asm` assigns modification 4 - real damage
prediction, commit to the strongest move, big KO bonus - to exactly 18 classes,
and `Rival1` is added because the ROM leaves the first rival fights on the
default AI even though a player remembers them.

Only the first pass is canonical. The repeats record decisions but award no
experience and are not counted in the win rate, because otherwise the player
over-levels on precisely the fights that matter and the curve calibrated against
Brock drifts. Verified:

| | `--boss-repeat 1` | `--boss-repeat 3` |
|---|---|---|
| decisions from bosses | 119 (31.3%) | **351 (57.4%)** |
| decisions from regular trainers | 261 | **261, unchanged** |
| player level at Brock | 12 / 14 / 15 | 12 / 14 / 15 |

The unchanged regular count and identical level curve are the checks that the
repeats are data-only. 25 runs at `--boss-repeat 3`: 1,552 rows, 59% of them
from boss battles.

Known limits before extending: story gating is a hand-listed `GATED` set rather
than badge logic; catching is "first unseen species on the route", which fills
the team with Weedle and Kakuna; HP does not carry between battles within a
chunk; and the rival's starter choice is handled but no other script branches
are.

### Full teams without widening the head (2026-08-06)

Real parties run up to six Pokemon and the output head has two switch slots, so
the obvious move was 4 + 5 outputs. It is the wrong trade, and measurement says
so.

**The switch slots now address a rolling window of the *living* bench**
(`nn_features_lean.live_bench`), so survivors slide forward as teammates faint
and every member of a six-Pokemon party becomes reachable during a battle.

That also fixed a plain bug. The bench was indexed over *all* non-active slots
including **fainted** ones, so a dead teammate squatted on a switch slot that
`action_for_index` then refused to use, while a living one was pushed past
`MAX_SWITCH` and became unaddressable. That wasted head capacity on three-Pokemon
teams, never mind six.

What the window still cannot express, measured with the MCTS teacher over the
real roster (`tools/nn_switch_coverage.py`):

| roster | decisions | bench > window | teacher switches | **unrecordable** |
|---|---|---|---|---|
| all trainers | 880 | 6.2% | 25.0% | **0.45%** |
| boss classes only | 2,554 | 10.3% | 13.2% | **0.98%** |

Under 1% of the teacher's decisions even on the boss roster, where the five- and
six-Pokemon parties actually live. Widening to 4 + 5 would have cost a schema
bump, a full retrain, a bigger W2, and ROM work - and **WRAM0 has 8 bytes free,
not the 30 recorded earlier**, so the 27-byte score buffer would not have fitted
without moving it into SRAM and re-opening the bank around the argmax consumer.

If it is ever wanted anyway, the cheap route is not more WRAM: **the ROM never
switches, and each output unit has independent weights**, so the ROM can keep
computing only the four move logits while the host format carries nine. The
move argmax is bit-identical either way.

### The damage difftest was broken, and why (2026-08-06)

`gen1_damage_difftest.py` reported **400/400 mismatches with the ROM returning
damage 0 for every case** - which reads as "the host damage model is wrong"
rather than "the harness is aimed at the wrong bytes". It was the latter.

The learned policy added 22 bytes of WRAM at `wAIPolicyAcc` ($ccd6), ahead of
the battle structs, and the harness **hardcoded** `EType1=0xcfea` and friends.
`wEnemyMonType1` is now at $d000. Every input went into an unrelated variable.

This is lesson 1 in section 6 recurring, and it predates the sleep work: the VC
builds still pass, `pokeblue.gbc` built hours earlier already failed. Fixed by
resolving every address from `pokered.sym` by name, with a loud failure if a
symbol is missing. **80/80 match again.**

Any harness that pokes WRAM must resolve symbols, never literals. `nn_policy_difftest.py`
and `nn_status_difftest.py` already do.

### Every remaining move mechanic, and the real-trainer pipeline (2026-08-06)

`gen1_effects.py` adds the 23 mechanics the simulator was missing. Coverage of
the 391 real parties went **27% -> 100%** (390 of 391; the last one has a species
with no learnset entry), and **0 of 994 trainer Pokemon now carry an unmodelled
move**, from 55%.

Implemented, all with a test in `gen1_effects_test.py`: confusion, multi-hit and
the double-hitters, recoil, critical hits, trapping, two-turn charges, Fly/Dig
invulnerability, Bide, Thrash, screens, Mist, Haze, Leech Seed, Mirror Move,
Metronome, OHKO, self-destruct, Rage, Dream Eater, Super Fang, crash damage,
Conversion, recharge. Still absent, and **absent from every real party too**:
Substitute, Counter, Mimic, Transform.

Faithful to the bugs, because the ROM has them:

- **Focus Energy divides the crit rate by 4** instead of multiplying it, so it
  makes crits *rarer*. There is a test asserting this.
- **Whirlwind and Roar always fail against a trainer** — 90 of the unmodelled
  occurrences, and the correct implementation is to do nothing at all.
- Crit rate is base Speed / 512, ×8 for the high-crit moves, ignoring the
  Speed *stage*.

Volatile state (confusion, screens, seeding, locks, charge) clears on switch out
the way gen 1 does, and status does not. `expected_damage` now scales multi-hit
moves, without which the policy read Fury Attack as a 15-power move — that alone
made 108 real trainer Pokemon unlearnable rather than merely mis-scored.

**`nn_trainer_pipeline.py`** runs the same MCTS teacher over the real roster:
391 level-matched matchups (±6 levels, because a level-11 Youngster against
Lance teaches nothing), or 83 with `--boss` for the classes
`data/trainers/move_choices.asm` actually gives the good AI to. It generates
training data and scores models with a per-matchup breakdown and a worst-list.

One number stands out immediately: **40.3% of raw labels on trainer data point
at an impossible action**, against ~19.5% on pool data. Real movesets are full of
situational moves, so annotation matters *more* here, not less.

Two caveats before trusting a trainer-trained model:

- the output head is 4 moves + **2** switch slots against parties of up to 6.
  The slots now roll over the living bench, which costs under 1% of the
  teacher's decisions (see above), but `alive/3` still saturates above three.
- levels span 5-70 against POOL's 53-55. The feature vector is only partly
  scale-free, so a model trained on one is not selected for the other.

### Training on the real trainers (2026-08-06)

The obvious next step, since it is the deployment distribution: `POOL` is
hand-picked level-55 Pokemon, while the trainers the AI actually faces have a
median level of **26** and level-up movesets. `tools/rom_trainers.py` parses
`data/trainers/parties.asm`, `data/pokemon/base_stats/` and
`data/pokemon/evos_moves.asm` and rebuilds all **391 parties** the way the game
does — level-1 moveset, then level-up moves in order, last four kept, with the
gen-1 enemy DVs (9/8/8/8).

**The blocker was the simulator, not the data — now fixed** (see above; coverage
is 100%). As first measured, only **27% of parties (107 of 391)**
could be represented faithfully; **55% of individual trainer Pokemon
carry at least one move `gen1_battle.py` does not model**, dominated by
confusion (Supersonic 85, Confuse Ray 66, Confusion 46).

What each simulator addition would unlock, cumulatively:

| also model | parties usable |
|---|---|
| nothing more (today) | 27% |
| confusion | **45%** |
| + multi-hit | 50% |
| + recoil | 50% |
| + crits / Focus Energy | 56% |
| + forced switch | 62% |
| + Wrap-style trapping | **73%** |

**Confusion alone is worth 18 points of coverage** and is the cheapest of the
set — a counter, a 50% self-hit roll, and no other interaction.

Staging that does not require any of it: the faithful 107 parties are already
**107 real matchups against 6 synthetic ones**, so use them as the *evaluation*
set first. That fixes the saturated benchmark (see below) at zero simulator cost
and gives a number that means "wins against what is actually in the game".
Weight bosses separately — most trainers are weak enough that policy quality
cannot show up against them, and the ROM already restricts hard mode to gym
leaders, the Elite Four, rivals, Giovanni, Oak, Cooltrainers and Channelers.

### Why the score stopped moving (2026-08-06)

Suspicion was that the MCTS teacher had been degraded. It has not:

| brain | m0 | m1 | m2 | m3 | m4 | m5 | mean |
|---|---|---|---|---|---|---|---|
| damage | 8% | 58% | 2% | 5% | **100%** | 68% | 40.0% |
| status | 32% | 62% | 2% | 5% | **100%** | 72% | 45.8% |
| MCTS-200 | 35% | 68% | 5% | 22% | 90% | 65% | 47.5% |
| MCTS-800 | 62% | 70% | 15% | 22% | **100%** | 75% | 57.5% |

**200 -> 800 iterations is +10 points**, matching the scaling recorded in §2.35.
`gen1_mcts.py`, `gen1_battle.py`, `gen1_status.py` and `ai_full_eval.py` were
never modified during the sleep work — only the schema string in the two dataset
writers.

Three real reasons the mean looks stuck:

1. **The benchmark is half-saturated.** Matchup 4 is 100% for a greedy damage
   brain and for MCTS-800 alike; matchups 2 and 3 sit near the floor for
   everything weaker than the teacher. Skill can only move three of six columns.
   This is §2.2 — "rebalance the evaluation teams" — arriving as predicted.
2. **Matchup 3 is bimodal, not continuous.** The winning line needs **Rest**:
   `nn52_ko` rests constantly and wins 86.9% (69.5 turns); MCTS-800 rests and
   wins 98.8%; the new model never rests and scores **2.5%, exactly what the
   Rest-less status heuristic scores**. A policy either finds the stall or it
   does not, so this column contributes ~85 points of variance to the mean by
   itself and swamps everything else.
3. **More battles is not more diversity.** Seeds are `100_000 + i`, so a larger
   `--battles` extends the same sequence rather than resampling it, and teams are
   drawn from a fixed 8-Pokemon `POOL`. Row count scales (~16 rows/battle) but
   the states stay highly correlated.

**Widen `POOL` before spending more compute.** Eight Pokemon cannot cover
"sleeper that also carries setup" (§sleep windows) or much else; that costs
nothing to change and is the only lever here that adds information rather than
repetition.

**Equal aggregates, permuted rows.** `models/nn52_lean_dataset.npz` and
`out/nn_dataset_annot.npz` are the *same 20,206 states* — 100% identical once row
order is ignored and the two re-encoded columns excluded. Row-wise they agree on
only 45.3% of labels, which looked like different collections and is not:
`nn_dataset_parallel` uses `pool.imap_unordered`, so **row order varies between
runs of identical settings**. Never compare two datasets row-by-row; compare
sorted row hashes. Corollary: two runs whose raw archives differ by ~100 bytes
are the same battles, so the settings did not actually change.

### Passing up a kill: audited in battle, not just offline (2026-08-05)

`results.json` reports 100% KO compliance, but only over the teacher's held-out
states. `tools/nn_ko_audit.py` audits the states the policy drives *itself* into.
6 matchups x 20 seeds:

| brain | certain-KO states | chose non-damaging | expected-KO states | chose non-damaging |
|---|---|---|---|---|
| `out/nn_model.npz` | 320 | **0.00%** | 353 | **0.00%** |
| `models/nn52_ko.npz` | 316 | **0.00%** | 349 | **0.00%** |
| binary variant | 308 | **0.00%** | 343 | **0.00%** |
| status heuristic | 71 | 0.00% (but 25.4% weaker attack) | 78 | 0.00% |
| MCTS-300 teacher | 129 | **28.68%** | 190 | **30.53%** |

No regression. The controls matter: a metric reading 0.00% everywhere is worth
nothing until something makes it move, and the teacher does — it passes up kills
mostly for **Rest** (59 times) and switching. `force_finishes` in
`nn_ko_relabel.py` is what makes every trained policy cleaner than its teacher
here, and it is load-bearing.

### Sleep windows and setup moves (2026-08-05)

**The training pool cannot express the question.** The two sleepers (Jynx/Lovely
Kiss, Gengar/Hypnosis) carry no stat move; the three setup users
(Charizard/Swords Dance, Cloyster/Screech, Raichu/Agility) carry no sleep. So
"put them to sleep, then set up" is a state the teacher almost never visits.
Every earlier conclusion that the AI "never sets up during sleep" was a fact
about `POOL`, not about the policy.

`tools/nn_sleep_setup_probe.py` builds Pokemon carrying both, on copied stats so
they are not simply stronger. 420 battles:

| brain | free window | window, kill on | target awake |
|---|---|---|---|
| `out/nn_model.npz` (graded) | **22.3%** | **0.0%** | 3.8% |
| binary variant | 5.1% | 0.0% | 5.9% |
| MCTS-300 teacher | 19.7% | 12.2% | 16.6% |
| stage heuristic | 1.0% | 0.0% | 23.8% |

The graded model sets up in a free window **5.9x more often than when the target
is awake**, and matches the teacher's rate (22.3% vs 19.7%) despite never having
been trained on the pairing. The binary model shows **no discrimination at all**
(5.1% asleep vs 5.9% awake) — it cannot see the window, so it cannot condition
on it. That is the clearest evidence the graded counter does something, and it
is behavioural; on win rate the two are still inside noise.

Both refuse to set up when a kill is available. The teacher does not (12.2%),
so again the policy is cleaner than what taught it.

The hand-written stage heuristic is **backwards**: 1.0% during a window, 23.8%
while the target is awake and able to punish it.

Caveat: setup rate is roughly flat in turns remaining (~20% at every k) where
the teacher's rises with the window (8.3% at k=1 to ~30% at k=5-6). The policy
knows asleep-vs-awake; it has not learned how much window is left. Since no
training row ever paired sleep with setup, that is the expected ceiling — adding
one such Pokemon to `POOL` is the cheap experiment.

### Current reproducible integration contract (2026-08-05)

Historical 60/63-feature results below are retained as experiment records, not
active defaults. The supported training and ROM export path is `rom52_v2`
(`rom52_v1` with the two sleep columns graded rather than binary; the length is
unchanged, so the schema string is the only thing that fails loudly — every
writer now takes it from `nn_contract.SCHEMA`):
**52→40→6 int8**, Q6 inputs clamped to 96, corrected on-hit certain-KO
semantics, balanced forced-finish relabeling with `--repeat 1`, masked one-hot
cross-entropy, and fixed-point pre-integration benchmarking. See
`REMOTE_TRAINING.md`, `tools/nn_contract.py`, and `run_all.py`.

### Never score on one matchup

Every battle number in this project came from a single fixed team pair until
late on. That metric is unreliable by up to 20 points: the same model measured
12% on the fixed teams and 25/38/45% on three others drawn from the same
training pool, and the status heuristic ranges from **6% to 100%** depending on
which teams it is handed.

Re-scored across four matchups (50 seeds each, so ~200 battles per cell, ±3.5):

| brain | mean | per-matchup |
|---|---|---|
| status heuristic | 63% | [54, **6**, 100, 94] |
| **60-feat annotated network** | **71%** | [56, **34**, 96, 94] |
| 63-feat annotated (threat features) | 58% | [8, 32, 94, 94] |
| 63-feat raw labels | 51% | [4, 36, 68, 98] |

**The network beats the heuristic by 8 points**, and the entire margin comes
from one matchup where the hand-written rules collapse to 6% and the policy
gets 34%. The single-matchup benchmark had hidden this completely.

`parallel_eval.evaluate_multi` and `run_auto.battle_score` now average over
`sample_team_pairs()`, so model selection cannot be fooled by one lucky or
unlucky matchup.

The threat features (60 -> 63) measured **worse**, and zeroing them did not
recover it, so that direction is unproven. Keep 60 features as the baseline.

### Budget reality check — ROM is not the constraint, WRAM is

Measured, not estimated:

| | bytes |
|---|---|
| entire move-choice AI (dispatcher + 4 layers + heal rule) | **720** |
| current model weights (52->40->6 int8) | 2,366 |
| free in bank 42 alone | 15,565 |
| free ROM total | ~169,000 |

Deleting **all** the AI code frees 720 bytes — under a third of one model. Do
not cut battle code to make room for parameters; there is 6x headroom already.

The real limits, in order:

1. **WRAM0: 8 bytes free** (30 was before the policy scratch landed; measured
   from `pokered.map`). The hidden layer needs `nhidden` bytes of
   activation scratch, so even 40 units does not fit. Adding a WRAM variable
   also shifts every later address and breaks the Python harnesses.
   **Use the 7.6 KB of free cartridge SRAM at `$A000-$BFFF`** — battery-backed,
   but fine as scratch. This is what unlocks a bigger net.
2. **Cycles.** 1,056 MACs ~ 0.75 frames; a 4-frame budget hides behind battle
   animation and allows ~5x more (about 96 hidden units, 5.4 KB of weights).
3. **ROM.** Not a factor at any size we would plausibly train.

`AIPredictMoveDamage` is load-bearing forever — the feature vector needs
expected damage per move. Only layers 1-4 (~570 bytes) ever become dead, and
only once the learned policy actually beats them in battle.

### Training notes

- **Regress per-move values, not the argmax.** 98.4% of sampled states have the
  same argmax as greedy, so a classifier learns almost nothing; the value
  ordering carries signal in every state.
- **The solver labels every reachable state in one solve** (~1k labels per
  matchup, ~30s per million). Label throughput is not a constraint.
- Use `team_mode=True` — in a team battle a Pokémon fainting is not a loss, and
  the pure-duel payoff makes a losing mon **stall forever** (a delayed −1 beats
  an immediate one under discounting).
- Use `entry_states=True` for team play — a fresh Pokémon enters at full HP
  against a damaged opponent, which is unreachable inside a 1v1 game.
- Enrich the training set with **disagreement states**; uniform sampling mostly
  teaches "use the strongest move", which the ROM already does optimally.

---

## 6. Lessons that cost real time

Every one of these produced a confident, wrong number that looked plausible:

1. **`hWhoseTurn` unset** — the ROM scored the *player* as attacker, so STAB and
   type effectiveness used the wrong side's types.
2. **Shared RNG** — the ROM brain consumed a draw the search brain didn't, so
   the two faced different accuracy rolls.
3. **Enumeration truncation** — over the state cap, missing successors became
   self-loops, so those states looked like infinite stalls and the value
   function was garbage. 41% silent fallback rate.
4. **Mis-specified payoff** — see `team_mode` above. Would have generated
   millions of training labels teaching a network to stall when losing.
5. **Solver domain mismatch** — 1v1 reachable states don't cover 3v3 entry
   states. 15% silent fallback.
6. **Saturating metric** — "damage dealt to the player" caps at player max HP,
   so strong AIs tied at the ceiling. It reported the shipped AI as "+4%" when
   measured on win rate it is 0% → 35%.
7. **A rule that described the solver instead of matching it** — "heal when hurt
   and the hit won't KO" over-triggered and was *worse* than what it replaced
   (369.2 vs 400.0). The solver's real condition is "heal when healing wins the
   race"; Rest surrenders two turns and rarely qualifies.

**Keep the guards.** `RESULT INVALID` on >2% solver fallbacks, and a raise on
enumeration truncation, caught 3, 5 and would have caught 1. Loud failures beat
careful reading.

### A setup teacher, and what the student kept (2026-08-15)

`ai_full_eval.StageBrain` estimates the incoming threat as the foe's best
expected damage *regardless of whether the foe can move*, which is the one line
behind §"Sleep windows and setup moves" measuring it backwards. `tools/ai_setup_teacher.py`
fixes that and adds three strokes from pokecrystal's `AI_Setup`
(`engine/battle/ai/scoring.asm`): stat-**up** moves are gated on the user's own
turns out (crystal: `wEnemyTurnsTaken == 0`), stat-**down** moves on the foe's
(`wPlayerTurnsTaken`), and everything outside the window falls through. On top,
because crystal cannot afford it and `converted` demands it: a boost must
strictly reduce turns-to-kill, we must survive to take those turns, and the
boost must be cashable at all (crystal's `_attacks_on`, ported).

`tools/nn_setup_probe.py` is the Gen 1 port of pokecrystal's `nn_strategy_probe.py`,
narrowed to setup. It buckets whole battles as both / setup / attack / neither
over the real progression, not `POOL`. 4 runs, 1360 battles:

| brain | long >60t | converted | setup \| safe | setup \| unsafe | NOTHING |
|---|---|---|---|---|---|
| status heuristic | 12% | 0% (50 battles) | 4% | 1% | 34% |
| `StageBrain` | 11% | 37% (398) | 23% | 1% | 18% |
| **`SetupBrain`** | **9%** | **53% (207)** | **30%** | 4% | 39% |

`StageBrain` boosts nearly twice as often and converts a third of it; the point
is not setup rate, it is that the boost gets spent.

**Most of the measured stall is not a setup problem.** The probe found all three
incumbent brains spending 298 of 300 turns hitting a Gastly with Tackle:
`best_damage` returns slot 0 when every option reads zero and nothing
downstream notices. `SetupBrain.undead` refuses any move `BT.dead_move` calls
provably useless, which is the fourth instance of the standing lesson - masking
provably-dead actions pays, encoding an opinion about which real action is
better does not. It alone takes the 90th-percentile battle from 300 turns to 40.
The residual 37-45% `NOTHING` is a roster fact, not a choice: an all-Normal
Rattata against a Gastly has no live move at all.

**On the real roster, "setup" is almost entirely stat-*drops*.** Over 200
teacher battles the moves actually used were LEER 315, TAIL_WHIP 35, SCREECH 9,
SAND_ATTACK 8, GROWL 6, HARDEN 3, GROWTH 1. AGILITY, SWORDS_DANCE and AMNESIA
are effectively absent below the Elite Four. Any setup work benchmarked on
`POOL`'s level-55 self-boosters is measuring a distribution the AI never meets.

**Distillation: two findings, one of them expensive.**

1. **Switch slots must be in the mask even when the teacher never switches.**
   Recording with `useful_actions(..., allow_switch=False)` leaves the two
   switch logits with no gradient, and `nnbrain_fixed` still ranks them at
   inference. The first student switched on **7% of its turns** having never
   seen a switch labelled either way, with 19% long battles and a 300-turn 90th
   percentile. Masking them in as legal-but-not-chosen fixed it outright:
   0% switches, 9% long, 90th percentile 40.
2. **Data volume is not the constraint, and 200 battles really is enough.**
   Behind the same dead-move guard the ROM applies:

   | source | converted | setup \| safe | long >60t |
   |---|---|---|---|
   | teacher | 57% | 29% | 5% |
   | 200 battles (5.8k rows) | 28% | 25% | 9% |
   | 3000 battles (86k rows) | 26% | 19% | 6% |

   15x the data bought nothing; the 3000-row model is *worse* on setup rate.
   The student keeps the teacher's **context** (25% vs 29% when safe) and loses
   its **follow-through** (28% vs 57% converted). Conversion is a property of a
   multi-turn plan, and a one-hot single-decision label cannot carry it - which
   is the same shape as the MCTS confidence finding, not a data-volume problem.
   Chasing it with more heuristic battles is the wrong lever.

Unguarded, every student sits at 49-66% `NOTHING`. The guard is doing heavy
lifting and the raw argmax numbers are not the ones to quote.

Reproduce: `python run_setup_training.py --battles 200` (generation is ~1s;
the pipeline stages downstream are `run_all.py`'s, unchanged, so the exported
weights are ROM-compatible). `--min-confidence` is forced to 0 - heuristic
labels are one-hot and the filter would keep everything or drop everything.

### Removing switching: a no-op at serve time, a regression in training (2026-08-15)

The setup teacher never switches, so the obvious simplification is to drop the
two switch outputs. Measured four ways, 680 battles each, all behind the
dead-move guard, `mask` = whether switch actions were in the training mask and
`serve` = whether they were rankable at inference:

| condition | converted | setup \| safe | long >60t | 90th pct | switches |
|---|---|---|---|---|---|
| teacher | 57% | 29% | 5% | 23 | 0% |
| mask=switch, serve=switch | 28% | 25% | 9% | 53 | 0% |
| mask=switch, serve=moves | 28% | 25% | 9% | 53 | 0% |
| mask=moves, serve=moves | 22% | 24% | **14%** | **300** | 0% |
| mask=moves, serve=switch | 20% | 23% | 13% | 131 | 13% |

**Rows 2 and 3 are identical in every column.** Once the switch logits are
trained as legal-but-not-chosen, the model never ranks a switch above a move,
so removing the option at serve time changes literally nothing. There is no
serve-side win available here.

**Row 4 is worse than row 2** - conversion 22% vs 28%, long battles 14% vs 9%,
and the 90th-percentile battle back at the 300-turn cap. Dropping switch from
the mask does not only remove switching; it removes two negatives from the
masked cross-entropy denominator, so the chosen move only has to outrank three
competitors instead of five. **The switch slots earn their place as contrastive
negatives for an action the teacher never takes.** That is worth knowing before
anyone widens or narrows the head for capacity reasons.

Row 5 is row 4's model served with switching enabled, and shows the untrained
logits for what they are: 13% of turns spent switching.

So the head stays 60→40→6. The distillation gap is conversion, and switching is
not where it lives.

### Porting crystal's scoring stack, and the feature it needs (2026-08-15)

`SetupBrain` took three *rules* from `AI_Setup`. `tools/ai_crystal_brain.py`
takes the **architecture**, which is the part that makes crystal's AI good:
every move starts at 20, **lower is better**, independent layers add and
subtract without returning early, `AIDiscourageMove` is +10 (a dismissal, not a
veto), and the pick is uniform among the lowest. That composition lets it hold
"this is my strongest attack" and "I am too hurt to be stalling" at once and
settle them by arithmetic; a gate cascade has to rank its rules by hand.

Layers ported: `AI_Basic`, `AI_Setup`, `AI_Types`, `AI_Offensive`,
`AI_Smart_EvasionUp`'s HP ladder, `AI_Opportunist` (with `StallMoves` verbatim -
every entry is already a Gen 1 move), `AI_Aggressive`, `AI_Status`, `AI_Risky`.

The ladder is the real find. Crystal's setup gating is **graded**, not a
threshold: full HP 70% encourage (100% if the foe is on a clock), 50-100% 20%,
25-50% 4% encourage / 50% discourage, below 25% always discourage. `SetupBrain`'s
`SAFE_HP = 0.60` is a cliff through the middle of that ramp, and the ladder says
what a cliff cannot - setup is worth *most* at full HP, which is `AI_Setup`'s
turn-1 gate arriving from the other direction. Together: **set up on the turn
you come in, at full health.**

**But the faithful port is not better, and the reason is instructive.** 680
battles:

| brain | both | converted | setup \| safe | setup \| unsafe | window | long |
|---|---|---|---|---|---|---|
| `StageBrain` | 11% | 38% | 25% | 1% | 0% | 11% |
| `SetupBrain` | 6% | 57% | 29% | 3% | 0% | 5% |
| crystal, faithful | 18% | 28% | 74% | **70%** | **0%** | 12% |
| **crystal + threat + sleep** | **15%** | **46%** | **74%** | **14%** | **50%** | 11% |

Faithful crystal sets up constantly and **cannot tell safe from unsafe at all**
(74% vs 70%). Every gate on its setup path reads its own HP fraction; *nothing
reads how hard the foe hits*. At full HP against something that two-shots it,
crystal boosts. That is a hole in crystal's AI, not a porting artifact.

It also never sleeps anything: `AI_Smart_Sleep` only encourages a sleep move
when the user holds Dream Eater or Nightmare, which no Gen 1 trainer does. **The
Jigglypuff-never-uses-Sing complaint that started this work reproduces exactly
under a faithful crystal port.** Copying crystal does not fix it.

`CrystalPlusBrain` adds the two missing layers in crystal's own idiom - a threat
term graded in turns-we-survive, and a sleep layer tuned for Gen 1 where the
window itself is the payoff. Discrimination goes 74/70 to 74/14, sleep-window
setup 0% to 50%, conversion 28% to 46%, at nearly 3x `SetupBrain`'s setup volume
(217 battles vs 76). **This is the better heuristic.**

**The student cannot learn it, and the cause is a missing feature.** Trained on
`crystal_plus`, 200 battles, the policy degenerates into a boost loop: 53% of
battles boosted without ever converting, 7% converted, 49% of actions stat moves
against 7% damage.

`AI_Setup` keys on `wEnemyTurnsTaken` and `wPlayerTurnsTaken`. **`nn_features_lean`
has no turns-out column** - the only turn counter in the 60 features is the
sleep counter. The student sees identical features on turn 1 and turn 5 of the
same Pokemon and can only learn the average of two opposite labels, which is
precisely "always boost". Dropping the turn gate from the teacher
(`crystal_plus_noturn`) confirms it: unconverted setup 53% -> 23%, conversion
7% -> 25%, stat actions 49% -> 24%, with nothing else changed.

So the ceiling here is **schema, not teacher and not data**. Adding a turns-out
column is a `SCHEMA` bump and a `trainer_ai.asm` change, and it is the first
thing to try; until then the turn-gated layers should stay off in any teacher
used for distillation, because they teach a distinction the student is blind to.

Guarded student comparison, 680 battles, for the record:

| teacher | both | converted | setup \| safe | setup \| unsafe | long |
|---|---|---|---|---|---|
| `setup` | 5% | 28% | 25% | 4% | 9% |
| `crystal_plus` | 12% | 21% | 62% | 47% | 6% |
| `crystal_plus_noturn` | 10% | 26% | 37% | 12% | 14% |

None of them is the teacher. Conversion tops out in the 20s against the
teacher's 46-57% whatever the teacher, which is the same one-hot-label ceiling
§"A setup teacher" recorded - a multi-turn property that a single-decision label
cannot carry.

### The teacher has to be a function of the student's features (2026-08-15)

`tools/ai_feature_teacher.py`. Every teacher before it read the battle state,
and none of them distilled. The turn-counter finding above was one instance of a
general rule: **a teacher that conditions on something the feature vector does
not carry teaches one input vector two opposite labels**, and the student can
only learn their average. So this teacher's `choose` takes `NF.extract(...)` as
its only input. It cannot consult a hidden variable because it has no access to
one.

Auditing the 60 features against what a good player wants turned up three holes,
not one:

  - **incoming damage is not a feature at all.** The per-move block is ten
    columns of *our* damage. Feature 51 is `best_bench_matchup / current_matchup`
    - a ratio of ratios that is identically 1.0 when the bench is empty, which
    with switching removed is always. The comment at `nn_features_lean.py:161`
    claims this is "how hard the opponent hits us"; it is not, and the threat
    layer that took `crystal_plus` from 74/70 to 74/14 is unteachable.
  - **which status a move inflicts is not a feature.** Column 6 is a landing
    chance. Sleep and paralysis are indistinguishable, so a teacher can prefer
    statusing but not prefer sleep.
  - **which stat a self-boost raises is half a feature.** Column 7 fires for
    Attack or Special without saying which, so "Swords Dance on a special
    attacker is wasted" is inexpressible and the cap test must be conservative.

Given that feature set, **crystal's HP-only ladder is not a crude approximation
of a threat term - it is the best available statement of the idea**, which is
worth knowing before anyone else tries to "fix" it.

Layers, all in crystal's additive idiom: `dead` (the column-wise `BT.dead_move`),
`kill`, `aggressive`, `accuracy`, `setup` (HP ladder + cap + diminishing),
`cash`, `status`, `heal`. Two are new and both were forced by measurement:

  - `MAX_BANKED = 1` - the stage columns as the learnable stand-in for
    `AI_Setup`'s turn gate. Without a cap the ladder never says stop and the
    first version boosted in 52% of battles while converting 27%.
  - `cash` - once a stage is banked, encourage the strongest attack. Keying it
    on foe stat *drops* as well fired it after a single Leer, which is on half
    the early roster, so the strongest attack permanently outscored putting the
    foe to sleep and **sleep-window setup went to 0%**. Restricting it to our
    own banked offence, and raising a landing status to -3 so a whole free turn
    outranks a fraction of one, brought it back to 27%.

Teacher against the incumbents, 680 battles:

| brain | both | converted | setup \| safe | setup \| unsafe | window | NOTHING | long |
|---|---|---|---|---|---|---|---|
| `SetupBrain` | 6% | 57% | 29% | 3% | 0% | 37% | 5% |
| `crystal_plus` | 15% | 46% | 74% | 14% | 50% | 29% | 11% |
| **`feature`** | **27%** | 39% | 43% | 19% | 27% | **25%** | 15% |

It sets up and cashes in far more often than anything before it and has the
lowest dead-move rate, at the cost of longer battles. Discrimination is the
weakest of the three, which is exactly the predicted price of having no threat
column - the honest reading is that this teacher plays *setup* best and
`crystal_plus` plays *safest*.

**And it distils, which is the point.** Students, 200 battles each, guarded:

| teacher | student both | conv | student/teacher conv | NOTHING | long |
|---|---|---|---|---|---|
| `setup` | 5% | 28% | 0.49 | 44% | 9% |
| `crystal_plus` | 12% | 21% | 0.46 | 24% | 6% |
| `crystal_plus_noturn` | 10% | 26% | - | 45% | 14% |
| **`feature`** | **17%** | 26% | **0.67** | **24%** | **7%** |

Best student on every axis that was the goal, and it keeps two thirds of its
teacher's conversion where state-space teachers kept a half. It also **beats its
own teacher on stall** - 7% long battles against 15%, 90th percentile 36 against
158 - which is what a policy doing should look like when the teacher's residual
noise does not survive averaging.

Remaining gap is still conversion in absolute terms (26% vs 39%). That is the
one-hot label ceiling recorded twice above, not a hidden variable, and it is now
the only thing left in the way.

### Ship check on the feature-teacher model: no (2026-08-15)

Two gates that the setup probe does not cover, both failed.

**1. The ROM has no dead-move guard.** `AIPolicyChooseTrainerMove`
(`engine/battle/ai_policy.asm:315`) filters on `wEnemyDisabledMove` and nothing
else. Every student number in the sections above was measured behind
`SetupBrain.undead`, which the ROM does not have, so the guarded column is not
the shipping column. Unguarded, on the real progression:

| model | both | converted | setup \| safe | window | NOTHING | long |
|---|---|---|---|---|---|---|
| `models/nn60_c70.npz` (incumbent) | 2% | 13% | 5% | 0% | 59% | 21% |
| `out_feat/nn_model.npz` (new) | 14% | 23% | 26% | 18% | 47% | 23% |

The new model is better on every setup axis *and* wastes fewer turns, so the
work is real. Note the incumbent's 59% - **the dead-move guard is worth more to
the shipped model than any of this**, it is a ~15 line change to the chooser,
and it needs no retraining. That is the cheap win sitting here.

**2. It loses games.** `nn_trainer_pipeline --eval`, 391 real matchups:

| model | vs damage | vs status | turns |
|---|---|---|---|
| `nn60_c70` | **43.1%** | **42.4%** | 34.0 |
| feature-teacher student | 33.8% | 33.5% | 44.1 |

**Nine points down and ten turns longer.** The action mix says why: 39% stat
moves against 11% damage, where the incumbent spends 25% on damage. The setup
behaviour is being bought with attacking turns and it does not pay for itself.

This is the same lesson as `fix_dominated`, the threat features and
`--sleep-window`, for the fourth time: **masking provably-dead actions is worth
points; encoding an opinion about which real action is better is worth negative
points.** "Set up more" is an opinion. It measured well on the metric built to
reward it and badly on the metric that decides games.

Process note, recorded because it cost the whole round: the setup probe was
treated as the objective for several iterations while win rate went unmeasured -
`run_setup_training.py` never passed `--battle-seeds`, so its benchmark step ran
offline-only and nothing flagged it. **Win rate over `nn_trainer_pipeline`'s 391
matchups is the gate; the setup probe is a diagnostic.** `run_setup_training.py`
now needs the battle seeds wired in before it is used again.

Not shipped. `ai_policy_weights.asm` and the ROM are untouched.

### The ROM-side dead-move guard (2026-08-15)

`AIPolicyChooseTrainerMove` ranked all four slots and never asked whether the
winner could do anything, which is why the shipped policy spent 59% of its turns
on dead moves. `AIPolicyGuardArm` now builds a four-bit liveness mask before the
selection loop and `AIPolicyMoveIsDead` tests it per candidate.

Design notes worth not re-deriving:

  - **It reads the feature block, not the battle state.** Features 0, 5, 6, 7,
    8 and 9 already say "damages / heals / can land a status / moves a stage",
    so nothing is recomputed and the ROM cannot drift from
    `gen1_battle.dead_move` without a difftest catching it.
  - **The mask is built once.** `AIPolicyForward` locks SRAM on the way out and
    the feature buffer lives there, so a per-candidate check would put a bank
    switch in the hot loop.
  - **`wAIPolicyEnd` is reused** as the mask. It is the move-slot cursor during
    extraction and dead by selection time; §"Budget reality check" is that WRAM,
    not ROM, is the constraint.
  - **A zero mask disables the guard.** If every move is dead the position is
    real and the policy still has to choose, which mirrors
    `BT.useful_actions` never returning an empty list.

`tools/nn_guard_difftest.py` drives the real routine under PyBoy over randomised
feature buffers, including all-dead and single-live-column boundary cases:
**300/300 exact.** The policy bank had difftests for the matmul and the status
bits but none for the chooser, which is the piece that decides the move.

Win rate over 391 real matchups, 16 seeds (~6,250 battles per cell, +-0.6):

| chooser | vs damage | vs status | turns |
|---|---|---|---|
| unguarded (shipped behaviour) | 43.1% | 42.7% | 34.0 |
| **ROM feature guard** | **45.9%** | **45.4%** | 32.4 |
| state-based `BT.dead_move` guard | 44.9% | 44.5% | 31.6 |

**+2.8 points and ~1.7 turns faster, with no retraining and no schema change.**

The feature guard beating the state-based one by a point is not noise at this
volume and is worth understanding: `BT.dead_move` additionally masks Whirlwind/
Roar and a heal at full HP, and masking those *costs*. The feature columns say
"this is a heal", not "this heal accomplishes something", so the weaker guard
is the better one. Consistent with the standing lesson - mask what provably
does nothing, and stop there.

**Separately, and more urgently: the ROM in the tree is running a stale model.**
`ai_policy_weights.asm` declares `AI_POLICY_NFEAT EQU 63` and is dated to the
63-feature experiment, while the extractor writes 0..59 and `nn_contract.SCHEMA`
is `rom60_v2`. The clear loop zeroes 60..62 so this is not reading garbage, but
the baked weights come from the variant §"Never score on one matchup" measured
at **58% against the 60-feature model's 71%** - an abandoned, worse model. No
current tool can even load it (`validate_model` rejects the shape).

So `models/nn60_c70.npz` is *not* what the ROM plays. Re-exporting a rom60_v2
model into `ai_policy_weights.asm` is a separate change from the guard, is
probably worth more than the guard, and should be benchmarked on its own before
either ships.

### Head to head under the shipping guard (2026-08-15)

Both models behind `AIPolicyGuardArm`, which is what the ROM now runs. Setup
probe over the real progression, 680 battles; win rate over 391 matchups,
16 seeds (+-0.6).

| | `nn60_c70` | feature-teacher student |
|---|---|---|
| battles over 60 turns | 23% | **19%** |
| NOTHING (dead moves) | 9% | **8%** |
| both (boosted and converted) | 2% | **13%** |
| converted | 9% | **21%** |
| setup in a free window | 12% | **35%** |
| setup \| safe vs unsafe | 27% / 22% | 48% / 31% |
| **win rate vs damage / status** | **45.9% / 45.4%** | 37.5% / 36.7% |
| mean turns per battle | **32.4** | 42.4 |

**On stall and setup the new model wins on every count**, which is the standing
criterion. Long-battle share 19% against 23%, dead moves 8% against 9%, and it
converts a boost into a KO more than twice as often while using a free sleep
window three times as often.

Two corrections to record, because both cut against shipping it on these
numbers alone:

1. **The win-rate gap is 8.4-8.7 points, not ~3.** At 16 seeds over 391
   matchups the interval is about +-0.6, so this is roughly fourteen standard
   errors. Whatever the right price for setup behaviour is, this is the size of
   the bill.
2. **"Stall" splits in two here and the halves disagree.** Fewer battles exceed
   60 turns (19% vs 23%) but the *mean* battle is ten turns longer (42.4 vs
   32.4). The new model wins fewer runaway games and loses more slow ones. Both
   models still hit the 300-turn cap at the 90th percentile, so neither has
   actually solved stalling - `long share` and `mean turns` should be reported
   as a pair from here on, because optimising either one alone moved the other
   the wrong way.

The guard helps the incumbent more than the new model (+2.8 vs +3.7 raw, but
from 43.1 to 45.9 against 33.8 to 37.5), so it does not close the gap.

### Shipped: feature-teacher model + dead-move guard (2026-08-15)

`data/battle/ai_policy_weights.asm` regenerated from `out_setup`-style training
on the feature-space teacher (`out_feat/nn_model.npz`), and
`AIPolicyChooseTrainerMove` now runs `AIPolicyGuardArm`. Built `pokered.gbc`
sha1 `bbf221df5626eb4554ff2700e85860a0e3c62821` (previous build, guard only:
`d6d70ed3d159b45b692e63c89a5ef23f43977963`, kept as `pokered_pre_setup.gbc`).

Verification on the built ROM:

  - `nn_policy_difftest.py` 200 cases: **200/200 exact scores, 200/200 argmax**
  - `nn_guard_difftest.py` 300 cases: **300/300 exact**
  - `nn_status_difftest.py`: **12/12**
  - cost unchanged at ~15.9 frames per decision

Shipped knowing the trade, which is recorded in §"Head to head": setup and
long-battle share better, **win rate 8.5 points lower and mean battle ten turns
longer**. This was a deliberate call that setup behaviour is the product goal,
not an accident of measurement.

**Correction to §"The ROM-side dead-move guard".** That entry claimed the ROM
was running a stale 63-feature model. It is not, and never was. `main.asm`
includes `data/battle/ai_policy_weights.asm`, which was already `rom60_v2`; the
63-feature file in the **repository root** is a leftover export that nothing
builds. The claim came from reading the root file and not checking the INCLUDE.
The stray root copy is still there and should probably be deleted, because it
will mislead the next person exactly the same way.

Rollback: `cp data/battle/ai_policy_weights.asm.bak-nn60 data/battle/ai_policy_weights.asm`
then `touch main.asm && make pokered.gbc`. Note `make` does not track the
INCLUDEd weights file as a prerequisite, so a weights-only change leaves
`pokered.gbc` "up to date" and silently unrebuilt - touch `main.asm`.

### Why Sing looks rare in play, and why that is mostly correct (2026-08-15)

Reported from actual play: the early Jigglypuff and Clefairy still rarely Sing,
and most trainers just attack. Measured rather than assumed, and the headline
number depends entirely on the denominator.

Counting every turn the user *sees* a Sing-carrier act against an unstatused
foe, the shipped model Sings 12% of the time, which looks like the old problem.
Restricting to turns where **Sing can actually land** it is a different story:

| brain | Sing taken, of turns it could land | excluding turns a KO was on |
|---|---|---|
| `nn60_c70` (previous) | 34% | 47% |
| **`nn60_setup` (shipped)** | **72%** | **73%** |
| feature teacher | 90% | 93% |

The gap between the two denominators is the whole answer, and it is three
separate facts:

  - **Sing is Normal-type, so it is type-immune against Ghosts.** `landing_chance`
    correctly returns 0 for Sing and Lovely Kiss against Gastly/Haunter/Gengar,
    while Sleep Powder (Grass) and Hypnosis (Psychic) land fine. Against a
    Gastly a Clefairy carrying Pound/Growl/Sing/Doubleslap has exactly one live
    move - Growl - and the AI takes it. That is correct play being mistaken for
    passivity.
  - **Sing is 55% accurate.** Roughly half the Sings the player watches fail, so
    the felt rate is about half the chosen rate even before the above.
  - **Almost nothing carries it.** 11 of 994 trainer Pokemon have Sing; 94
    (9.5%) carry any sleep move at all (Hypnosis 43, Sleep Powder 36, Sing 11,
    Spore 4).

And on "most Pokemon just attack": **28.2% of trainer Pokemon have no status and
no stat move in their moveset**, so for well over a quarter of the roster
attacking is the only legal non-dead option. 61.4% carry some stat move, which
is where the setup behaviour actually shows up - and §"A setup teacher" already
recorded that those are overwhelmingly Leer/Tail Whip/Growl rather than Swords
Dance.

One real gap, worth logging as the next thing to close: the student takes Sing
72% where its teacher takes it 90%. An 18-point distillation loss on a decision
the features fully describe (status chance, foe status bits, foe HP are all
columns) is not a hidden-variable problem - it is the one-hot label ceiling
again, and it is the honest remaining defect here rather than anything about
Sing itself.

### Closing the Sing gap: it was class imbalance, not the label format (2026-08-15)

The student took Sing on 72% of the turns it could land against its teacher's
90%. Two candidate causes, and the obvious one was wrong.

**Soft labels made it worse.** The teacher is a scoring stack and the recorder
kept only its argmax, so recording `exp(-(score - best))` as a distribution
looked like the fix - it carries "Sing beat Pound by two points" instead of just
"Sing". Measured at temp 0.5 it took Sing **56%**, down from 72%. This is the
lesson `nn_train_ce.py`'s own docstring already records for MCTS visit shares:
a distribution target rewards predicting the average histogram rather than
committing to an action. The `--soft` path is kept in `nn_setup_dataset.py`
because it is the natural thing for the next person to try, and now it has a
number attached.

**The real cause is how rare the decision is.** Training rows by the class of
action the teacher chose: damage 53.2%, stat 25.5%, dead 14.0%, **status 5.3%**,
heal 2.0%. Average cross-entropy is minimised by getting the common case right
and conceding the rare one. How often a status decision arises is a fact about
the roster - 11 of 994 trainer Pokemon carry Sing - not about the policy, so
correcting for it is a sampling fix rather than a thumb on the scale.

`nn_train_ce.py --balance` weights rows by inverse class frequency to the power
alpha. It is a **very** sensitive dial:

| labels | Sing when it could land | win rate (guarded) |
|---|---|---|
| soft, temp 0.5 | 56% | 33.5 / 33.0 (unguarded) |
| one-hot (shipped) | 72% | 37.5 / 36.7 |
| **one-hot + balance a=0.10** | **83%** | **37.1 / 36.3** |
| one-hot + balance a=0.25 | 98% | 32.5 / 32.0 (unguarded) |
| one-hot + balance a=0.5 | 100% | 31.4 / 31.4 (unguarded) |
| teacher | 90% | - |

Anything above alpha 0.1 saturates: the student stops discriminating and Sings
whenever it can, overshooting the teacher, because the teacher's 90% comes from
nuance the student cannot reproduce (`layer_accuracy` docks Sing for its 55%
accuracy, and `cash`/`kill` outrank it sometimes). **Overshooting costs real
win rate** - a=0.5 gives up 6 points against a=0.10.

At alpha 0.10 the rest of the behaviour is unchanged and one thing improves a
lot (680 battles, guarded):

| | shipped | a=0.10 |
|---|---|---|
| Sing when it could land | 72% | **83%** |
| setup taken in a free sleep window | 35% | **69%** |
| both / converted | 13% / 21% | 13% / 21% |
| NOTHING | 8% | 8% |
| battles over 60 turns | 19% | 21% |
| win rate vs damage / status | 37.5 / 36.7 | 37.1 / 36.3 |

The win-rate difference is 0.4 points against a +-0.6 interval, so this closes
11 of the 18 points and doubles sleep-window usage for no measurable cost. Not
integrated; `out_bal10/nn_model.npz`.

### The capped stat move lock: Geodude curls forever (2026-08-15)

Reported from play: early Geodude, Brock's included, only ever uses Defense
Curl. Reproduced immediately - against a level-12 starter the teacher scored
`TACKLE=20  DEFENSE_CURL=18` on **every** turn while the defence stage climbed
to +5. Two separate defects, neither of them a data-volume problem.

**1. `FeatureTeacher.layer_setup` capped only offensive boosts.** The cap and
diminishing-returns tests keyed on `OFF_UP` (self Attack/Special) and
`FOE_DOWN`. Defense Curl is `OTHER_UP`, so it received the full HP-ladder
encouragement every turn with no cap, and never triggered `layer_cash` because
"banked" counted Attack/Special stages only. A purely defensive boost needs the
cap *more* than an offensive one, not less: it does not shorten the fight at
all, so nothing downstream ever makes it stop. Fixed by counting `banked_any`
across all four visible stage columns, in both `layer_setup` and `layer_cash`.
Geodude now curls once and attacks. Rock-type stints where the Pokemon never
attacked: **13% -> 4%**, and win rate went 33.2/33.1 to 36.5/35.4 unguarded.

**2. The guard cannot see a pinned stage, so the lock was unbreakable.**
Residual case: `Hiker#12`'s Geodude (Tackle / Defense Curl / **Rock Throw**)
against a Gastly. Tackle is immune, but Rock Throw is neutral and usable - and
the model curled for 300 turns at defence **+6**, where Defense Curl does
literally nothing. The reason is that `nn_features_lean` sets `other_up` from
the move's effect alone:

    DEFENSE_CURL at def +0: OTHER_UP=0.500  guard live=True   dead_move=False
    DEFENSE_CURL at def +6: OTHER_UP=0.500  guard live=True   dead_move=True

The columns are **identical** at +6, so `AIPolicyGuardArm` reads the move as
live forever while `gen1_battle.dead_move` correctly calls it dead. This
directly qualifies §"The ROM-side dead-move guard", which concluded the weaker
feature guard was the better one because it won on average win rate. On average
it does. It also admits a hard lock the state-based guard does not, and in a
real cartridge there is no 300-turn cap - that battle never ends.

Prototype fix, `nn_features_lean.PIN_AWARE` (env `NN_PIN_AWARE=1`, **off by
default**): zero a stat-effect column once its stage is pinned. The columns then
agree with `dead_move`, and the policy can finally see that a capped boost is
worthless - which is the property §"Feature design" wanted from stage features
in the first place and did not get. Measured, it bounds the lock **for every
model, including the already-shipped one**, because it is the guard that
changes:

| | longest stat streak | never attacked |
|---|---|---|
| shipped, current ROM | **300** | 13% |
| teacher fix only | **300** | 4% |
| with `NN_PIN_AWARE=1` (any model) | **6** | 1% |

Win rate with both fixes: 37.0/36.1 unguarded, against the shipped 33.2/33.1.

**Not shipped.** It changes what the columns *mean*, so it needs a `SCHEMA`
bump, the matching change to `AIPolicyEffectFeatures` in
`engine/battle/trainer_ai.asm`, a retrain, and a fresh `nn_policy_difftest`.
The teacher fix in `ai_feature_teacher.py` is independent and ready.

Answering the three hypotheses this came in with: **more training data would not
have helped** - the teacher's labels said Defense Curl on every turn, so more of
them teach the loop harder. **Splitting setup and attacking data into separate
phases would not have helped either**, for the same reason. The student was
faithfully reproducing a teacher that was wrong, on top of a guard that could
not see the move had stopped working.

### How many boosts before it attacks? (2026-08-15)

Asked before bumping the schema: does the pin fix just turn "boost forever" into
"always boost exactly six times"? It does not, and asking exposed that the
earlier "max 6" figure was measured on rock types only and did not generalise.

Consecutive stat-move runs, `out_pin` model, 120 real matchups, all Pokemon:

| run length | share |
|---|---|
| 1 | 52.6% |
| 2 | 20.2% |
| 3 | 10.9% |
| 4 | 4.8% |
| 5 | 1.3% |
| **6 (the cap)** | **2.9%** |
| 7-12 | 2.5% |
| **300** | **4.8%** |

**Typical behaviour is one or two boosts and then an attack**, which is what the
teacher's ladder plus `MAX_BANKED` describes. The cap only fires on 2.9% of
runs, so it is a backstop rather than the operating point.

**The 4.8% at 300 turns is not a policy failure.** All 15 such positions have
`BT.dead_move` true for *every* move the AI holds - Sandshrew and Pidgeotto,
carrying only Normal and Flying moves, against Gastly and Haunter. There is no
action that accomplishes anything, so no policy escapes; the guard correctly
disables itself and the argmax repeats. In 9 of 15 the player can still damage
the AI, so a real battle ends normally and the 300 turns are an artifact of the
scripted opponent being passive. The other 6 are true mutual stalemates that
exist in vanilla Red.

So the floor here is a property of the matchup table, not of the AI, and no
further tuning reaches below it.

**One change was split back out as unproven.** `nn_features_lean.BLIND_STATS`
(env `NN_BLIND_STATS`, default off) reports no stat effect for moves touching
only accuracy or evasion, on the reasoning that neither has a stage column, so
Sand-Attack and Minimize leave the feature vector *identically* unchanged and a
deterministic policy on unchanged inputs is at a fixed point. Sound in
principle, but every position where it changed the classification turned out to
be one where the AI had no live move anyway, so it moved **no measured
behaviour**. It is kept behind its own flag rather than bundled into the
`PIN_AWARE` schema bump: shipping an unproven semantics change alongside a
proven one is how the next person inherits a mystery.

### rom60_v3: pinned stat columns, shipped (2026-08-15)

`SCHEMA` bumped `rom60_v2` -> `rom60_v3`. A stat-effect column (6..9 of each
move block) now reads **zero once its stage is pinned**, so the columns describe
what a move would accomplish rather than what it does in the abstract.
`AIPolicyEffectPinned` in `engine/battle/ai_policy.asm` mirrors
`nn_features_lean`. Side effects are excluded on both sides: they ride on
damaging moves that stay live on the damage column anyway, so a pinned side
effect can never drive a lock, and skipping them keeps the two implementations
in step for much less assembly.

The ROM derives the stat index arithmetically - the effect constants run attack,
defence, speed, special, accuracy, evasion, exactly the stat-mod byte order - so
`tools/nn_pinned_difftest.py` drives all four effect ranges against every stat
and every stage on both sides: **122/122 exact**. That is the kind of code that
is wrong by one for a single stat and right for the other five, which no
aggregate battle metric would ever localise.

Shipped together with the `ai_feature_teacher` fix that caps *any* self-boost by
`banked_any` rather than offensive boosts alone.

Built `pokered.gbc` sha1 `8e5a371d3b8311ffabe559a25e98249d59162276`.
Difftests on the built ROM: policy 200/200 exact and argmax, guard 300/300,
pinned 122/122, status 12/12.

Consecutive stat-move runs, shipped model, 120 matchups:

| run length | before | after |
|---|---|---|
| 1 | 52.6% | 44.5% |
| 2 | 20.2% | 22.7% |
| 3 | 10.9% | 10.1% |
| 6 (the cap) | 2.9% | 7.4% |
| **300** | **4.8%** | **2.5%** |

Typical behaviour remains one or two boosts and then an attack. The residual
2.5% is the floor established in §"How many boosts before it attacks": **all 9
are positions where `dead_move` is true for every move the AI holds** - Machop
against Gastly, every Fighting and Normal move immune - and in all 9 the player
can still damage the AI, so a real battle ends normally. Down from 6 true mutual
stalemates to **zero**.

Win rate 36.5/35.9 unguarded against the previous 33.2/33.1.

**Not shipped, deliberately:** `NN_BLIND_STATS`, which would also zero the
columns for accuracy/evasion moves. It remains unproven - see the previous
section - and bundling it into this bump would have made the schema change
impossible to attribute.

### The lock metric, and what it still finds (2026-08-15)

The Defense Curl lock reached players twice because **no committed tool could
see it**. A 300-turn boost loop shows up in `nn_setup_probe` as a healthy `stat`
share and a long battle - it reads like good setup behaviour. The only thing
that caught it was someone playing the game.

`nn_setup_probe.py` now tracks consecutive stat moves by one Pokemon and splits
the result the only way that makes it actionable:

    boost runs : median 1, 90th pct 6, max 300  (3% reached 20+)
    locks      : 12 with a live move (BUG), 1 with nothing live (matchup floor)

A lock **with a live move available** is a policy defect. A lock with nothing
live is the matchup's floor and no policy escapes it. Reported as one number the
metric would be noise; the split is the point.

Run on all three, 340 battles:

| | locks with a live move | runs reaching 20+ | median run |
|---|---|---|---|
| `nn60_c70` (previous shipped) | 24 | 13% | 3 |
| **`nn60_setup` (shipped)** | **12** | **3%** | **1** |
| the feature teacher itself | 25 | 6% | 1 |

So locks are long-standing rather than new, this work roughly halved them, and
**the student is now better than its own teacher** - the network's smoothing
declines some of the loops the scoring stack walks into.

**They are not gone, and the teacher is now the limiting factor.** Traced cases:
a Kakuna using Harden at defence +6 on the turns it dies, and a Weedle walking
String Shot down to -6 Speed. Neither is the pinned-column bug that
`AIPolicyEffectPinned` fixes - the stages there are genuinely still moving - so
this is `layer_setup`'s cap being approximate rather than a feature-space hole.
`MAX_BANKED` counts stages banked, and a drop that is still legal still reads as
progress. The fix is in the teacher, not the schema, and it should be measured
against this metric rather than against win rate, which barely moves either way.
