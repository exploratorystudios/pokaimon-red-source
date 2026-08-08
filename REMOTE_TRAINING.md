# Pokémon Red NN remote training bundle

This bundle produces the exact model format consumed by the integrated ROM.

## Immutable integration contract

- feature schema: `rom60_v2` — 60 Q6 inputs, clamped to 96. The original 52
  battle features are followed by eight stat-stage features, four per side.
  Version 2 stores each stage as `(stage + 6) / 12`, which keeps drops,
  neutral stages, and boosts distinct in the unsigned Game Boy input domain.
  The two switch logits address a rolling window over the *living* bench rather
  than raw team order. `tools/nn_contract.py` owns this contract.
- topology: **60 → 40 → 6**, ReLU hidden layer
- tensors: signed int8 `W1`, `b1`, `W2`, `b2` with four float scales
- actions: four move logits plus two reserved switch logits
- finishing policy: certain/expected KO labels are forced before training
- balanced recipe: `--repeat 1` (KO oversampling above 1 benchmarked worse)
- objective: masked cross-entropy with one-hot targets
- deployment benchmark: Game Boy fixed-point arithmetic, not float inference

`tools/nn_contract.py` validates every dataset, model, brain and export. A stale
29-, 52-, or 63-feature artifact fails rather than producing unusable assembly.

## Two data sources

`run_all.py` trains from whatever is at `out/nn_dataset_raw.npz`. That can come
from either generator:

| source | what it is | when |
|---|---|---|
| `tools/nn_dataset_parallel.py` | 19-Pokemon `POOL`, level 53-55 | the historical baseline |
| `tools/nn_trainer_pipeline.py` | **all 391 real trainer parties**, median level 26 | the deployment distribution |
| `tools/nn_playthrough.py` | a simulated player walking all 49 chunks to the Champion | closest to what the ROM will face |

The real roster is level-matched within ±6 levels and `--boss` restricts it to
the classes `data/trainers/move_choices.asm` gives the good AI to.

The impossible-label percentage that annotation prints is a **teacher-quality
signal** on trainer data: 66.0% at 150 MCTS iterations against 30.7% at 500, on
identical battles (pool data runs ~19%). A high number means the search argmax is
landing on noise — raise `--iters` before buying more battles.

```bash
# real trainer parties, level-matched
python tools/nn_trainer_pipeline.py --battles 2000 --iters 500 --procs 32 \
  --out out/nn_dataset_raw.npz

# or: a progressing player walking the whole game
python tools/nn_playthrough.py --runs 40 --iters 300 --boss-repeat 3 \
  --out out/nn_dataset_raw.npz
python tools/nn_playthrough.py --runs 1 --iters 60 --trace   # check the curve

python run_all.py --skip-data --out out
python tools/nn_trainer_pipeline.py --eval out/nn_model.npz --seeds 8
```

`nn_playthrough.py` is sequential per run (team state carries forward), so
parallelism comes from running several playthroughs rather than splitting one.
Its `--trace` output prints player level against boss level at every gym; if
that is not within a few levels either way, nothing downstream means anything.

## One-command run (POOL)

```bash
python run_all.py --battles 2000 --iters 1000 --procs 32 \
  --eval-seeds 80 --team-pairs 6 --epochs 400 --out out
```

Pipeline:

1. MCTS generates `nn_dataset_raw.npz` with the corrected on-hit minimum-damage
   certain-KO feature.
2. `nn_annotate.py` masks labels pointing at actions that provably do nothing —
   typically a status move aimed at an already-statused target. This step was
   missing here and present in `run_auto.py`; it is worth 8-17 points and about
   19% of raw labels.
3. `nn_ko_relabel.py` creates a deterministic 80/20 train/benchmark split and
   forces labels onto available finishes without oversampling them.
4. `nn_train_ce.py` trains and quantizes exactly 60→40→6.
5. `nn_benchmark.py` scores the int8 model using the same fixed arithmetic as
   the Game Boy, including the layer-2 high-activation correction.
6. `nn_fixed_sim.py` reports quantization/fixed-point fidelity.
7. `nn_export.py` emits the assembly tables.

Return these files:

- `nn_model.npz`
- `nn_dataset_annot.npz`
- `ai_policy_weights.asm`
- `nn_benchmark.npz`
- `results.json`
- `manifest.json`

The manifest contains SHA-256 hashes and the topology.

## Integration, back in the ROM repository

```bash
python tools/integrate_model.py out/nn_model.npz
```

Exports the weights, rebuilds `pokered.gbc`, re-runs both ROM differential tests
against *this* model, and writes `PokAImon_Red.ips`. It aborts rather than
patching if the arithmetic disagrees or `PkmnRed.gb` is not vanilla. The
previous weights are kept at `data/battle/ai_policy_weights.asm.prev`.

The remaining check is behavioural: `python tools/nn_sleep_probe.py 30
out/nn_model.npz` should report `asleep_wasted` at ~0%.

## Multiple machines

Generate disjoint shards, merge them to the canonical raw filename, then skip
generation:

```bash
python tools/nn_dataset_parallel.py --battles 2000 --shard 0 --of 4 --out out/part0.npz
python tools/nn_dataset_parallel.py --merge out/part*.npz --out out/nn_dataset_raw.npz
python run_all.py --skip-data --out out
```

`--repair-dead-certain` is only for importing the historical 52-feature dataset
whose certain-KO columns were all zero. Never use it for newly generated
`rom60_v2` data.
