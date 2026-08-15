# Pretrained models

`nn60_setup.npz` is the model currently integrated into PokAImon Red. It is
distilled from the feature-space heuristic teacher in
`tools/ai_feature_teacher.py` and is deliberately a *setup* player: it boosts
when it is safe and then cashes the boost in, where earlier models almost never
did either.

`nn60_c70.npz` is the previous integrated model, kept because it remains the
stronger one on raw win rate. The trade between them is measured in
`AI_IMPROVEMENT_NOTES.md` §"Head to head under the shipping guard", and is not
close in either direction:

| | `nn60_c70` | `nn60_setup` |
|---|---|---|
| boosted and converted it into a KO | 2% | **13%** |
| setup taken in a free sleep window | 12% | **35%** |
| battles over 60 turns | 23% | **19%** |
| win rate vs damage / status | **45.9% / 45.4%** | 37.5% / 36.7% |
| mean turns per battle | **32.4** | 42.4 |

`nn60_solver.npz` is the exact-solver-taught model and is not integrated.

All three use the `rom60_v2` contract and a `60 -> 40 -> 6` topology. The
archives contain both quantized tensors for deployment and floating-point
tensors for exact warm starts during fine-tuning.

Exporting the integrated model reproduces `data/battle/ai_policy_weights.asm`
byte for byte:

```sh
python3 tools/nn_export.py models/nn60_setup.npz data/battle/ai_policy_weights.asm
```

For the guarded build and integration path, use

```sh
python3 tools/integrate_model.py models/nn60_setup.npz
```

Note that `make` does not track the included weights file as a prerequisite, so
a weights-only change leaves `pokered.gbc` reported up to date and silently
unrebuilt. Touch `main.asm` first.
