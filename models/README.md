# Pretrained model

`nn60_c70.npz` is the most recent pretrained model integrated into PokAImon Red.

It uses the current `rom60_v2` contract and a `60 -> 40 -> 6` topology. Exporting it with `tools/nn_export.py` reproduces `data/battle/ai_policy_weights.asm` byte-for-byte.

The archive contains both quantized tensors for deployment and floating-point tensors for exact warm starts during fine-tuning.

Export it manually with

```sh
python3 tools/nn_export.py models/nn60_c70.npz data/battle/ai_policy_weights.asm
```

For the guarded build and integration path, use

```sh
python3 tools/integrate_model.py models/nn60_c70.npz
```
