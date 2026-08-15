# PokAImon Red

[Click here to download the ips patch!](https://www.romhacking.net/hacks/9872/)

PokAImon Red is an enhancement of Pokémon Red focused on making enemy trainers understand the battle in front of them. It keeps the original Kanto story and progression while replacing much of the original move-selection behavior with a compact neural policy that runs inside the Game Boy ROM.

Training happens outside the game. Inference does not. The trained network, quantized weights, feature extractor, fixed-point arithmetic, and action selection routine are all compiled into the cartridge image.

This repository contains the complete source tree needed to build the project. It does not contain a commercial ROM, save file, emulator, or compiled game image.

## Highlights

- A `60 -> 40 -> 6` neural policy written for the Game Boy CPU
- Signed 8-bit weights and fixed-point inference
- Four move outputs and two switch outputs
- Battle features for damage, accuracy, knockout chances, HP, status, sleep duration, move effects, stat stages, and living teammates
- MCTS-generated training decisions with impossible-action masking and forced-finish preparation
- Improved damage prediction and knockout handling for important trainers
- More sensible healing and redundant-move suppression
- Corrections for several original trainer AI scoring bugs
- Trainer line of sight now respects impassable map terrain

## Repository contents

- `engine/`, `home/`, `data/`, `maps/`, `scripts/`, `audio/`, `gfx/`, and related directories contain the Pokémon Red and Blue disassembly plus the PokAImon changes.
- `engine/battle/ai_policy.asm` contains the fixed-point inference engine.
- `engine/battle/trainer_ai.asm` extracts live battle features and calls the learned policy.
- `data/battle/ai_policy_weights.asm` contains the quantized weights currently compiled into the ROM.
- `models/nn60_setup.npz` is the exact pretrained model that exported to the integrated assembly weights. `models/nn60_c70.npz` is the previous one, kept because it remains stronger on raw win rate; see `models/README.md` for the measured trade.
- `tools/` contains the simulator, the MCTS and heuristic teachers, dataset pipeline, trainer, exporter, differential tests, and IPS generator.
- `run_all.py` is the canonical training pipeline entry point.
- `REMOTE_TRAINING.md` explains dataset generation, training, validation, and integration.
- `AI_IMPROVEMENT_NOTES.md` records the experiments and engineering decisions behind the trainer AI.
- `UPSTREAM_README.md` preserves the original pret project overview and links.

## Building the ROM

The build uses RGBDS. The tested version is recorded in `.rgbds-version`. See `INSTALL.md` for platform-specific setup instructions.

Build Pokémon Red with

```sh
make pokered.gbc
```

The resulting `pokered.gbc` is a generated file and is ignored by Git. No base ROM is needed to compile the disassembly.

## Creating a patch

Patch generation requires your own legally obtained English Pokémon Red ROM with this SHA-1 hash

```text
ea9bcae617fdf159b045185467ae58b2e4a48b9a
```

Place it in the repository as `PkmnRed.gb`, build the project, and run

```sh
python3 tools/make_ips.py PkmnRed.gb pokered.gbc PokAImon_Red.ips
```

The base ROM and generated patch are ignored by Git. Do not commit or distribute the ROM.

## Using the integrated pretrained model

The repository already builds with the deployed weights in `data/battle/ai_policy_weights.asm`. The matching pretrained archive is `models/nn60_setup.npz`.

To validate, export, rebuild, run the ROM differential checks, and create an IPS patch in one operation, install the optional Python dependencies, provide the clean base ROM, and run

```sh
python3 tools/integrate_model.py models/nn60_setup.npz
```

The integration command refuses to create a patch if the model contract is wrong, fixed-point ROM inference disagrees with the host implementation, status feature semantics disagree, or the supplied base ROM is not the expected vanilla release.

## Training a model

Create a virtual environment and install the tested optional dependencies

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
```

The standard pipeline is

```sh
python3 run_all.py --battles 2000 --iters 1000 --procs 8 --epochs 400 --out out
```

Dataset generation is the expensive part. The network itself is small and trains quickly. See `REMOTE_TRAINING.md` before starting a large run, especially if using real trainer parties, simulated playthrough data, or multiple machines.

Generated `.npz` datasets, experimental models, logs, results, ROMs, patches, save states, and compiled objects are intentionally excluded from this repository. The confirmed deployed c70 model is the sole exception.

## Verification

The project includes tests which compare the host implementation against routines running inside the compiled ROM. Important entry points include

```sh
python3 tools/nn_policy_difftest.py 200 pokered.gbc models/nn60_setup.npz
python3 tools/nn_status_difftest.py
python3 tools/nn_stage_difftest.py
python3 tools/nn_sleep_probe.py 30 models/nn60_setup.npz
python3 tools/nn_guard_difftest.py 300
```

The PyBoy-based tests require a compiled ROM. Some integration checks also require the clean base ROM. `models/nn60_bench.npz` holds the feature vectors the differential tests draw their cases from and is committed so these commands work from a fresh clone.

Name the model that is actually compiled into the ROM. `nn_policy_difftest.py` compares ROM inference against the host implementation of the archive you pass it, so pointing it at a different model reports a disagreement that is really just a mismatch.

## Credits

PokAImon Red is based on the [pret Pokémon Red and Blue disassembly](https://github.com/pret/pokered). The original project overview and community links are preserved in `UPSTREAM_README.md`.

Pokémon and all associated names and assets are trademarks and copyrights of their respective owners. This is a noncommercial fan project. No commercial ROM is included.

