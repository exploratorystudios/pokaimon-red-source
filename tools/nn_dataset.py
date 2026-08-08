"""Compatibility entry point for canonical 52-feature dataset generation.

The old solver dataset emitted 29 inputs and four outputs and cannot be
integrated into the current ROM. This command now delegates to the canonical
MCTS generator so it is impossible to create that stale format accidentally.

Usage: python nn_dataset.py [n_battles] [out.npz] [--iters N]
"""
from nn_dataset_mcts import main

if __name__ == '__main__':
    main()
