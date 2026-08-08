"""Compatibility entry point for the ROM-integrable trainer.

The retired trainer produced a 29→32→4 model. All current calls are forwarded
to masked cross-entropy with the required 52→40→6 topology and one-hot targets.
"""
import sys
from nn_train_ce import main

if __name__ == '__main__':
    if '--onehot' not in sys.argv:
        sys.argv.append('--onehot')
    if '--hidden' not in sys.argv:
        sys.argv.extend(['--hidden', '40'])
    main()
