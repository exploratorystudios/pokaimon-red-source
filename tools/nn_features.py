"""Canonical ROM-integrable 60-feature policy input.

The former experimental 63-feature extractor is preserved as
``nn_features_v63.py``. Current dataset generation, DAgger, annotation,
training, evaluation and export must use this module, which deliberately
re-exports the exact layout mirrored by ``AIPolicyExtractFeatures``.
"""
from nn_features_lean import *  # noqa: F401,F403
from nn_contract import NFEAT, NOUT, NMOVES, PER_MOVE

assert NFEAT == 60 and NOUT == 6 and NMOVES == 4 and PER_MOVE == 10
