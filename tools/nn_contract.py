"""Single integration contract for the Pokémon Red trainer policy.

Every current generator, trainer, benchmark and exporter imports this module.
Changing these values is a ROM format change and requires corresponding assembly
work; scripts must fail loudly instead of producing a model that merely looks
compatible.
"""
import numpy as np

FORMAT_VERSION = 1
# Feature/action semantics tag. The vector length never changes across these,
# so a stale artifact would load and merely play differently - this string is
# the only thing that fails loudly.
#
#   v1 -> v2  the two sleep columns carry the remaining sleep counter (turns/7)
#             instead of a 0/1 flag. The ROM already had the counter in the low
#             three bits of the status byte and was discarding it.
#   v2 -> v3  the two switch logits address a rolling window over the *living*
#             bench rather than raw team order, so a v2 dataset's switch labels
#             point at different Pokemon. Move logits are unaffected, which is
#             why the ROM does not care.
#   v3 -> v4  eight stat-stage features, four per side. `stage_bits` had been
#             written and never appended, so the policy was blind to stages
#             entirely - and 85% of its stat moves were used at the +-6 cap,
#             where they do nothing at all. The vector length changes here, so
#             stale artifacts fail on shape as well as on this string.
#   v4 -> v5  stat stages are (stage + 6) / 12 rather than stage / 6. The Q6
#             input domain is unsigned and clamps at zero, so the earlier
#             encoding mapped every stat *drop* to the same value as neutral and
#             the shipped model could not see Screech or Leer at all. v1 data
#             converts exactly: new = (old + 1) / 2.
SCHEMA = 'rom60_v2'
# Which training pool the data was drawn from. Not a feature-format change, so
# it does not gate loading - but a dataset only means something relative to its
# pool, and `sample_team_pairs` draws the benchmark from the same list, so
# scores across pool versions are not comparable. Recorded and reported.
POOL_VERSION = 2
NFEAT = 60
NHIDDEN = 40
NOUT = 6
NMOVES = 4
PER_MOVE = 10
INPUT_Q = 6
IN_CLAMP = 96
MODEL_KEYS = ('W1', 'W1_scale', 'b1', 'b1_scale',
              'W2', 'W2_scale', 'b2', 'b2_scale')


def validate_dataset(X, Y, M=None, where='dataset'):
    if X.ndim != 2 or X.shape[1] != NFEAT:
        raise ValueError(f'{where}: expected X[:, {NFEAT}], got {X.shape}')
    if Y.ndim != 2 or Y.shape != (len(X), NOUT):
        raise ValueError(f'{where}: expected Y shape {(len(X), NOUT)}, got {Y.shape}')
    if M is not None and M.shape != Y.shape:
        raise ValueError(f'{where}: expected M shape {Y.shape}, got {M.shape}')
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError(f'{where}: non-finite values')
    return True


def validate_archive(archive, where='dataset', stage=None):
    schema = str(archive['feature_schema']) if 'feature_schema' in archive else ''
    if schema != SCHEMA:
        raise ValueError(f'{where}: expected feature_schema {SCHEMA}, got {schema or "missing"}')
    if stage is not None:
        got = str(archive['pipeline_stage']) if 'pipeline_stage' in archive else ''
        if got != stage:
            raise ValueError(f'{where}: expected pipeline_stage {stage}, got {got or "missing"}')
    return True


def validate_model(model, where='model'):
    missing = [k for k in MODEL_KEYS if k not in model]
    if missing:
        raise ValueError(f'{where}: missing keys {missing}')
    shapes = {'W1': (NFEAT, NHIDDEN), 'b1': (NHIDDEN,),
              'W2': (NHIDDEN, NOUT), 'b2': (NOUT,)}
    for key, shape in shapes.items():
        if model[key].shape != shape:
            raise ValueError(f'{where}: {key} expected {shape}, got {model[key].shape}')
        if model[key].dtype != np.int8:
            raise ValueError(f'{where}: {key} must be int8, got {model[key].dtype}')
    for key in ('W1_scale', 'b1_scale', 'W2_scale', 'b2_scale'):
        if float(model[key]) <= 0:
            raise ValueError(f'{where}: {key} must be positive')
    for key, expected in (('nfeat', NFEAT), ('hidden', NHIDDEN), ('nout', NOUT)):
        if key in model and int(model[key]) != expected:
            raise ValueError(f'{where}: {key} expected {expected}, got {int(model[key])}')
    return True


def rescale_stages_v1_to_v2(X):
    """Convert rom60_v1 stage columns in place. Exact, so no regeneration.

    v1 stored stage/6 on [-1, 1]; v2 stores (stage+6)/12 on [0, 1]. Since
    (old*6 + 6)/12 == (old + 1)/2, the conversion is a pure function of the
    stored value and loses nothing.
    """
    X = X.copy()
    X[:, 52:60] = (X[:, 52:60] + 1.0) / 2.0
    return X


def check_pool_version(archive, where='dataset'):
    """Warn loudly when data predates the current pool. Never silently compare."""
    got = int(archive['pool_version']) if 'pool_version' in archive else 1
    if got != POOL_VERSION:
        print(f'WARNING: {where} was drawn from POOL v{got}, current is '
              f'v{POOL_VERSION}. Win rates are not comparable across pools.')
    return got


def metadata():
    return dict(format_version=np.int64(FORMAT_VERSION), nfeat=np.int64(NFEAT),
                hidden=np.int64(NHIDDEN), nout=np.int64(NOUT),
                input_q=np.int64(INPUT_Q), input_clamp=np.int64(IN_CLAMP))
