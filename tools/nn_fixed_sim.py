"""Simulate the Game Boy fixed-point pipeline against the float model.

The float model is what measured 72% in battle, so it is the thing the hardware
has to reproduce. Anything that changes the argmax changes the AI's play.

This stages the pipeline so it is clear which step loses agreement, rather than
reporting one number for the whole chain:

    float -> quantize input to Q6 -> int accumulate -> ReLU/shift/clamp -> layer 2

Only argmax agreement matters; the output scale is never undone on hardware.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import nn_contract as C

INPUT_Q = 6            # 1.0 == 64


def load(model, data):
    m = np.load(model)
    d = np.load(data)
    return m, d['X'], d['M']


def float_scores(m, x, W1s=None):
    W1 = m['W1'].astype(np.float32) * m['W1_scale']
    b1 = m['b1'].astype(np.float32) * m['b1_scale']
    W2 = m['W2'].astype(np.float32) * m['W2_scale']
    b2 = m['b2'].astype(np.float32) * m['b2_scale']
    return np.maximum(0.0, x @ W1 + b1) @ W2 + b2


def agree(a_scores, ref, M):
    a = np.argmax(np.where(M > 0, a_scores, -1e18), axis=1)
    b = np.argmax(np.where(M > 0, ref, -1e18), axis=1)
    return 100.0 * (a == b).mean()


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'models/nn52_ko.npz')
    data = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'models/nn52_lean_dataset.npz')
    m, X, M = load(model, data)
    C.validate_model(m, model)
    C.validate_dataset(X, np.load(data)['Y'], M, data)
    W1i, W2i = m['W1'].astype(np.int64), m['W2'].astype(np.int64)
    b1i, b2i = m['b1'].astype(np.int64), m['b2'].astype(np.int64)
    s1, s2 = float(m['W1_scale']), float(m['W2_scale'])
    sb1, sb2 = float(m['b1_scale']), float(m['b2_scale'])
    shift1 = max(0, int(round(np.log2(1.0 / max(s1, 1e-9)))))
    ref = float_scores(m, X.astype(np.float32))

    print(f'{os.path.basename(model)}: {X.shape[0]:,} states, {X.shape[1]} features')
    print(f'  W1_scale={s1:.6g}  b1_scale={sb1:.6g}  shift1={shift1}')
    print(f'  raw feature range {X.min():.3f} .. {X.max():.3f}')

    # --- stage 1: what does clipping the Q6 input at 96 cost?
    for cap in (96, 127, 255):
        xq = np.clip(np.round(X * 64), 0, cap)
        sc = float_scores(m, (xq / 64.0).astype(np.float32))
        over = 100.0 * (np.round(X * 64) > cap).mean()
        print(f'  input Q6 clipped at {cap:<4}: {agree(sc, ref, M):5.1f}% agreement '
              f'({over:.2f}% of values clipped)')

    xq = np.clip(np.round(X * 64), 0, 255).astype(np.int64)

    # --- stage 2: integer layer 1, exact, with the bias reinstated
    # bias is stored at scale sb1; the accumulator is at scale s1/64, so the
    # bias enters as b * (sb1/s1) * 64
    bscale = sb1 / s1 * 64.0
    acc1 = xq @ W1i + np.round(b1i * bscale).astype(np.int64)
    print(f'\n  layer-1 accumulator range: {acc1.min():,} .. {acc1.max():,}'
          f'   (16-bit needs |acc| < 32,768)')

    # --- stage 3: ReLU + requantise the hidden layer. This is the step that
    # decides how much of the hidden signal survives into layer 2.
    print(f'\n  {"hidden requantisation":<34}{"agreement":>11}{"saturated":>11}')
    best = None
    for sh in range(shift1 - 3, shift1 + 4):
        h = np.maximum(0, acc1) >> max(0, sh)
        sat = 100.0 * (h > 255).mean()
        hq = np.minimum(h, 255)
        # layer 2 bias at the same treatment
        b2s = sb2 / s2 * 64.0
        out = hq @ W2i + np.round(b2i * b2s).astype(np.int64)
        a = agree(out, ref, M)
        mark = ''
        if best is None or a > best[1]:
            best, mark = (sh, a), ''
        print(f'  {"  shift " + str(sh):<34}{a:>10.1f}%{sat:>10.2f}%')
    print(f'\n  best hidden shift = {best[0]} at {best[1]:.1f}% agreement')

    # --- stage 4: with the best shift, is a 16-bit accumulator usable?
    sh = best[0]
    print(f'\n  {"accumulator width":<34}{"agreement":>11}{"peak |acc|":>13}')
    b2s = sb2 / s2 * 64.0
    for ashift in (0, 3, 4, 5):
        if ashift == 0:
            a1 = acc1
        else:
            a1 = ((xq[:, :, None] * W1i[None]) >> ashift).sum(axis=1) \
                 + np.round(b1i * bscale / (1 << ashift)).astype(np.int64)
        h = np.minimum(np.maximum(0, a1) >> max(0, sh - ashift), 255)
        out = h @ W2i + np.round(b2i * b2s).astype(np.int64)
        label = 'exact 24-bit' if ashift == 0 else f'16-bit, product >> {ashift}'
        peak = int(np.abs(a1).max())
        flag = '' if ashift == 0 or peak < 32768 else '  OVERFLOWS'
        print(f'  {"  " + label:<34}{agree(out, ref, M):>10.1f}%{peak:>13,}{flag}')


if __name__ == '__main__':
    main()
