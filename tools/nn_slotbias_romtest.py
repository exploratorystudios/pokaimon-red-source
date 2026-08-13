"""Is the move-slot bias present in the ROM itself, not just the host model?

The host analysis says the policy picks moves substantially by slot position:
feeding identical features into all four move slots produces score differences
of thousands, and permuting a real Pokemon's moves changes the chosen move in
~84% of positions. That is a claim about the weights, so it should reproduce on
hardware exactly - but "should" is how this project has been burned before, and
the whole point of the exercise is to measure the ROM rather than a model of it.

This drives the real AIPolicyForward under PyBoy. It builds the feature vector
for a genuine trainer party (default: the Route 3 Lass's level-14 Jigglypuff,
whose SING/POUND/DISABLE set is the case that prompted this), permutes the move
slots, and reads the ROM's own six scores back for each ordering.

A permutation-invariant policy would name the same move every time. Anything
else is the ROM choosing by position.

    python tools/nn_slotbias_romtest.py [rom] [model.npz]
"""
import itertools
import os
import sys

import numpy as np
from pyboy import PyBoy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import gen1_battle as BT
import nn_features_lean as NF
import nn_contract as C
from nnbrain_fast import NNBrainFast

ROM = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'pokered.gbc')
MODEL = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, 'models/nn60_c70.npz')

TRAP, STUB = 0xC000, 0xC010
SRAM_IN = 0xA000
INPUT_Q, IN_CLAMP = 6, 96


def syms():
    out = {}
    with open(os.path.join(ROOT, 'pokered.sym')) as f:
        for line in f:
            p = line.split()
            if len(p) >= 2 and ':' in p[0]:
                b, a = p[0].split(':')
                out[p[1]] = (int(b, 16), int(a, 16))
    return out


def quantise(x):
    return np.clip(np.round(np.asarray(x) * (1 << INPUT_Q)), 0, IN_CLAMP).astype(int)


def rom_scores(pb, m, rf, x, bank, out_addr):
    m[0x0000] = 0x0A
    m[0x4000] = 0x00
    xq = quantise(x)
    for i in range(C.NFEAT):
        m[SRAM_IN + i] = int(xq[i])
    m[0x2000] = bank
    m[0xFFB8] = bank
    sp = 0xDFF0
    m[sp], m[sp + 1] = TRAP & 0xFF, TRAP >> 8
    m[0xC100] = 0
    rf.SP, rf.PC = sp, STUB
    for _ in range(400):
        pb.tick(1, False)
        if m[0xC100] == 0xAA:
            break
    else:
        raise RuntimeError('AIPolicyForward did not return')
    out = []
    for i in range(C.NOUT):
        b0 = m[out_addr + 3 * i]
        b1 = m[out_addr + 3 * i + 1]
        b2 = m[out_addr + 3 * i + 2]
        v = b0 | (b1 << 8) | (b2 << 16)
        out.append(v - (1 << 24) if v & 0x800000 else v)
    return out


def main():
    BT.load(os.path.join(ROOT, 'pokered.gbc'))
    import rom_progression as RPG

    team = None
    for _mc, fights, _w in RPG.chunks(starter='CHARMANDER', all_rivals=True):
        for label, _idx, t in fights:
            if label == 'Lass#3':
                team = t
    if team is None:
        print('could not locate Lass#3')
        return 1
    mon = team[0]
    player = [BT.mon('CHARMELEON', ('FIRE', 'FIRE'), 16, 45, 35, 32, 40, 38,
                     ['EMBER', 'SCRATCH', 'GROWL', 'LEER'])]

    S = syms()
    bank, fwd = S['AIPolicyForward']
    out_addr = S['wAIPolicyOutput'][1]

    pb = PyBoy(ROM, window='null', sound_emulated=False)
    for _ in range(400):
        pb.tick(1, False)
    m, rf = pb.memory, pb.register_file
    m[0xFFFF] = 0
    m[0xFF0F] = 0
    for i, b in enumerate([0x3E, 0xAA, 0xEA, 0x00, 0xC1, 0x18, 0xFE]):
        m[TRAP + i] = b
    for i, b in enumerate([0xCD, fwd & 0xFF, fwd >> 8, 0xC3, TRAP & 0xFF, TRAP >> 8]):
        m[STUB + i] = b

    host = NNBrainFast(MODEL)
    moves = list(mon['moves'])
    n = len(moves)
    print(f'{mon["name"]} L{mon["level"]}  moves {moves}')
    print(f'ROM {os.path.basename(ROM)}   AIPolicyForward at '
          f'{bank:02x}:{fwd:04x}\n')
    print(f'{"slot order":<34}{"ROM scores (per slot)":<34}chose')
    picks = set()
    for perm in itertools.permutations(range(n)):
        m2 = dict(mon)
        m2['moves'] = [moves[i] for i in perm]
        E, P = BT.Team([m2]), BT.Team(player)
        x = NF.extract(E, P)
        rs = rom_scores(pb, m, rf, x, bank, out_addr)
        hs = list(host.scores(x))
        if [int(v) for v in rs[:n]] != [int(v) for v in hs[:n]]:
            print(f'  ROM/host DISAGREE on {m2["moves"]}: {rs[:n]} vs {hs[:n]}')
        best = max(range(n), key=lambda i: rs[i])
        picks.add(m2['moves'][best])
        order = ','.join(s[:4] for s in m2['moves'])
        print(f'{order:<34}{str([int(v) for v in rs[:n]]):<34}{m2["moves"][best]}')
    pb.stop(save=False)
    print(f'\ndistinct moves chosen across {len(list(itertools.permutations(range(n))))} '
          f'orderings of the SAME moveset: {len(picks)}  {sorted(picks)}')
    print('permutation-invariant' if len(picks) == 1
          else 'NOT invariant - the ROM is choosing by slot position')
    return 0


if __name__ == '__main__':
    sys.exit(main())
