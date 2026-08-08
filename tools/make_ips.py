"""Build an IPS patch from an original ROM to a modified one.

    python tools/make_ips.py PkmnRed.gb pokered.gbc pokered_ai.ips

IPS records are 3-byte offset, 2-byte length, then data; a length of 0 marks an
RLE run instead. Offsets are 24-bit, so this only works up to 16MB - fine for a
1MB Game Boy ROM. The offset 0x454F46 ("EOF") cannot be encoded, so a chunk that
would start there is nudged one byte earlier.
"""
import sys

EOF_OFFSET = 0x454F46
MAX_CHUNK = 0xFFFF
MIN_RUN = 8          # shorter runs cost more as RLE than as literal data


def diff_chunks(a, b):
    """Contiguous spans where b differs from a."""
    n = max(len(a), len(b))
    a = a + b'\x00' * (n - len(a))
    b = b + b'\x00' * (n - len(b))
    spans, start = [], None
    for i in range(n):
        if a[i] != b[i]:
            if start is None:
                start = i
        elif start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, n))
    return spans


def emit(out, offset, data):
    while data:
        if offset == EOF_OFFSET:      # unencodable; shift back one byte
            offset -= 1
            data = bytes([0]) + data
        chunk, data = data[:MAX_CHUNK], data[MAX_CHUNK:]
        # RLE if the chunk is one repeated byte and long enough to pay for itself
        if len(chunk) >= MIN_RUN and len(set(chunk)) == 1:
            out += offset.to_bytes(3, 'big') + (0).to_bytes(2, 'big')
            out += len(chunk).to_bytes(2, 'big') + bytes([chunk[0]])
        else:
            out += offset.to_bytes(3, 'big') + len(chunk).to_bytes(2, 'big') + chunk
        offset += len(chunk)
    return out


def main():
    src, dst, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
    a = open(src, 'rb').read()
    b = open(dst, 'rb').read()
    spans = diff_chunks(a, b)
    patch = bytearray(b'PATCH')
    changed = 0
    for s, e in spans:
        patch = emit(patch, s, b[s:e])
        changed += e - s
    patch += b'EOF'
    open(out_path, 'wb').write(patch)
    print(f'{src} -> {dst}')
    print(f'  {len(spans)} changed regions, {changed:,} bytes differ '
          f'({100*changed/len(a):.2f}% of the ROM)')
    print(f'  wrote {out_path} ({len(patch):,} bytes)')


if __name__ == '__main__':
    main()
